# File: src/scripts/12_eval_chirp_and_pipeline.py
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from doa.chirp_calibration import apply_chirp_calibration, load_chirp_calibration
from doa.dsp import bandpass_sos
from doa.geometry import CH_ORDER
from doa.music import music_topk
from doa.pipeline import auto_window_events_doa


REF_RE = re.compile(r"ref_(\d+)deg_take(\d+)\.wav$", re.IGNORECASE)


@dataclass(frozen=True)
class EvalRow:
    wav: str
    angle_true_deg: float
    take: int
    pipeline_theta_deg: float
    pipeline_dom: float
    pipeline_accepted: int
    pipeline_total: int
    pipeline_err_deg: float
    chirp_theta_raw_deg: float
    chirp_theta_cal_deg: float
    chirp_sharpness: float
    chirp_err_raw_deg: float
    chirp_err_cal_deg: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-evaluate estimate_doa pipeline vs chirp-compressed MUSIC.")
    p.add_argument("--audio-dir", required=True, help="Directory with ref_*deg_take*.wav files")
    p.add_argument("--chirp-ref", required=True, help="Reference chirp wav")
    p.add_argument("--chirp-calib", default=None, help="Optional chirp calibration JSON")
    p.add_argument("--out-dir", default="results/eval_batch", help="Output directory")
    p.add_argument("--bandpass", nargs=2, type=float, default=(700.0, 5000.0), metavar=("LO", "HI"))

    p.add_argument("--win-s", type=float, default=0.15)
    p.add_argument("--hop-s", type=float, default=0.03)
    p.add_argument("--srp-subband", type=int, default=8)
    p.add_argument("--ambig-eps", type=float, default=0.02)
    p.add_argument("--agg", type=str, default="mode", choices=["mode", "mean"])
    p.add_argument("--auto-window-len", type=float, default=0.40)
    p.add_argument("--auto-window-hop", type=float, default=0.01)
    p.add_argument("--auto-window-expand", type=float, default=0.05)
    p.add_argument("--auto-window-topk", type=int, default=3)
    p.add_argument("--auto-window-min-gap", type=float, default=0.80)
    p.add_argument("--auto-dom-min", type=float, default=0.40)
    p.add_argument("--event-min-conf", type=float, default=0.02)
    p.add_argument("--event-min-dom", type=float, default=0.40)

    p.add_argument("--peak-win-s", type=float, default=0.012)
    p.add_argument("--music-fmin", type=float, default=700.0)
    p.add_argument("--music-fmax", type=float, default=5000.0)
    p.add_argument("--music-nfft", type=int, default=1024)
    p.add_argument("--music-topk", type=int, default=5)

    return p.parse_args()


def norm_deg(x: float) -> float:
    return float(x) % 360.0


def circ_err_deg(est: float, truth: float) -> float:
    d = (float(est) - float(truth) + 180.0) % 360.0 - 180.0
    return abs(d)


def parse_ref_file(path: Path) -> tuple[float, int]:
    m = REF_RE.search(path.name)
    if not m:
        raise ValueError(f"Unsupported filename: {path.name}")
    return float(m.group(1)), int(m.group(2))


def iter_ref_files(audio_dir: Path) -> Iterable[Path]:
    files = sorted(audio_dir.glob("ref_*deg_take*.wav"))
    for f in files:
        if REF_RE.search(f.name):
            yield f


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    x, fs = sf.read(str(path), always_2d=True)
    return np.asarray(x, dtype=np.float64), int(fs)


def ensure_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float64, copy=False)
    return np.mean(x, axis=1).astype(np.float64, copy=False)


def matched_filter_same(sig: np.ndarray, ref: np.ndarray) -> np.ndarray:
    sig = np.asarray(sig, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    sig = sig - float(np.mean(sig))
    ref = ref - float(np.mean(ref))

    ref = ref / (float(np.linalg.norm(ref)) + 1e-12)
    y = fftconvolve(sig, ref[::-1], mode="same")
    return y.astype(np.float64, copy=False)


def compressed_music_for_file(
    wav_path: Path,
    chirp_ref_path: Path,
    bandpass: tuple[float, float],
    peak_win_s: float,
    fmin: float,
    fmax: float,
    nfft: int,
    topk: int,
    calib: Optional[dict],
) -> tuple[float, float, float]:
    x, fs = load_wav(wav_path)
    ref_x, ref_fs = load_wav(chirp_ref_path)
    if fs != ref_fs:
        raise ValueError(f"Sample-rate mismatch: {wav_path} ({fs}) vs {chirp_ref_path} ({ref_fs})")

    lo, hi = map(float, bandpass)
    x = bandpass_sos(x, fs, lo, hi)
    ref_x = bandpass_sos(ref_x, fs, lo, hi)

    x = x[:, CH_ORDER]
    ref = ensure_mono(ref_x)

    xc = np.zeros_like(x, dtype=np.float64)
    for ch in range(x.shape[1]):
        xc[:, ch] = matched_filter_same(x[:, ch], ref)

    peak_idx = int(np.argmax(np.mean(np.abs(xc), axis=1)))
    half = max(8, int(0.5 * float(peak_win_s) * fs))
    s = max(0, peak_idx - half)
    e = min(x.shape[0], peak_idx + half)
    if e - s < 32:
        need = 32 - (e - s)
        s = max(0, s - need // 2)
        e = min(x.shape[0], e + (need - need // 2))

    xw = xc[s:e]
    theta_grid = np.arange(0.0, 360.0, 1.0, dtype=np.float64)
    theta_raw, sharpness, _, _ = music_topk(
        xw=xw,
        fs=fs,
        theta_grid_deg=theta_grid,
        fmin=float(fmin),
        fmax=float(fmax),
        nfft=int(nfft),
        n_sources=1,
        topk=int(topk),
    )
    theta_raw = norm_deg(theta_raw)
    theta_cal = apply_chirp_calibration(theta_raw, calib) if calib is not None else theta_raw
    return float(theta_raw), float(theta_cal), float(sharpness)


def pipeline_for_file(
    wav_path: Path,
    bandpass: tuple[float, float],
    win_s: float,
    hop_s: float,
    srp_subband: int,
    ambig_eps: float,
    agg: str,
    auto_window_len: float,
    auto_window_hop: float,
    auto_window_expand: float,
    auto_window_topk: int,
    auto_window_min_gap: float,
    auto_dom_min: float,
    event_min_conf: float,
    event_min_dom: float,
) -> tuple[float, float, int, int]:
    x, fs = load_wav(wav_path)
    lo, hi = map(float, bandpass)
    x = bandpass_sos(x, fs, lo, hi)
    x_mono = np.mean(x, axis=1).astype(np.float64)

    final_theta, _, final_dom, n_acc, n_total = auto_window_events_doa(
        x=x,
        fs=fs,
        x_mono=x_mono,
        search_range=(0.0, float(x.shape[0] / fs)),
        theta_offset_deg=0.0,
        source_distance_m=None,
        win_s=float(win_s),
        hop_s=float(hop_s),
        srp_subband=int(srp_subband),
        sym_pair=True,
        ambig_eps=float(ambig_eps),
        agg=str(agg),
        auto_len_s=float(auto_window_len),
        auto_hop_s=float(auto_window_hop),
        auto_expand_s=float(auto_window_expand),
        auto_topk=int(auto_window_topk),
        auto_min_gap_s=float(auto_window_min_gap),
        auto_dom_min=float(auto_dom_min),
        event_min_conf=float(event_min_conf),
        event_min_dom=float(event_min_dom),
        debug=False,
    )
    return float(norm_deg(final_theta)), float(final_dom), int(n_acc), int(n_total)


def save_csv(rows: list[EvalRow], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "wav",
                "angle_true_deg",
                "take",
                "pipeline_theta_deg",
                "pipeline_dom",
                "pipeline_accepted",
                "pipeline_total",
                "pipeline_err_deg",
                "chirp_theta_raw_deg",
                "chirp_theta_cal_deg",
                "chirp_sharpness",
                "chirp_err_raw_deg",
                "chirp_err_cal_deg",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.wav,
                    r.angle_true_deg,
                    r.take,
                    r.pipeline_theta_deg,
                    r.pipeline_dom,
                    r.pipeline_accepted,
                    r.pipeline_total,
                    r.pipeline_err_deg,
                    r.chirp_theta_raw_deg,
                    r.chirp_theta_cal_deg,
                    r.chirp_sharpness,
                    r.chirp_err_raw_deg,
                    r.chirp_err_cal_deg,
                ]
            )


def aggregate_by_angle(rows: list[EvalRow]) -> dict[float, dict[str, float]]:
    grouped: dict[float, list[EvalRow]] = {}
    for r in rows:
        grouped.setdefault(r.angle_true_deg, []).append(r)

    out: dict[float, dict[str, float]] = {}
    for ang, group in grouped.items():
        out[ang] = {
            "pipeline_mae": float(np.mean([g.pipeline_err_deg for g in group])),
            "chirp_raw_mae": float(np.mean([g.chirp_err_raw_deg for g in group])),
            "chirp_cal_mae": float(np.mean([g.chirp_err_cal_deg for g in group])),
            "pipeline_median": float(np.median([g.pipeline_theta_deg for g in group])),
            "chirp_cal_median": float(np.median([g.chirp_theta_cal_deg for g in group])),
        }
    return out


def plot_pred_vs_true(rows: list[EvalRow], out_path: Path) -> None:
    truths = np.array([r.angle_true_deg for r in rows], dtype=float)
    pipeline = np.array([r.pipeline_theta_deg for r in rows], dtype=float)
    chirp_cal = np.array([r.chirp_theta_cal_deg for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(truths, pipeline, label="Estimate-DOA Pipeline")
    ax.scatter(truths, chirp_cal, label="Chirp-compressed MUSIC (cal)")
    ax.plot([0, 360], [0, 360], linestyle="--")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 360)
    ax.set_xlabel("Sollwinkel [°]")
    ax.set_ylabel("Geschätzter Winkel [°]")
    ax.set_title("Soll- vs. Ist-Winkel")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_mae_by_angle(summary: dict[float, dict[str, float]], out_path: Path) -> None:
    angles = sorted(summary.keys())
    pipeline_mae = [summary[a]["pipeline_mae"] for a in angles]
    chirp_raw_mae = [summary[a]["chirp_raw_mae"] for a in angles]
    chirp_cal_mae = [summary[a]["chirp_cal_mae"] for a in angles]

    x = np.arange(len(angles), dtype=float)
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w, pipeline_mae, width=w, label="Pipeline")
    ax.bar(x, chirp_raw_mae, width=w, label="Chirp-MUSIC raw")
    ax.bar(x + w, chirp_cal_mae, width=w, label="Chirp-MUSIC kalibriert")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(a)) for a in angles])
    ax.set_xlabel("Sollwinkel [°]")
    ax.set_ylabel("Mittlerer Absolutfehler [°]")
    ax.set_title("Fehlervergleich pro Winkel")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_takewise_errors(rows: list[EvalRow], out_path: Path) -> None:
    idx = np.arange(len(rows), dtype=float)
    labels = [f"{int(r.angle_true_deg)}°/t{r.take}" for r in rows]
    p_err = [r.pipeline_err_deg for r in rows]
    c_err = [r.chirp_err_cal_deg for r in rows]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(idx, p_err, marker="o", label="Pipeline")
    ax.plot(idx, c_err, marker="o", label="Chirp-MUSIC kalibriert")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("Absolutfehler [°]")
    ax.set_xlabel("Aufnahme")
    ax.set_title("Fehler pro Einzelaufnahme")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    audio_dir = Path(args.audio_dir)
    chirp_ref = Path(args.chirp_ref)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib = load_chirp_calibration(args.chirp_calib) if args.chirp_calib else None

    rows: list[EvalRow] = []
    for wav in iter_ref_files(audio_dir):
        truth, take = parse_ref_file(wav)

        pipe_theta, pipe_dom, n_acc, n_total = pipeline_for_file(
            wav_path=wav,
            bandpass=tuple(args.bandpass),
            win_s=float(args.win_s),
            hop_s=float(args.hop_s),
            srp_subband=int(args.srp_subband),
            ambig_eps=float(args.ambig_eps),
            agg=str(args.agg),
            auto_window_len=float(args.auto_window_len),
            auto_window_hop=float(args.auto_window_hop),
            auto_window_expand=float(args.auto_window_expand),
            auto_window_topk=int(args.auto_window_topk),
            auto_window_min_gap=float(args.auto_window_min_gap),
            auto_dom_min=float(args.auto_dom_min),
            event_min_conf=float(args.event_min_conf),
            event_min_dom=float(args.event_min_dom),
        )

        chirp_raw, chirp_cal, chirp_sharp = compressed_music_for_file(
            wav_path=wav,
            chirp_ref_path=chirp_ref,
            bandpass=tuple(args.bandpass),
            peak_win_s=float(args.peak_win_s),
            fmin=float(args.music_fmin),
            fmax=float(args.music_fmax),
            nfft=int(args.music_nfft),
            topk=int(args.music_topk),
            calib=calib,
        )

        rows.append(
            EvalRow(
                wav=str(wav),
                angle_true_deg=float(truth),
                take=int(take),
                pipeline_theta_deg=float(pipe_theta),
                pipeline_dom=float(pipe_dom),
                pipeline_accepted=int(n_acc),
                pipeline_total=int(n_total),
                pipeline_err_deg=float(circ_err_deg(pipe_theta, truth)),
                chirp_theta_raw_deg=float(chirp_raw),
                chirp_theta_cal_deg=float(chirp_cal),
                chirp_sharpness=float(chirp_sharp),
                chirp_err_raw_deg=float(circ_err_deg(chirp_raw, truth)),
                chirp_err_cal_deg=float(circ_err_deg(chirp_cal, truth)),
            )
        )

    rows.sort(key=lambda r: (r.angle_true_deg, r.take))
    summary = aggregate_by_angle(rows)

    save_csv(rows, out_dir / "eval_results.csv")
    plot_pred_vs_true(rows, out_dir / "plot_pred_vs_true.png")
    plot_mae_by_angle(summary, out_dir / "plot_mae_by_angle.png")
    plot_takewise_errors(rows, out_dir / "plot_takewise_errors.png")

    print(f"Saved CSV: {out_dir / 'eval_results.csv'}")
    print(f"Saved plot: {out_dir / 'plot_pred_vs_true.png'}")
    print(f"Saved plot: {out_dir / 'plot_mae_by_angle.png'}")
    print(f"Saved plot: {out_dir / 'plot_takewise_errors.png'}")
    print("\nPer-angle summary:")
    for ang in sorted(summary.keys()):
        s = summary[ang]
        print(
            f"  {int(ang):3d}° | "
            f"Pipeline MAE={s['pipeline_mae']:.2f}° | "
            f"Chirp raw MAE={s['chirp_raw_mae']:.2f}° | "
            f"Chirp cal MAE={s['chirp_cal_mae']:.2f}°"
        )


if __name__ == "__main__":
    main()