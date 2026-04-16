# File: src/scripts/10_chirp_compressed_music_debug.py
from __future__ import annotations

import argparse
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from doa.chirp_calibration import apply_chirp_calibration, load_chirp_calibration
from doa.dsp import bandpass_sos
from doa.geometry import CH_ORDER
from doa.music import music_topk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Separate chirp-compressed MUSIC debug tool. Does not modify the normal pipeline."
    )
    p.add_argument("--wav", required=True, help="4-channel recording")
    p.add_argument("--ref-wav", required=True, help="reference chirp wav")
    p.add_argument("--bandpass", nargs=2, type=float, default=(700.0, 5000.0), metavar=("LO", "HI"))
    p.add_argument("--time-range", nargs=2, type=float, default=None, metavar=("T0", "T1"))
    p.add_argument("--peak-win-s", type=float, default=0.012, help="window around compressed peak")
    p.add_argument("--fmin", type=float, default=700.0)
    p.add_argument("--fmax", type=float, default=5000.0)
    p.add_argument("--nfft", type=int, default=1024)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--chirp-calib-json", type=str, default=None, help="Optional chirp-only calibration json")
    return p.parse_args()


def _load_audio(path: str) -> tuple[np.ndarray, int]:
    x, fs = sf.read(path, always_2d=True)
    return np.asarray(x, dtype=np.float64), int(fs)


def _ensure_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float64, copy=False)
    return np.mean(x, axis=1).astype(np.float64, copy=False)


def _matched_filter_same(sig: np.ndarray, ref: np.ndarray) -> np.ndarray:
    sig = np.asarray(sig, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    sig = sig - float(np.mean(sig))
    ref = ref - float(np.mean(ref))

    denom = float(np.linalg.norm(ref)) + 1e-12
    ref = ref / denom

    y = fftconvolve(sig, ref[::-1], mode="same")
    return y.astype(np.float64, copy=False)


def _crop_by_time(x: np.ndarray, fs: int, time_range: Optional[tuple[float, float]]) -> tuple[np.ndarray, int]:
    if time_range is None:
        return x, 0
    t0, t1 = map(float, time_range)
    t0 = max(0.0, t0)
    t1 = min(float(x.shape[0] / fs), t1)
    s0 = int(t0 * fs)
    s1 = int(t1 * fs)
    if s1 <= s0:
        raise ValueError("invalid --time-range")
    return x[s0:s1], s0


def _extract_peak_window(xc: np.ndarray, fs: int, peak_idx: int, peak_win_s: float) -> tuple[np.ndarray, int, int]:
    half = max(8, int(0.5 * float(peak_win_s) * fs))
    s = max(0, int(peak_idx) - half)
    e = min(xc.shape[0], int(peak_idx) + half)
    if e - s < 32:
        need = 32 - (e - s)
        s = max(0, s - need // 2)
        e = min(xc.shape[0], e + (need - need // 2))
    return xc[s:e], s, e


def main() -> None:
    args = parse_args()

    x, fs = _load_audio(args.wav)
    ref_x, ref_fs = _load_audio(args.ref_wav)
    if fs != ref_fs:
        raise ValueError(f"Sample-rate mismatch: wav={fs}, ref-wav={ref_fs}")

    lo, hi = map(float, args.bandpass)
    x = bandpass_sos(x, fs, lo, hi)
    ref_x = bandpass_sos(ref_x, fs, lo, hi)

    x = x[:, CH_ORDER]
    ref = _ensure_mono(ref_x)

    x_sel, offset_samples = _crop_by_time(x, fs, tuple(args.time_range) if args.time_range is not None else None)

    xc = np.zeros_like(x_sel, dtype=np.float64)
    peak_indices = []
    for ch in range(x_sel.shape[1]):
        xc[:, ch] = _matched_filter_same(x_sel[:, ch], ref)
        peak_indices.append(int(np.argmax(np.abs(xc[:, ch]))))

    xc_mono = np.mean(np.abs(xc), axis=1)
    peak_idx_local = int(np.argmax(xc_mono))
    peak_idx_global = peak_idx_local + int(offset_samples)

    xw, s_local, e_local = _extract_peak_window(
        xc,
        fs=fs,
        peak_idx=peak_idx_local,
        peak_win_s=float(args.peak_win_s),
    )

    theta_grid = np.arange(0.0, 360.0, 1.0, dtype=np.float64)
    best_theta, sharpness, peaks, _ = music_topk(
        xw=xw,
        fs=fs,
        theta_grid_deg=theta_grid,
        fmin=float(args.fmin),
        fmax=float(args.fmax),
        nfft=int(args.nfft),
        n_sources=1,
        topk=int(args.topk),
    )

    corrected_theta = None
    if args.chirp_calib_json:
        calib = load_chirp_calibration(args.chirp_calib_json)
        corrected_theta = apply_chirp_calibration(float(best_theta), calib)

    t0_global = (offset_samples + s_local) / fs
    t1_global = (offset_samples + e_local) / fs
    peak_time = peak_idx_global / fs

    print(f"\n=== {args.wav} ===")
    if args.time_range is not None:
        print(f"Search range: {float(args.time_range[0]):.2f}-{float(args.time_range[1]):.2f}s")
    print(f"Reference chirp: {args.ref_wav}")
    print(f"Compressed peak time: {peak_time:.5f}s")
    print(f"Peak window used: {t0_global:.5f}-{t1_global:.5f}s (len={(e_local - s_local)/fs:.5f}s)")
    print(f"Per-channel peak indices (local): {peak_indices}")
    print(
        f"Chirp-compressed MUSIC: best_theta={best_theta:.2f}° "
        f"sharpness={sharpness:.4f} fmin={float(args.fmin):.1f}Hz "
        f"fmax={float(args.fmax):.1f}Hz nfft={int(args.nfft)}"
    )
    if corrected_theta is not None:
        print(f"Chirp-calibrated theta: {corrected_theta:.2f}°")
    print("Top peaks:")
    for a, s in peaks:
        print(f"  theta={a:.2f}° score={s:.6f}")


if __name__ == "__main__":
    main()