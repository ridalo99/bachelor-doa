# File: src/scripts/eval_offline_v2.py
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

from doa.dsp import bandpass_sos
from doa.pipeline import auto_window_events_doa


@dataclass(frozen=True)
class ParsedName:
    expected_deg: Optional[float]
    take_idx: Optional[int]


def parse_name(path: str) -> ParsedName:
    name = os.path.basename(path)
    m_deg = re.search(r"ref_(\d{1,3})deg_", name)
    m_take = re.search(r"_take(\d+)\.wav$", name)
    expected = float(m_deg.group(1)) if m_deg else None
    take_idx = int(m_take.group(1)) if m_take else None
    return ParsedName(expected_deg=expected, take_idx=take_idx)


def circular_error_deg(pred: float, expected: float) -> float:
    d = (pred - expected) % 360.0
    d = d - 360.0 if d > 180.0 else d
    return float(d)


def run_one(
    wav_path: str,
    theta_offset_deg: float,
    bandpass: Optional[Tuple[float, float]],
    win_s: float,
    hop_s: float,
    srp_subband: int,
    sym_pair: bool,
    source_distance_m: Optional[float],
    ambig_eps: float,
    agg: str,
    auto_window_len_s: float,
    auto_window_hop_s: float,
    auto_window_expand_s: float,
    auto_window_topk: int,
    auto_window_min_gap_s: float,
    auto_dom_min: float,
    event_min_conf: float,
    event_min_dom: float,
    debug: bool,
) -> Tuple[float, float, int, int]:
    x, fs = sf.read(wav_path, always_2d=True)
    if bandpass is not None:
        x = bandpass_sos(x, fs, float(bandpass[0]), float(bandpass[1]))
    x_mono = np.mean(x, axis=1).astype(np.float64)

    final_theta, _events, final_dom, n_acc, n_total = auto_window_events_doa(
        x=x,
        fs=fs,
        x_mono=x_mono,
        search_range=(0.0, float(x.shape[0] / fs)),
        theta_offset_deg=float(theta_offset_deg),
        source_distance_m=source_distance_m,
        win_s=float(win_s),
        hop_s=float(hop_s),
        srp_subband=int(srp_subband),
        sym_pair=bool(sym_pair),
        ambig_eps=float(ambig_eps),
        agg=str(agg),
        auto_len_s=float(auto_window_len_s),
        auto_hop_s=float(auto_window_hop_s),
        auto_expand_s=float(auto_window_expand_s),
        auto_topk=int(auto_window_topk),
        auto_min_gap_s=float(auto_window_min_gap_s),
        auto_dom_min=float(auto_dom_min),
        event_min_conf=float(event_min_conf),
        event_min_dom=float(event_min_dom),
        debug=bool(debug),
    )
    return float(final_theta), float(final_dom), int(n_acc), int(n_total)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline evaluator for current auto-window DOA pipeline.")
    ap.add_argument("--audio-dir", default="audio")
    ap.add_argument("--pattern", default="ref_*deg_take*.wav")
    ap.add_argument("--theta-offset-deg", type=float, default=0.0)

    ap.add_argument("--bandpass", nargs=2, type=float, default=(700.0, 5000.0))
    ap.add_argument("--win-s", type=float, default=0.08)
    ap.add_argument("--hop-s", type=float, default=0.03)
    ap.add_argument("--srp-subband", type=int, default=16)
    ap.add_argument("--sym-pair", action="store_true")
    ap.add_argument("--source-distance-m", type=float, default=None)

    ap.add_argument("--ambig-eps", type=float, default=0.05)
    ap.add_argument("--agg", choices=["mode", "mean"], default="mode")

    ap.add_argument("--auto-window-len", type=float, default=0.30)
    ap.add_argument("--auto-window-hop", type=float, default=0.02)
    ap.add_argument("--auto-window-expand", type=float, default=0.12)
    ap.add_argument("--auto-window-topk", type=int, default=1)
    ap.add_argument("--auto-window-min-gap", type=float, default=0.35)
    ap.add_argument("--auto-dom-min", type=float, default=0.40)
    ap.add_argument("--event-min-conf", type=float, default=0.015)
    ap.add_argument("--event-min-dom", type=float, default=0.40)

    ap.add_argument("--out", default="results/offline_eval_v2.csv")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.audio_dir, args.pattern)))
    if not files:
        raise SystemExit(f"No files found: {os.path.join(args.audio_dir, args.pattern)}")

    rows = []
    unreadable = 0

    for f in files:
        meta = parse_name(f)
        try:
            pred, dom, n_acc, n_total = run_one(
                wav_path=f,
                theta_offset_deg=float(args.theta_offset_deg),
                bandpass=tuple(args.bandpass) if args.bandpass else None,
                win_s=float(args.win_s),
                hop_s=float(args.hop_s),
                srp_subband=int(args.srp_subband),
                sym_pair=bool(args.sym_pair),
                source_distance_m=(float(args.source_distance_m) if args.source_distance_m is not None else None),
                ambig_eps=float(args.ambig_eps),
                agg=str(args.agg),
                auto_window_len_s=float(args.auto_window_len),
                auto_window_hop_s=float(args.auto_window_hop),
                auto_window_expand_s=float(args.auto_window_expand),
                auto_window_topk=int(args.auto_window_topk),
                auto_window_min_gap_s=float(args.auto_window_min_gap),
                auto_dom_min=float(args.auto_dom_min),
                event_min_conf=float(args.event_min_conf),
                event_min_dom=float(args.event_min_dom),
                debug=bool(args.debug),
            )
        except Exception as e:
            unreadable += 1
            rows.append(
                {
                    "file": f,
                    "expected_deg": meta.expected_deg,
                    "take_idx": meta.take_idx,
                    "pred_deg": None,
                    "err_deg": None,
                    "abs_err_deg": None,
                    "dom_ratio": None,
                    "accepted": None,
                    "total_events": None,
                    "status": f"ERROR: {e}",
                }
            )
            continue

        err = None
        abs_err = None
        if meta.expected_deg is not None:
            err = circular_error_deg(pred, meta.expected_deg)
            abs_err = abs(err)

        rows.append(
            {
                "file": f,
                "expected_deg": meta.expected_deg,
                "take_idx": meta.take_idx,
                "pred_deg": round(pred, 3),
                "err_deg": (round(err, 3) if err is not None else None),
                "abs_err_deg": (round(abs_err, 3) if abs_err is not None else None),
                "dom_ratio": round(dom, 3),
                "accepted": n_acc,
                "total_events": n_total,
                "status": "OK",
            }
        )

    with open(args.out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(
            fp,
            fieldnames=[
                "file",
                "expected_deg",
                "take_idx",
                "pred_deg",
                "err_deg",
                "abs_err_deg",
                "dom_ratio",
                "accepted",
                "total_events",
                "status",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["status"] == "OK" and r["abs_err_deg"] is not None]
    abs_errs = np.array([float(r["abs_err_deg"]) for r in ok], dtype=float) if ok else np.array([], dtype=float)
    doms = np.array([float(r["dom_ratio"]) for r in rows if r["status"] == "OK" and r["dom_ratio"] is not None], dtype=float)

    print(f"Wrote: {args.out}")
    print(f"Total files: {len(rows)} | unreadable: {unreadable}")
    if abs_errs.size:
        print(
            f"Abs error mean: {np.mean(abs_errs):.2f}° | "
            f"median: {np.median(abs_errs):.2f}° | "
            f"max: {np.max(abs_errs):.2f}°"
        )
    if doms.size:
        print(f"dom_ratio mean: {np.mean(doms):.2f} | low(<0.60): {int(np.sum(doms < 0.60))}/{doms.size}")


if __name__ == "__main__":
    main()