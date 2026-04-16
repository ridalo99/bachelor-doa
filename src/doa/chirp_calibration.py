# File: src/doa/chirp_calibration.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ChirpCalPoint:
    known_deg: float
    raw_deg: float


def _norm_deg(x: float) -> float:
    return float(x) % 360.0


def _unwrap_deg_seq(vals: Sequence[float]) -> np.ndarray:
    if not vals:
        return np.array([], dtype=np.float64)
    arr = np.asarray([_norm_deg(v) for v in vals], dtype=np.float64)
    out = [arr[0]]
    for v in arr[1:]:
        cand = float(v)
        prev = float(out[-1])
        while cand - prev > 180.0:
            cand -= 360.0
        while cand - prev < -180.0:
            cand += 360.0
        out.append(cand)
    return np.asarray(out, dtype=np.float64)


def build_chirp_calibration(points: Sequence[Tuple[float, float]]) -> Dict[str, object]:
    if len(points) < 2:
        raise ValueError("Need at least 2 chirp calibration points")

    pts = [ChirpCalPoint(known_deg=float(k), raw_deg=float(r)) for k, r in points]
    pts = sorted(pts, key=lambda p: _norm_deg(p.raw_deg))

    raw_sorted = [_norm_deg(p.raw_deg) for p in pts]
    known_sorted = [_norm_deg(p.known_deg) for p in pts]

    raw_unwrapped = _unwrap_deg_seq(raw_sorted)
    known_unwrapped = _unwrap_deg_seq(known_sorted)

    refs = [
        {
            "known_deg": float(k),
            "raw_deg": float(r),
        }
        for k, r in zip(known_sorted, raw_sorted)
    ]

    return {
        "kind": "chirp_piecewise_linear_v1",
        "refs": refs,
        "raw_unwrapped": [float(v) for v in raw_unwrapped],
        "known_unwrapped": [float(v) for v in known_unwrapped],
        "notes": "Apply only to chirp-compressed path, not to horn/outdoor pipeline.",
    }


def save_chirp_calibration(path: str, calib: Dict[str, object]) -> None:
    payload = {
        "kind": calib["kind"],
        "refs": calib["refs"],
        "notes": calib["notes"],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_chirp_calibration(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    refs = payload.get("refs", [])
    if len(refs) < 2:
        raise ValueError("Invalid chirp calibration file: need at least 2 refs")

    points = [(float(r["known_deg"]), float(r["raw_deg"])) for r in refs]
    return build_chirp_calibration(points)


def apply_chirp_calibration(raw_deg: float, calib: Dict[str, object]) -> float:
    raw_vals = np.asarray(calib["raw_unwrapped"], dtype=np.float64)
    known_vals = np.asarray(calib["known_unwrapped"], dtype=np.float64)

    if raw_vals.size < 2:
        return _norm_deg(raw_deg)

    raw_in = _norm_deg(float(raw_deg))

    raw_ext = np.concatenate(
        [
            np.array([raw_vals[0] - 360.0], dtype=np.float64),
            raw_vals,
            np.array([raw_vals[-1] + 360.0], dtype=np.float64),
        ]
    )
    known_ext = np.concatenate(
        [
            np.array([known_vals[0] - 360.0], dtype=np.float64),
            known_vals,
            np.array([known_vals[-1] + 360.0], dtype=np.float64),
        ]
    )

    candidates = [raw_in - 360.0, raw_in, raw_in + 360.0]
    best_x = min(candidates, key=lambda x: np.min(np.abs(raw_ext - x)))

    y = np.interp(best_x, raw_ext, known_ext)
    return _norm_deg(float(y))