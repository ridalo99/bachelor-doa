# File: src/scripts/11_chirp_calibration_debug.py
from __future__ import annotations

import argparse
from typing import List, Tuple

from doa.chirp_calibration import (
    apply_chirp_calibration,
    build_chirp_calibration,
    save_chirp_calibration,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build/test separate chirp calibration curve.")
    p.add_argument("--save-json", default=None, help="Optional output JSON path")
    p.add_argument(
        "--ref",
        action="append",
        default=[],
        help="Calibration point in format known=raw, e.g. 30=12",
    )
    p.add_argument(
        "--test-raw",
        action="append",
        default=[],
        help="Optional raw angle(s) to map through the chirp calibration",
    )
    return p.parse_args()


def _parse_refs(items: List[str]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Bad --ref '{item}', expected known=raw")
        known_s, raw_s = item.split("=", 1)
        out.append((float(known_s), float(raw_s)))
    return out


def main() -> None:
    args = parse_args()
    refs = _parse_refs(args.ref)
    calib = build_chirp_calibration(refs)

    print("Chirp calibration refs:")
    for r in calib["refs"]:
        print(f"  known={float(r['known_deg']):.2f}° raw={float(r['raw_deg']):.2f}°")

    if args.save_json:
        save_chirp_calibration(args.save_json, calib)
        print(f"\nSaved: {args.save_json}")

    if args.test_raw:
        print("\nTest mapping:")
        for x in args.test_raw:
            raw = float(x)
            corrected = apply_chirp_calibration(raw, calib)
            print(f"  raw={raw:.2f}° -> corrected={corrected:.2f}°")


if __name__ == "__main__":
    main()