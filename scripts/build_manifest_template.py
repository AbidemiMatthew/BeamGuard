#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def infer_best_beam(power_path: Path) -> int:
    power = np.load(power_path, allow_pickle=False).reshape(-1)
    return int(np.argmax(power))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a manifest CSV from a standardized preprocessed folder.")
    parser.add_argument("--root", type=str, required=True, help="Folder containing scenario32/ and scenario33/")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--gps_dim", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.root)
    rows = []

    for scenario in [32, 33]:
        scenario_dir = root / f"scenario{scenario}"
        if not scenario_dir.exists():
            continue

        for segment_dir in sorted((scenario_dir / "power").glob("*")):
            if not segment_dir.is_dir():
                continue
            segment_id = segment_dir.name
            power_files = sorted(segment_dir.glob("*.npy"))
            for frame_idx, power_path in enumerate(power_files):
                stem = power_path.stem
                image_path = scenario_dir / "img" / segment_id / f"{stem}.jpg"
                radar_path = scenario_dir / "radar" / segment_id / f"{stem}.npy"
                lidar_path = scenario_dir / "lidar" / segment_id / f"{stem}.npy"
                gps_path = scenario_dir / "gps" / segment_id / f"{stem}.npy"
                if not (image_path.exists() and radar_path.exists() and lidar_path.exists() and gps_path.exists()):
                    continue
                rows.append(
                    {
                        "scenario": scenario,
                        "segment_id": segment_id,
                        "frame_idx": frame_idx,
                        "timestamp_ms": frame_idx * 100,
                        "best_beam": infer_best_beam(power_path),
                        "image_path": str(image_path.relative_to(root)),
                        "radar_path": str(radar_path.relative_to(root)),
                        "lidar_path": str(lidar_path.relative_to(root)),
                        "gps_path": str(gps_path.relative_to(root)),
                        "power_path": str(power_path.relative_to(root)),
                    }
                )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(manifest)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
