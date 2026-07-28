#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Make the project root importable even when this file is run as
# `python scripts/audit_power_budget_mask.py ...` from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from beamguard.data import WindowedForecastDataset, make_protocol_splits  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit modality gating and power-budget masking on sampled windows.")
    ap.add_argument("--cfg", required=True, type=str)
    ap.add_argument("--split", default="train", choices=["train", "val", "calib", "test"])
    ap.add_argument("--samples", default=16, type=int)
    ap.add_argument("--out_json", default=None, type=str)
    args = ap.parse_args()

    cfg_path = Path(args.cfg).expanduser().resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(
        manifest=manifest,
        protocol=str(cfg["protocol"]),
        target_shot_frac=cfg.get("target_shot_frac"),
    )

    modalities = list(cfg.get("modalities_active", cfg.get("modalities", ["image", "radar", "lidar", "gps", "power"])))
    ds = WindowedForecastDataset(
        manifest=splits[args.split],
        root_dir=cfg["data_root"],
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        stride=int(cfg.get("stride", 1)),
        include_modalities=tuple(modalities),
        image_size=tuple(cfg.get("image_size", [224, 224])),
        radar_size=tuple(cfg.get("radar_size", [128, 128])),
        lidar_size=tuple(cfg.get("lidar_size", [128, 128])),
        power_budget_L=int(cfg.get("power_budget_L", cfg.get("num_beams", 64))),
        power_sampling_policy=str(cfg.get("power_sampling_policy", "full")),
        use_power_observation_mask=bool(cfg.get("use_power_observation_mask", False)),
    )

    n = min(int(args.samples), len(ds))
    expected_L = int(cfg.get("power_budget_L", cfg.get("num_beams", 64)))
    num_beams = int(cfg.get("num_beams", 64))
    use_mask = bool(cfg.get("use_power_observation_mask", False))
    power_active = "power" in modalities

    summary = {
        "cfg": str(cfg_path),
        "split": args.split,
        "samples_checked": int(n),
        "modalities_active": modalities,
        "power_active": power_active,
        "power_budget_L": expected_L,
        "power_sampling_policy": str(cfg.get("power_sampling_policy", "full")),
        "use_power_observation_mask": use_mask,
        "issues": [],
        "sample_checks": [],
    }

    expected_tensor_keys = {
        "image": "image_hist",
        "radar": "radar_hist",
        "lidar": "lidar_hist",
        "gps": "gps_hist",
        "power": "power_hist",
    }

    for i in range(n):
        batch = ds[i]
        keys = set(batch.keys())
        rec = {
            "idx": i,
            "segment_id": str(batch.get("segment_id")),
            "history_frame_idx_start": int(batch.get("history_frame_idx_start", -1)),
            "future_frame_idx_start": int(batch.get("future_frame_idx_start", -1)),
            "keys": sorted(keys),
        }

        # Basic chronology / no same-time leakage.
        if rec["future_frame_idx_start"] < rec["history_frame_idx_start"] + int(cfg["history"]):
            summary["issues"].append(f"chronology violation at sample {i}")

        # Modalities presence / absence in history tensors.
        for m, key in expected_tensor_keys.items():
            present = key in keys
            should_present = (m in modalities)
            if present != should_present:
                summary["issues"].append(
                    f"modality presence mismatch sample={i} modality={m} key={key} present={present} should_present={should_present}"
                )

        # Targets must always be present regardless of ablated history modalities.
        for key in ["beam_future", "power_future", "best_beam_hist"]:
            if key not in keys:
                summary["issues"].append(f"missing required target/history key={key} at sample {i}")

        if power_active:
            power_hist = batch["power_hist"].cpu().numpy()
            rec["power_hist_shape"] = list(power_hist.shape)
            if power_hist.shape[-1] != num_beams:
                summary["issues"].append(f"power_hist last dim != num_beams at sample {i}: {power_hist.shape[-1]} vs {num_beams}")

            if "power_hist_mask" in keys:
                mask = batch["power_hist_mask"].cpu().numpy()
                rec["power_hist_mask_shape"] = list(mask.shape)
                per_step_counts = mask.sum(axis=-1).astype(int).tolist()
                rec["power_mask_counts"] = per_step_counts
                expected_count = max(0, min(expected_L, num_beams))
                if any(c != expected_count for c in per_step_counts):
                    summary["issues"].append(f"mask count mismatch at sample {i}: got {per_step_counts}, expected {expected_count}")
                if not np.allclose(power_hist * (1.0 - mask), 0.0, atol=1e-6):
                    summary["issues"].append(f"unmasked power leakage at sample {i}")
            else:
                rec["power_hist_mask_shape"] = None
                if use_mask:
                    summary["issues"].append(f"mask requested in cfg but absent in sample {i}")
                # If no mask is carried and L=0, history power must be all zeros.
                if expected_L == 0 and not np.allclose(power_hist, 0.0, atol=1e-6):
                    summary["issues"].append(f"power budget 0 but nonzero power_hist at sample {i}")
        else:
            # Power history should be absent, but power_future target remains available.
            for key in ["power_hist", "power_hist_mask"]:
                if key in keys:
                    summary["issues"].append(f"power inactive but {key} present at sample {i}")
            if "power_future" not in keys:
                summary["issues"].append(f"power_future target missing at sample {i}")

        summary["sample_checks"].append(rec)

    summary["n_issues"] = len(summary["issues"])
    out_json = Path(args.out_json) if args.out_json else cfg_path.with_name(cfg_path.stem + f".{args.split}.audit_power_budget_mask.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["issues"]:
        raise SystemExit("AUDIT FAILED: " + "; ".join(summary["issues"][:20]))


if __name__ == "__main__":
    main()
