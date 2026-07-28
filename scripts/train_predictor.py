#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from beamguard.train import train_predictor
from beamguard.utils import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the S32/S33 multimodal autoregressive forecaster.")
    parser.add_argument("--cfg", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    metrics = train_predictor(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
