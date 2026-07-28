#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_protocol_bars(df: pd.DataFrame, out_dir: Path) -> None:
    if "test_calibrated.top1" not in df.columns:
        return
    g = df.groupby("protocol", as_index=False)[["test_calibrated.top1", "test_calibrated.top3", "test_calibrated.top5"]].mean()
    x = range(len(g))
    fig = plt.figure(figsize=(9, 4.5))
    ax = fig.add_subplot(111)
    ax.bar([i - 0.25 for i in x], g["test_calibrated.top1"], width=0.25, label="Top-1")
    ax.bar(x, g["test_calibrated.top3"], width=0.25, label="Top-3")
    ax.bar([i + 0.25 for i in x], g["test_calibrated.top5"], width=0.25, label="Top-5")
    ax.set_xticks(list(x))
    ax.set_xticklabels(g["protocol"], rotation=25, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Predictor accuracy by protocol")
    ax.legend()
    _save(fig, out_dir / "predictor_topk_by_protocol.png")


def plot_planner_tradeoff(df: pd.DataFrame, out_dir: Path) -> None:
    needed = {"planner_outage", "planner_gain_ratio", "protocol"}
    if not needed.issubset(df.columns):
        return
    g = df.groupby("protocol", as_index=False)[["planner_outage", "planner_gain_ratio"]].mean()
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    ax.scatter(g["planner_outage"], g["planner_gain_ratio"])
    for _, row in g.iterrows():
        ax.annotate(row["protocol"], (row["planner_outage"], row["planner_gain_ratio"]))
    ax.set_xlabel("Outage")
    ax.set_ylabel("Gain ratio")
    ax.set_title("Planner utility-safety tradeoff")
    _save(fig, out_dir / "planner_tradeoff.png")


def plot_calibration(df: pd.DataFrame, out_dir: Path) -> None:
    needed = {"test_uncalibrated.ece", "test_calibrated.ece", "protocol"}
    if not needed.issubset(df.columns):
        return
    g = df.groupby("protocol", as_index=False)[["test_uncalibrated.ece", "test_calibrated.ece"]].mean()
    x = range(len(g))
    fig = plt.figure(figsize=(8.5, 4.5))
    ax = fig.add_subplot(111)
    ax.bar([i - 0.2 for i in x], g["test_uncalibrated.ece"], width=0.4, label="Uncalibrated")
    ax.bar([i + 0.2 for i in x], g["test_calibrated.ece"], width=0.4, label="Calibrated")
    ax.set_xticks(list(x))
    ax.set_xticklabels(g["protocol"], rotation=25, ha="right")
    ax.set_ylabel("ECE")
    ax.set_title("Calibration reduces ECE")
    ax.legend()
    _save(fig, out_dir / "calibration_ece.png")


def plot_modality_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    needed = {"modalities", "planner_outage", "planner_gain_ratio"}
    if not needed.issubset(df.columns):
        return
    g = df.groupby("modalities", as_index=False)[["planner_outage", "planner_gain_ratio"]].mean()
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    ax.bar(g["modalities"], g["planner_outage"])
    ax.set_xticklabels(g["modalities"], rotation=25, ha="right")
    ax.set_ylabel("Outage")
    ax.set_title("Modality ablation: planner outage")
    _save(fig, out_dir / "modality_ablation_outage.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Make manuscript-quality summary figures from suite_summary.csv.")
    parser.add_argument("--summary_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.summary_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_protocol_bars(df, out_dir)
    plot_planner_tradeoff(df, out_dir)
    plot_calibration(df, out_dir)
    plot_modality_ablation(df, out_dir)
    print(f"Figures saved under {out_dir}")


if __name__ == "__main__":
    main()
