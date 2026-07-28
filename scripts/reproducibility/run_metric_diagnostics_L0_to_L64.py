import pandas as pd
import re
from pathlib import Path

csv_path = Path("metric_audit_brier_distance_powermae.csv")
if not csv_path.exists():
    raise FileNotFoundError(f"Could not find {csv_path}")

df = pd.read_csv(csv_path)

metric_cols = ["brier", "beam_distance_agreement", "power_mae"]

for c in ["top1", "top3", "top5", "nll", "ece"] + metric_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")


def extract_meta(exp):
    exp = str(exp)
    meta = {}

    m = re.search(r"modalities=([^|]+)", exp)
    if m:
        meta["modalities"] = m.group(1).strip()

    m = re.search(r"seed=(\d+)", exp)
    if m:
        meta["seed"] = int(m.group(1))

    m = re.search(r"__L=(\d+)__", exp)
    if m:
        meta["L"] = int(m.group(1))

    return meta


def add_meta(frame):
    frame = frame.copy()
    meta = frame["experiment"].apply(extract_meta)
    frame["modalities"] = meta.apply(lambda d: d.get("modalities"))
    frame["seed"] = meta.apply(lambda d: d.get("seed"))
    frame["L"] = meta.apply(lambda d: d.get("L"))
    return frame


def pretty_modality_name(s):
    mapping = {
        "image+radar+lidar+gps": "C+R+Lid+G",
        "power": "Pwr only",
        "gps+power": "G+Pwr",
        "gps+lidar+power": "G+Lid+Pwr",
        "image+radar+lidar+gps+power": "C+R+Lid+G+Pwr",
    }
    return mapping.get(str(s), str(s))


def summarize(frame):
    rows = []

    for (mods, L), g in frame.groupby(["modalities", "L"], dropna=False):
        row = {
            "Regime": pretty_modality_name(mods),
            "modalities": mods,
            "L": int(L) if pd.notna(L) else L,
            "N": len(g),
        }

        for m in metric_cols:
            mean = g[m].mean()
            std = g[m].std()

            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = std

            if pd.isna(std):
                row[m] = f"{mean:.4f}"
            else:
                row[m] = f"{mean:.4f} ± {std:.4f}"

        rows.append(row)

    raw = pd.DataFrame(rows)

    regime_order = {
        "C+R+Lid+G": 0,
        "G+Pwr": 1,
        "G+Lid+Pwr": 2,
        "C+R+Lid+G+Pwr": 3,
    }

    raw["regime_order"] = raw["Regime"].map(regime_order).fillna(99)
    raw = raw.sort_values(["L", "regime_order"]).reset_index(drop=True)
    raw = raw.drop(columns=["regime_order"])

    display = raw[
        ["Regime", "L", "N", "brier", "beam_distance_agreement", "power_mae"]
    ].rename(
        columns={
            "brier": "Brier ↓",
            "beam_distance_agreement": "DBA@3 ↑",
            "power_mae": "Power MAE ↓",
        }
    )

    return raw, display


# ============================================================
# L = 0 sensor-only reference from Stage 4
# ============================================================
stage4 = df[
    df["source_file"].str.contains(
        "publication_evidence_v1/summaries/stage4_multiseed_regime_comparison_final__suite_summary.csv",
        regex=False,
        na=False,
    )
].copy()

stage4 = add_meta(stage4)

stage4_L0 = stage4[
    (stage4["modalities"] == "image+radar+lidar+gps")
    & (stage4["L"] == 0)
].copy()


# ============================================================
# L = 8,16,32,64 budget sweep rows from Stage 5
# ============================================================
stage5 = df[
    df["source_file"].str.contains(
        "publication_evidence_v1/summaries/stage5_multiseed_budget_sweep_merged__suite_summary.csv",
        regex=False,
        na=False,
    )
].copy()

stage5 = add_meta(stage5)

valid_stage5_modalities = [
    "gps+power",
    "gps+lidar+power",
    "image+radar+lidar+gps+power",
]

stage5_budget = stage5[
    stage5["modalities"].isin(valid_stage5_modalities)
    & stage5["L"].isin([8, 16, 32, 64])
].copy()


# ============================================================
# Combined L = 0,8,16,32,64 table
# ============================================================
combined = pd.concat([stage4_L0, stage5_budget], ignore_index=True)

if combined.empty:
    raise RuntimeError("No combined L=0,8,16,32,64 rows found. Check source_file paths in the audit CSV.")

raw, display = summarize(combined)

raw.to_csv("diagnostics_budget_L0_8_16_32_64_brier_dba_powermae_raw.csv", index=False)
display.to_csv("diagnostics_budget_L0_8_16_32_64_brier_dba_powermae_display.csv", index=False)
display.to_latex(
    "diagnostics_budget_L0_8_16_32_64_brier_dba_powermae.tex",
    index=False,
    escape=False,
)

print("\n============================================================")
print("COMBINED BEAM-BUDGET DIAGNOSTICS, L = 0,8,16,32,64")
print("============================================================")
print(display.to_string(index=False))

print("\nSaved:")
print("diagnostics_budget_L0_8_16_32_64_brier_dba_powermae_raw.csv")
print("diagnostics_budget_L0_8_16_32_64_brier_dba_powermae_display.csv")
print("diagnostics_budget_L0_8_16_32_64_brier_dba_powermae.tex")
