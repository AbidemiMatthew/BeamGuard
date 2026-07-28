from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd


# ============================================================
# Input and output paths
# ============================================================
INPUT = Path(
    "/path/to/BeamGuard_cache/results/"
    "stage7_risk_sweep_merged/quantitative_tradeoff/"
    "risk_budget_tradeoff_raw.csv"
)

LOCAL_OUT = Path("figs")
T7_OUT = INPUT.parent

LOCAL_OUT.mkdir(parents=True, exist_ok=True)
T7_OUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(
        f"Could not find the Stage-7 risk-sweep summary:\n{INPUT}"
    )


# ============================================================
# Load and validate data
# ============================================================
df = pd.read_csv(INPUT)

required_columns = [
    "Regime",
    "beta",
    "outage_mean",
    "outage_std",
    "gain_mean",
    "gain_std",
    "switch_mean",
    "switch_std",
    "n_seeds",
]

missing_columns = [
    column for column in required_columns if column not in df.columns
]

if missing_columns:
    raise KeyError(
        f"Missing required columns: {missing_columns}\n"
        f"Available columns: {list(df.columns)}"
    )

numeric_columns = [
    "beta",
    "outage_mean",
    "outage_std",
    "gain_mean",
    "gain_std",
    "switch_mean",
    "switch_std",
    "n_seeds",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

if not np.isfinite(df[numeric_columns].to_numpy()).all():
    raise RuntimeError("The risk-sweep summary contains non-finite values.")

expected_regimes = [
    "G+Lid+Pwr",
    "C+R+Lid+G+Pwr",
]

expected_betas = [0.05, 0.10, 0.15]

for regime in expected_regimes:
    part = df[df["Regime"] == regime].copy()

    if len(part) != 3:
        raise RuntimeError(
            f"Expected three beta values for {regime}, found {len(part)}."
        )

    actual_betas = sorted(part["beta"].round(2).tolist())

    if actual_betas != expected_betas:
        raise RuntimeError(
            f"Unexpected beta values for {regime}: {actual_betas}"
        )

    if not (part["n_seeds"].astype(int) == 5).all():
        raise RuntimeError(
            f"Not all rows for {regime} contain five random seeds."
        )

regime_order = {
    "G+Lid+Pwr": 0,
    "C+R+Lid+G+Pwr": 1,
}

df["regime_order"] = df["Regime"].map(regime_order)

df = (
    df.sort_values(["regime_order", "beta"])
      .reset_index(drop=True)
)


# ============================================================
# IEEE-compatible plotting defaults
# ============================================================
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 6.8,
        "lines.linewidth": 1.15,
        "lines.markersize": 4.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": False,
    }
)


# ============================================================
# Create the three-panel figure
# IEEE two-column width is approximately 7.16 inches
# ============================================================
fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(7.16, 2.42),
)

markers = ["o", "s"]
line_styles = ["-", "--"]

plot_specs = [
    {
        "axis": axes[0],
        "mean": "outage_mean",
        "std": "outage_std",
        "ylabel": r"$P_{\mathrm{out}}(0.40)$",
        "panel": "(a)",
    },
    {
        "axis": axes[1],
        "mean": "gain_mean",
        "std": "gain_std",
        "ylabel": r"$R_{\mathrm{gain}}$",
        "panel": "(b)",
    },
    {
        "axis": axes[2],
        "mean": "switch_mean",
        "std": "switch_std",
        "ylabel": r"$R_{\mathrm{sw}}$",
        "panel": "(c)",
    },
]


# ============================================================
# Plot both operating regimes
# ============================================================
for regime_index, regime in enumerate(expected_regimes):
    part = (
        df[df["Regime"] == regime]
        .sort_values("beta")
        .reset_index(drop=True)
    )

    for spec in plot_specs:
        axis = spec["axis"]

        axis.errorbar(
            part["beta"],
            part[spec["mean"]],
            yerr=part[spec["std"]],
            marker=markers[regime_index],
            linestyle=line_styles[regime_index],
            linewidth=1.15,
            markersize=4.2,
            capsize=2.4,
            capthick=0.8,
            elinewidth=0.8,
            label=regime,
        )


# ============================================================
# Axis formatting
# ============================================================
for spec in plot_specs:
    axis = spec["axis"]

    # No subplot title is added.
    axis.set_xlabel(r"Risk budget, $\beta$")
    axis.set_ylabel(spec["ylabel"])

    axis.set_xticks(expected_betas)
    axis.xaxis.set_major_formatter(
        FormatStrFormatter("%.2f")
    )

    axis.grid(
        True,
        which="major",
        linestyle=":",
        linewidth=0.55,
        alpha=0.75,
    )

    axis.set_axisbelow(True)

    # Minimal panel identifier below each subplot.
    axis.text(
        0.5,
        -0.35,
        spec["panel"],
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )


# ============================================================
# Tick formatting
# ============================================================
axes[0].yaxis.set_major_formatter(
    FormatStrFormatter("%.4f")
)

axes[1].yaxis.set_major_formatter(
    FormatStrFormatter("%.3f")
)

axes[2].yaxis.set_major_formatter(
    FormatStrFormatter("%.3f")
)


# ============================================================
# Add sensible vertical margins
# Extra upper space in panel (c) accommodates the internal legend
# ============================================================
def set_errorbar_limits(
    axis,
    mean_column,
    std_column,
    lower_padding=0.12,
    upper_padding=0.12,
):
    lower = np.min(
        df[mean_column].to_numpy()
        - df[std_column].to_numpy()
    )

    upper = np.max(
        df[mean_column].to_numpy()
        + df[std_column].to_numpy()
    )

    span = upper - lower

    if span <= 0:
        span = max(abs(upper), 1.0) * 0.05

    axis.set_ylim(
        lower - lower_padding * span,
        upper + upper_padding * span,
    )


set_errorbar_limits(
    axes[0],
    "outage_mean",
    "outage_std",
    lower_padding=0.10,
    upper_padding=0.10,
)

set_errorbar_limits(
    axes[1],
    "gain_mean",
    "gain_std",
    lower_padding=0.10,
    upper_padding=0.10,
)

set_errorbar_limits(
    axes[2],
    "switch_mean",
    "switch_std",
    lower_padding=0.10,
    upper_padding=0.23,
)


# ============================================================
# Place the common legend inside panel (c)
# ============================================================
handles, labels = axes[2].get_legend_handles_labels()

axes[2].legend(
    handles,
    labels,
    loc="upper right",
    ncol=1,
    frameon=True,
    framealpha=0.94,
    edgecolor="0.45",
    fancybox=False,
    borderpad=0.35,
    labelspacing=0.28,
    handlelength=1.65,
    handletextpad=0.55,
)


# ============================================================
# Layout
# ============================================================
fig.align_ylabels(axes)

fig.subplots_adjust(
    left=0.078,
    right=0.992,
    bottom=0.285,
    top=0.965,
    wspace=0.40,
)


# ============================================================
# Save vector and high-resolution raster outputs
# ============================================================
output_names = [
    "fig_risk_budget_sensitivity.pdf",
    "fig_risk_budget_sensitivity.eps",
    "fig_risk_budget_sensitivity.png",
]

for output_name in output_names:
    local_path = LOCAL_OUT / output_name
    t7_path = T7_OUT / output_name

    save_options = {
        "bbox_inches": "tight",
        "pad_inches": 0.02,
    }

    if output_name.endswith(".png"):
        save_options["dpi"] = 600
    elif output_name.endswith(".eps"):
        save_options["dpi"] = 600

    fig.savefig(local_path, **save_options)

    # Copy the local output to T7 so both versions are identical.
    shutil.copy2(local_path, t7_path)


plt.close(fig)


# ============================================================
# Report outputs and plotted values
# ============================================================
print("\n============================================================")
print("IEEE-COMPLIANT RISK-BUDGET FIGURE GENERATED")
print("============================================================")

for output_name in output_names:
    print("Local:", LOCAL_OUT / output_name)
    print("T7:   ", T7_OUT / output_name)

print("\nLegend location: inside panel (c), upper right")
print("Subplot titles: removed")
print("Panel identifiers: (a), (b), and (c) below the axes")

print("\nPlotted values:")
print(
    df[
        [
            "Regime",
            "beta",
            "outage_mean",
            "outage_std",
            "gain_mean",
            "gain_std",
            "switch_mean",
            "switch_std",
            "n_seeds",
        ]
    ].to_string(index=False)
)
