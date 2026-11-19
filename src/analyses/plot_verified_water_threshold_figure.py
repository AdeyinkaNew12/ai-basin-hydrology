#!/usr/bin/env python3
"""
Reproduce the four-panel water proximity odds-ratio figure.

Data:
    verified_cluster_bootstrap_results.csv

Methods:
    Marginal odds ratios for observed infrastructure facilities
    versus basin-matched random controls.

    95% percentile confidence intervals from 2,000
    HydroBASINS Level 8 watershed-cluster bootstrap replicates.

Output:
    water_proximity_threshold_cluster_bootstrap.png

This script only plots validated results.
It does not recalculate odds ratios or bootstrap intervals.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT
    / "final_results"
    / "infrastructure_water_threshold_analysis"
)

INPUT = (
    BASE
    / "cluster_bootstrap"
    / "verified_cluster_bootstrap_results.csv"
)

OUT = BASE / "cluster_bootstrap"
OUT.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT / "water_proximity_threshold_cluster_bootstrap.png"


# ------------------------------------------------------------
# FIGURE SETTINGS
# ------------------------------------------------------------

SECTORS = ["AI", "Power", "TRI"]

FEATURES = [
    "Major rivers",
    "Lakes",
    "Coastline",
    "Any water",
]

THRESHOLDS = [1, 3, 5, 10]

COLORS = {
    "AI": "#1f77b4",
    "Power": "#d95f02",
    "TRI": "#1b9e77",
}


# ------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ------------------------------------------------------------

if not INPUT.exists():
    raise FileNotFoundError(
        f"Missing validated results:\n{INPUT}"
    )

df = pd.read_csv(INPUT)

required = [
    "sector",
    "feature",
    "threshold_km",
    "marginal_OR",
    "cluster_CI_low",
    "cluster_CI_high",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if len(df) != 48:
    raise ValueError(
        f"Expected 48 comparisons, found {len(df)}"
    )

keys = ["sector", "feature", "threshold_km"]

if df.duplicated(keys).any():
    raise ValueError("Duplicate sector-feature-threshold rows")

expected = {
    (sector, feature, threshold)
    for sector in SECTORS
    for feature in FEATURES
    for threshold in THRESHOLDS
}

actual = set(
    df[keys].itertuples(index=False, name=None)
)

if actual != expected:
    raise ValueError(
        "The CSV does not contain the expected 48 comparisons.\n"
        f"Missing: {expected - actual}\n"
        f"Unexpected: {actual - expected}"
    )

numeric = [
    "marginal_OR",
    "cluster_CI_low",
    "cluster_CI_high",
]

for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="raise")

if not np.isfinite(df[numeric].to_numpy()).all():
    raise ValueError("Non-finite odds ratios or confidence limits")

if (df[numeric] <= 0).any().any():
    raise ValueError("Odds ratios and CI limits must be positive")

if (
    df["cluster_CI_low"] > df["cluster_CI_high"]
).any():
    raise ValueError("Confidence interval bounds are reversed")


# ------------------------------------------------------------
# VERIFY ORIGINAL ODDS RATIOS
# ------------------------------------------------------------

original_file = (
    BASE / "water_proximity_threshold_odds_ratios.csv"
)

if original_file.exists():

    original = pd.read_csv(original_file)

    check = df.merge(
        original[keys + ["odds_ratio"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )

    if check["odds_ratio"].isna().any():
        raise ValueError("Missing original odds ratios")

    if not np.allclose(
        check["marginal_OR"],
        check["odds_ratio"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "Validated ORs differ from the original figure."
        )

    print("PASS: All 48 original odds ratios match.")


# ------------------------------------------------------------
# CREATE FIGURE
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.dpi": 300,
})

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13.5, 10),
    sharex=True,
)

for ax, feature in zip(axes.flat, FEATURES):

    for sector in SECTORS:

        sub = df[
            (df["sector"] == sector)
            & (df["feature"] == feature)
        ].sort_values("threshold_km")

        x = sub["threshold_km"].to_numpy(dtype=float)
        y = sub["marginal_OR"].to_numpy(dtype=float)

        low = sub["cluster_CI_low"].to_numpy(dtype=float)
        high = sub["cluster_CI_high"].to_numpy(dtype=float)

        if np.any(y < low) or np.any(y > high):
            raise ValueError(
                f"Point estimate outside bootstrap CI: "
                f"{sector}, {feature}"
            )

        yerr = np.vstack([
            y - low,
            high - y,
        ])

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            color=COLORS[sector],
            marker="o",
            markersize=5.5,
            linewidth=2,
            elinewidth=1.5,
            capsize=4,
            capthick=1.5,
            label=sector,
            zorder=3,
        )

    ax.axhline(
        y=1,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.85,
        zorder=1,
    )

    ax.set_title(feature)
    ax.set_xlabel("Distance threshold (km)")
    ax.set_ylabel("Odds ratio (95% CI)")
    ax.set_xticks(THRESHOLDS)

    ax.grid(
        True,
        color="#d9d9d9",
        linewidth=0.6,
        alpha=0.55,
        zorder=0,
    )

    ax.set_axisbelow(True)

    sub_feature = df[df["feature"] == feature]

    ymin = min(
        1.0,
        sub_feature["cluster_CI_low"].min()
    )

    ymax = max(
        1.0,
        sub_feature["cluster_CI_high"].max()
    )

    span = ymax - ymin
    margin = max(0.05, 0.08 * span)

    ax.set_ylim(
        max(0, ymin - margin),
        ymax + margin,
    )


# ------------------------------------------------------------
# AXES AND LEGEND
# ------------------------------------------------------------

for ax in axes[0, :]:
    ax.tick_params(axis="x", labelbottom=True)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    ncol=3,
    frameon=False,
)

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.08,
    top=0.91,
    wspace=0.16,
    hspace=0.27,
)


# ------------------------------------------------------------
# SAVE PNG ONLY
# ------------------------------------------------------------

fig.savefig(
    OUTPUT,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ------------------------------------------------------------
# FINAL VERIFICATION
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FOUR-PANEL FIGURE REGENERATED SUCCESSFULLY")
print("=" * 65)

print("Comparisons:", len(df))
print("Sectors:", ", ".join(SECTORS))
print("Features:", ", ".join(FEATURES))
print("Distance thresholds:", THRESHOLDS)

print("\nFigure saved:")
print(OUTPUT)
print(f"File size: {OUTPUT.stat().st_size:,} bytes")

print("\n10 KM ODDS RATIOS AND BOOTSTRAP CONFIDENCE INTERVALS")

print(
    df[df["threshold_km"] == 10][
        [
            "sector",
            "feature",
            "marginal_OR",
            "cluster_CI_low",
            "cluster_CI_high",
        ]
    ].round(4).to_string(index=False)
)

print("\nDONE.")
