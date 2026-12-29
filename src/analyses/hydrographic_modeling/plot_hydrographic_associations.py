from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter


# =====================================================
# 1. INPUT DATA
# =====================================================

import argparse

parser = argparse.ArgumentParser(
    description="Generate the publication hydrographic figure."
)

parser.add_argument(
    "--run-dir",
    required=True,
    type=Path
)

args = parser.parse_args()

ROOT = args.run_dir.expanduser().resolve() / "manuscript_outputs"

SOURCE = ROOT / "Figure_hydrographic_associations_data.csv"

data = pd.read_csv(SOURCE)

assert len(data) == 20

assert not data.duplicated(
    ["analysis", "predictor", "model"]
).any()

assert set(data["model"]) == {
    "M1_hydrographic",
    "M3_combined"
}

assert np.isfinite(
    data[["odds_ratio", "ci_lower", "ci_upper", "q_value"]]
).all().all()

assert (data["ci_lower"] > 0).all()

assert (
    data["ci_lower"] <= data["odds_ratio"]
).all()

assert (
    data["odds_ratio"] <= data["ci_upper"]
).all()

data["significant"] = data["q_value"] < 0.05


# =====================================================
# 2. PUBLICATION STYLE
# =====================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,

    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


# =====================================================
# 3. COMPARISON LABELS
# =====================================================

analyses = [
    "A_AI",
    "A_Power",
    "A_TRI",
    "B_AI_vs_Power",
    "B_AI_vs_TRI"
]

labels = [
    "AI vs. random",
    "Power vs. random",
    "TRI vs. random",
    "AI vs. power",
    "AI vs. TRI"
]

positions = dict(
    zip(
        analyses,
        [4.5, 3.5, 2.5, 1.1, 0.1]
    )
)


# =====================================================
# 4. MODEL STYLES
# =====================================================

styles = {

    "M1_hydrographic": {
        "color": "#666666",
        "marker": "o",
        "offset": 0.14,
        "label": "M1: Hydrography only"
    },

    "M3_combined": {
        "color": "#0072B2",
        "marker": "s",
        "offset": -0.14,
        "label": "M3: Development-adjusted"
    }
}


# =====================================================
# 5. FIGURE LAYOUT
# =====================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.2, 3.7),
    sharey=True
)

fig.subplots_adjust(
    left=0.23,
    right=0.98,
    bottom=0.17,
    top=0.81,
    wspace=0.14
)

predictors = [
    "log_river_distance",
    "log_lake_distance"
]

titles = [
    "(a) River distance",
    "(b) Lake/reservoir distance"
]

xmin = 0.20
xmax = 2.60

ticks = [0.25, 0.5, 1, 2]

# Ensure no confidence interval is clipped.

assert data["ci_lower"].min() > xmin

assert data["ci_upper"].max() < xmax


# =====================================================
# 6. FOREST PLOTS
# =====================================================

plotted = 0

for ax, predictor, title in zip(
    axes,
    predictors,
    titles
):

    ax.set_xscale("log")

    ax.set_xlim(xmin, xmax)

    ax.set_ylim(-0.4, 5.0)

    ax.xaxis.set_major_locator(
        FixedLocator(ticks)
    )

    ax.xaxis.set_major_formatter(
        FixedFormatter(["0.25", "0.5", "1", "2"])
    )

    ax.minorticks_off()

    # Null association reference.

    ax.axvline(
        1,
        color="#999999",
        linestyle=(0, (4, 3)),
        linewidth=0.8,
        zorder=1
    )

    # No unnecessary gridlines.

    ax.grid(False)

    for analysis in analyses:

        for model, style in styles.items():

            selected = data.loc[
                data["analysis"].eq(analysis)
                & data["predictor"].eq(predictor)
                & data["model"].eq(model)
            ]

            assert len(selected) == 1

            r = selected.iloc[0]

            estimate = r["odds_ratio"]

            lower = r["ci_lower"]

            upper = r["ci_upper"]

            y = (
                positions[analysis]
                + style["offset"]
            )

            ax.errorbar(
                estimate,
                y,

                xerr=[
                    [estimate - lower],
                    [upper - estimate]
                ],

                fmt=style["marker"],

                color=style["color"],

                markerfacecolor=(
                    style["color"]
                    if r["significant"]
                    else "white"
                ),

                markeredgecolor=style["color"],

                markersize=4.6,

                markeredgewidth=0.9,

                elinewidth=1.0,

                capsize=2,

                capthick=0.8,

                zorder=3
            )

            plotted += 1

    ax.set_title(
        title,
        loc="left",
        fontweight="semibold",
        pad=10
    )

    ax.set_yticks(
        list(positions.values())
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=7
    )

    ax.tick_params(
        axis="x",
        length=3,
        width=0.7,
        pad=4
    )

axes[0].set_yticklabels(labels)

axes[1].tick_params(
    axis="y",
    labelleft=False
)


# =====================================================
# 7. SHARED LEGEND
# =====================================================

handles = [
    Line2D(
        [0],
        [0],

        color=style["color"],

        marker=style["marker"],

        markersize=4.6,

        linewidth=1,

        label=style["label"]
    )
    for style in styles.values()
]

fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.60, 0.97),
    ncol=2,
    frameon=False,
    handlelength=1.5,
    columnspacing=1.4
)


# =====================================================
# 8. SHARED X-AXIS LABEL
# =====================================================

fig.text(
    0.605,
    0.055,
    "Interquartile odds ratio",
    ha="center",
    fontsize=9.5
)


# =====================================================
# 9. SAVE PUBLICATION FIGURE
# =====================================================

assert plotted == 20

for extension in ["png", "pdf"]:

    filename = ROOT / (
        "figure4_hydrographic_associations."
        + extension
    )

    fig.savefig(
        filename,
        dpi=600,
        facecolor="white"
    )

    assert filename.is_file()

    assert filename.stat().st_size > 0

    print("Saved:", filename)

plt.close(fig)

print("\nFIGURE GENERATION: PASS")
print("Estimates plotted: 20")
print("Confidence intervals clipped: NO")
print("Original statistical results modified: NO")
print("Regression models refitted: NO")
