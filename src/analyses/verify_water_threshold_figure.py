from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(
    "/mnt/disk3/aoolaseinde/projects/"
    "integrated_dc_water_pathways/results/"
    "water_proximity_threshold_ord5"
)

OUT = Path(
    "final_results/infrastructure_water_threshold_analysis/"
    "cluster_bootstrap"
)
OUT.mkdir(parents=True, exist_ok=True)

SECTORS = {
    "AI": ("data_center", 1383),
    "Power": ("power_plant", 15525),
    "TRI": ("industry_TRI", 21024),
}

FEATURES = {
    "Major rivers": "dist_river_km",
    "Lakes": "dist_lake_km",
    "Coastline": "dist_coast_km",
    "Any water": "dist_any_km",
}

THRESHOLDS = [1, 3, 5, 10]
N_BOOT = 2000
RNG = np.random.default_rng(42)

COLORS = {
    "AI": "#1f77b4",
    "Power": "#d95f02",
    "TRI": "#1b9e77",
}


def odds_ratio(a, b, c, d):
    if min(a, b, c, d) == 0:
        a, b, c, d = [x + 0.5 for x in (a, b, c, d)]
    return (a * d) / (b * c)


def load_sector(sector, prefix, expected):
    observed = pd.read_csv(
        ROOT / f"{prefix}_sector_nearest_water_BASIN_FILTER_ORD5.csv",
        low_memory=False,
    )

    random = pd.read_csv(
        ROOT / f"{prefix}_random_nearest_water_BASIN_FILTER_ORD5.csv",
        low_memory=False,
    )

    mapping = pd.read_csv(
        OUT / f"{prefix}_basin_mapping.csv"
    )

    for name, df in [
        ("observed", observed),
        ("random", random),
        ("mapping", mapping),
    ]:
        if len(df) != expected:
            raise ValueError(
                f"{sector} {name}: expected {expected}, found {len(df)}"
            )

        if df["facility_uid"].isna().any():
            raise ValueError(f"{sector} {name}: missing IDs")

        if not df["facility_uid"].is_unique:
            raise ValueError(f"{sector} {name}: duplicate IDs")

    if not (
        set(observed.facility_uid)
        == set(random.facility_uid)
        == set(mapping.facility_uid)
    ):
        raise ValueError(f"{sector}: facility IDs do not match")

    if mapping["HYBAS_ID"].isna().any():
        raise ValueError(f"{sector}: missing watershed IDs")

    cols = [
        "dist_river_km",
        "dist_lake_km",
        "dist_coast_km",
    ]

    observed = observed[["facility_uid"] + cols].copy()
    random = random[["facility_uid"] + cols].copy()

    for df in (observed, random):
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

            if not np.isfinite(df[col]).all():
                raise ValueError(f"{sector}: invalid {col}")

            if (df[col] < 0).any():
                raise ValueError(f"{sector}: negative {col}")

        df["dist_any_km"] = df[cols].min(axis=1)

    paired = observed.merge(
        random,
        on="facility_uid",
        validate="one_to_one",
        suffixes=("_obs", "_rand"),
    ).merge(
        mapping[["facility_uid", "HYBAS_ID"]],
        on="facility_uid",
        validate="one_to_one",
    )

    assert len(paired) == expected

    print(
        f"{sector}: {len(paired):,} matched facilities | "
        f"{paired.HYBAS_ID.nunique():,} watersheds"
    )

    return paired


def bootstrap_or(df, column, threshold):
    observed = (
        df[f"{column}_obs"].to_numpy() <= threshold
    )
    random = (
        df[f"{column}_rand"].to_numpy() <= threshold
    )

    a = int(observed.sum())
    b = int((~observed).sum())
    c = int(random.sum())
    d = int((~random).sum())

    point_or = odds_ratio(a, b, c, d)

    counts = pd.DataFrame({
        "basin": df.HYBAS_ID.to_numpy(),
        "a": observed.astype(int),
        "b": (~observed).astype(int),
        "c": random.astype(int),
        "d": (~random).astype(int),
    }).groupby("basin")[["a", "b", "c", "d"]].sum()

    values = counts.to_numpy(dtype=np.int64)
    n_basins = len(values)

    boot = np.empty(N_BOOT)

    for i in range(N_BOOT):
        indices = RNG.integers(
            0, n_basins, size=n_basins
        )

        aa, bb, cc, dd = values[indices].sum(axis=0)

        boot[i] = odds_ratio(aa, bb, cc, dd)

    low, high = np.quantile(boot, [0.025, 0.975])

    return {
        "observed_within": a,
        "observed_outside": b,
        "random_within": c,
        "random_outside": d,
        "marginal_OR": point_or,
        "cluster_CI_low": low,
        "cluster_CI_high": high,
        "n_basins": n_basins,
        "n_pairs": len(df),
        "CI_excludes_1": bool(low > 1 or high < 1),
    }


rows = []

print("\nVERIFYING BASIN-MATCHED PROXIMITY DATA\n")

for sector, (prefix, expected) in SECTORS.items():
    df = load_sector(sector, prefix, expected)

    for feature, column in FEATURES.items():
        for threshold in THRESHOLDS:
            result = bootstrap_or(df, column, threshold)

            rows.append({
                "sector": sector,
                "feature": feature,
                "threshold_km": threshold,
                **result,
            })

results = pd.DataFrame(rows)

assert len(results) == 48

csv_path = OUT / "verified_cluster_bootstrap_results.csv"
results.to_csv(csv_path, index=False)

# Updated four-panel figure
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, feature in zip(axes.flat, FEATURES):
    for sector in SECTORS:
        sub = results[
            (results.sector == sector)
            & (results.feature == feature)
        ].sort_values("threshold_km")

        x = sub.threshold_km.to_numpy()
        y = sub.marginal_OR.to_numpy()
        lo = sub.cluster_CI_low.to_numpy()
        hi = sub.cluster_CI_high.to_numpy()

        # Draw confidence interval limits directly.
        # This also handles asymmetric percentile intervals.
        ax.plot(
            x, y,
            color=COLORS[sector],
            marker="o",
            linewidth=2,
            label=sector,
        )

        ax.vlines(
            x, lo, hi,
            color=COLORS[sector],
            linewidth=1.3,
            alpha=0.85,
        )

        ax.plot(
            x, lo, "_",
            color=COLORS[sector],
            markersize=8,
        )
        ax.plot(
            x, hi, "_",
            color=COLORS[sector],
            markersize=8,
        )

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(feature, fontweight="bold")
    ax.set_xlabel("Distance threshold (km)")
    ax.set_ylabel("Marginal odds ratio (95% cluster CI)")
    ax.set_xticks(THRESHOLDS)
    ax.grid(alpha=0.15)

handles, labels = axes.flat[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

png = OUT / "verified_water_threshold_figure.png"
pdf = OUT / "verified_water_threshold_figure.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("\n" + "=" * 65)
print("VALIDATION COMPLETE")
print("=" * 65)

print("Total comparisons:", len(results))
print("Bootstrap replicates:", N_BOOT)
print("Results CSV:", csv_path)
print("Figure PNG:", png)
print("Figure PDF:", pdf)

print("\nAI RESULTS")
print(
    results[results.sector == "AI"][
        [
            "feature",
            "threshold_km",
            "marginal_OR",
            "cluster_CI_low",
            "cluster_CI_high",
            "CI_excludes_1",
        ]
    ].to_string(index=False)
)

print(
    "\nNOTE: Original sampling code confirms a basin-matched "
    "generation procedure. Exact provenance of the saved "
    "random distance files is not independently established."
)
