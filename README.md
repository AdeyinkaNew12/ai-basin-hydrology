# Hydrographic Characteristics of AI Data Centers Relative to Industrial Infrastructure in the Contiguous United States

This repository contains the Python workflows supporting the manuscript *Hydrographic Characteristics of AI Data Centers Relative to Industrial Infrastructure in the Contiguous United States*.

Archived software releases are available through Zenodo. The DOI for this revised release will be added upon publication.

The study evaluates the hydrographic and hydrologic characteristics of artificial intelligence (AI) data centers relative to power plants and Toxics Release Inventory (TRI) facilities across the contiguous United States (CONUS).

The workflows integrate infrastructure locations, hydrographic datasets, hydrologic simulations, water stress indicators, public supply source information, and historical freshwater withdrawal estimates to characterize relationships between infrastructure development and water resources.

The primary analyses include:

- Regional distribution of infrastructure across HUC2 hydrologic regions.
- Surface water proximity analysis using HUC8 basin-matched random controls.
- Watershed hydrologic characterization using NOAA National Water Model simulations.
- Basin-scale water stress analysis.
- County public supply source composition.

Supporting analyses include:

- Regional comparisons of infrastructure water resource characteristics.
- Historical freshwater withdrawal composition in watersheds containing high concentrations of AI data centers.

---

## Infrastructure Datasets

| Infrastructure category | Number of locations |
|---|---:|
| AI data centers | 1,383 |
| Power plants | 15,525 |
| TRI facilities | 21,024 |
| Total | 37,932 |

The AI data center inventory includes facilities identified as operational, expanding, planned, or under construction.

---

## Repository Structure

```text
ai-basin-hydrology/
├── README.md
├── CITATION.cff
├── requirements.txt
├── data/
│   ├── README.md
│   ├── DC_CONUS.csv
│   └── processed/
│       ├── water_proximity_ord5/
│       └── figure6_huc8_water_withdrawals/
├── docs/
│   └── run_instructions.md
└── src/
    ├── common_paths.py
    ├── run_all.py
    └── analyses/
        ├── figure1_huc2_facility_distribution.py
        ├── figure2_water_distance_ecdf.py
        ├── figure3_water_proximity_analysis.py
        ├── figure3_water_proximity_plot.py
        ├── figure4_hydrologic_regimes.py
        ├── figure5_water_stress_analysis.py
        ├── figure6_public_supply_source_composition.py
        ├── figure7_huc8_water_withdrawals.py
        └── huc2_regional_comparisons.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AdeyinkaNew12/ai-basin-hydrology.git
cd ai-basin-hydrology
```

Create an environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Data Configuration

Input and output paths are configured in:

```text
src/common_paths.py
```

Additional path settings are contained within individual analysis scripts and must be configured for the user's computing environment.

The repository includes selected infrastructure and processed datasets supporting the analyses.

Additional external datasets and intermediate files are required for complete workflow execution.

The principal data sources include:

- AI data center location inventories from Datacenters.com and supplementary facility-level sources.
- U.S. Energy Information Administration (EIA) Form EIA-860 power plant inventories.
- U.S. Environmental Protection Agency (EPA) Toxics Release Inventory (TRI).
- HydroBASINS watershed boundaries.
- HydroRIVERS river networks.
- HydroLAKES lake and reservoir boundaries.
- Natural Earth coastline data.
- World Resources Institute (WRI) Aqueduct 4.0 annual baseline water stress indicators.
- NOAA National Water Model Version 3.0 retrospective streamflow simulations.
- USGS Watershed Boundary Dataset.
- USGS 2015 county-level freshwater withdrawal and public supply source estimates.
- U.S. Census Bureau 2019 TIGER/Line county boundaries.

Additional processed public supply source assignments, watershed mapping files, and intermediate hydrologic datasets are required by specific workflows.

See [Data Documentation](data/README.md) for additional information.

---

## Running the Workflow

After configuring the required datasets and file paths, execute the workflow runner from the repository root:

```bash
python src/run_all.py
```

Individual analyses can also be executed using the corresponding scripts in the `src/analyses/` directory.

For available workflow options:

```bash
python src/run_all.py --help
```

See [Run Instructions](docs/run_instructions.md) for additional information.

---

## Analysis Workflows

### Regional Infrastructure Distribution

Script:

```text
figure1_huc2_facility_distribution.py
```

Characterizes the spatial distribution of AI data centers, power plants, and TRI facilities across the 18 HUC2 water resource regions in CONUS.

Facilities are spatially assigned to HUC2 regions, and sector-specific regional shares are calculated and visualized using choropleth maps.

### Surface Water Distance Analysis

Script:

```text
figure2_water_distance_ecdf.py
```

Evaluates infrastructure proximity to major rivers, lakes, coastlines, and the nearest mapped surface water feature.

Major rivers are identified from HydroRIVERS using a Strahler stream order greater than or equal to five (`ORD_STRA >= 5`).

Infrastructure locations are projected to the USA Contiguous Albers Equal Area coordinate system (EPSG:5070).

For each infrastructure sector, an equal number of basin-matched random locations is generated by uniformly sampling within the same occupied HUC8 watersheds, preserving the observed watershed distribution of each sector.

Euclidean distances are calculated for observed facilities and basin-matched random locations.

Statistical analyses include:

- Empirical cumulative distribution functions (ECDFs).
- Observed and basin-matched random median distances.
- Two-sample Kolmogorov–Smirnov (KS) tests.
- Benjamini–Hochberg false discovery rate (FDR) correction.
- Cliff's delta effect sizes.

The basin-matched reference provides a spatial null model for evaluating infrastructure proximity to surface water resources.

Geographic proximity does not establish direct water sourcing or identify the factors responsible for infrastructure siting.

### Hydrologic-Regime Signature Analysis

Script:

```text
figure4_hydrologic_regimes.py
```

Characterizes watershed-scale streamflow behavior using NOAA National Water Model Version 3.0 retrospective simulations for the period January 2003 through December 2020.

The analysis includes 11,022 HydroBASINS Level 8 watershed units with valid hydrologic signatures.

The highest-order stream reach within each watershed is retained to represent basin-scale streamflow conditions. Streamflow time series are resampled to daily mean discharge before hydrologic signature calculation.

Hydrologic signatures include:

- Coefficient of variation of daily discharge (CVQ).
- Seasonal concentration of streamflow.
- Richards–Baker Flashiness Index (RBI).

Basins containing none of the three infrastructure types are used as the no-infrastructure reference group.

For each infrastructure sector, 500 bootstrap samples are drawn with replacement from the reference group, matching the number of infrastructure-associated basins.

Effect sizes are calculated as differences between observed sector medians and bootstrap-derived reference medians.

The 2.5th and 97.5th percentiles of the bootstrap-derived differences define the 95% confidence intervals.

| Infrastructure sector | Associated basins |
|---|---:|
| AI data centers | 369 |
| Power plants | 3,546 |
| TRI facilities | 3,278 |

Infrastructure-associated basin groups are not necessarily mutually exclusive.

### Basin-Scale Water Stress Analysis

Script:

```text
figure5_water_stress_analysis.py
```

Evaluates infrastructure distributions across basin-scale water stress categories derived from WRI Aqueduct 4.0 annual baseline water stress (`bws_raw`), representing conditions from 1979 to 2019.

HydroBASINS Level 8 watersheds are linked to their corresponding Level 6 parent basins using hierarchical Pfafstetter identifiers.

Water stress categories are defined using tertile thresholds calculated across the Level 8 watershed network in CONUS:

- Low water stress.
- Medium water stress.
- High water stress.

A common CONUS reference distribution is generated using 300,000 randomly sampled locations across the Level 8 watershed network.

Statistical analyses include:

- Chi-square contingency tests.
- High-versus-not-high water stress comparisons.
- Cramér's V effect sizes.
- Odds ratios with 95% confidence intervals.
- One-observation-per-sector–HUC8 robustness assessment.

The water stress categories represent CONUS-wide watershed tertiles rather than the original Aqueduct categorical thresholds.

### Public Supply Source Composition

Script:

```text
figure6_public_supply_source_composition.py
```

Evaluates county-level public supply source composition associated with infrastructure locations using USGS 2015 water use estimates.

Infrastructure locations are assigned to county polygons using point-in-polygon analysis. County water use attributes are linked to facilities using Federal Information Processing Standards (FIPS) codes.

Surface water and groundwater fractions are calculated from the corresponding freshwater public supply withdrawal estimates.

Infrastructure locations are classified as:

- Surface water dominated: surface water accounts for at least 50% of county public supply.
- Groundwater dominated: groundwater accounts for more than 50% of county public supply.
- Unclassified: public supply source fractions are unavailable.

Sector differences are evaluated using chi-square contingency tests and Cramér's V effect sizes.

County public supply source composition provides regional water supply context rather than direct evidence of facility-specific water sourcing.

---

## Supporting Analysis Workflows

### Historical Freshwater Withdrawal Composition

Script:

```text
figure7_huc8_water_withdrawals.py
```

Characterizes historical freshwater withdrawal composition in HUC8 watersheds containing high concentrations of AI data centers.

The analysis integrates USGS 2015 county-level freshwater withdrawal estimates with watershed boundaries using spatial area weighting.

The four selected water use sectors are:

- Public supply.
- Domestic self-supply.
- Industrial self-supply.
- Irrigation.

Historical withdrawal estimates provide context for existing water use patterns and potential competition among water-dependent sectors.

These estimates do not represent water withdrawals attributable to AI data centers.

### Regional Infrastructure Comparisons

Script:

```text
huc2_regional_comparisons.py
```

Evaluates regional differences among AI data centers, power plants, and TRI facilities across HUC2 hydrologic regions.

Regional comparisons include:

- Major river proximity.
- Hydrologic-regime signatures.
- Basin-scale water stress.
- County public supply source composition.

Continuous variables are evaluated using Mann–Whitney U tests, with Benjamini–Hochberg false discovery rate correction applied to regional comparisons.

The analysis evaluates the regional consistency of national-scale infrastructure associations with water resources.

### Additional Water Proximity Analysis

Scripts:

```text
figure3_water_proximity_analysis.py
figure3_water_proximity_plot.py
```

These scripts provide additional water proximity threshold analyses, including marginal odds ratios and watershed cluster bootstrap confidence intervals.

They are retained from earlier analytical workflows and do not correspond to a main figure in the revised manuscript.

---

## Production Figures

| Manuscript figure | Description | Script |
|---|---|---|
| Figure 1 | Regional infrastructure distribution across HUC2 hydrologic regions | `figure1_huc2_facility_distribution.py` |
| Figure 2 | ECDF comparisons of surface water feature distances | `figure2_water_distance_ecdf.py` |
| Figure 3 | Hydrologic signature effect sizes and 95% confidence intervals | `figure4_hydrologic_regimes.py` |
| Figure 4 | Basin-scale water stress distributions | `figure5_water_stress_analysis.py` |
| Figure 5 | County public supply source composition | `figure6_public_supply_source_composition.py` |

All production scripts are located in `src/analyses/`.

Existing script filenames are retained for compatibility with previously developed workflows. Script numbering may differ from figure numbering in the revised manuscript.

---

## Output Structure

The production workflows generate statistical tables, processed datasets, and publication figures in analysis-specific output directories.

```text
final_results/
├── huc2_facility_distribution/
├── water_distance_ecdf/
├── infrastructure_water_threshold_analysis/
│   └── cluster_bootstrap/
├── hydrologic_regimes/
├── water_stress_analysis/
├── public_supply_source_composition/
├── figure6_huc8_water_withdrawals/
└── huc2_reviewer_final/
```

The original output directory names are retained for compatibility with existing workflows.

Generated figures, local computational results, and cached files are not intended for distribution through the GitHub repository.

---

## Reproducibility

All production analyses are implemented as Python scripts in the `src/analyses/` directory.

The repository provides computational workflows and selected datasets supporting the comparative assessment of hydrographic and hydrologic characteristics associated with AI data centers and established industrial infrastructure across CONUS.

Reproducing the complete analyses requires the corresponding external datasets, intermediate files, software dependencies, and appropriate path configuration.

Archived software releases are available through Zenodo.

---

## Scope and Limitations

The analytical framework characterizes spatial associations between infrastructure locations and water resource settings.

The analyses do not directly quantify facility-specific water withdrawals, water consumption, cooling-water requirements, or confirmed water sources.

Historical hydrologic simulations and water use estimates characterize historical conditions and do not capture potential future changes in water availability.

The framework provides a national-scale comparative assessment of AI data centers and established industrial infrastructure, with implications for sustainable water resource management and future infrastructure planning.

---

## Keywords

Data centers, Hydrography, Hydrologic regime, Watersheds, Water stress, Infrastructure siting.

---

## Citation

Please refer to [CITATION.cff](CITATION.cff) for the software citation metadata.

---

## Authors

- Adeyinka Olaseinde
- Jonathan M. Frame

Department of Geological Sciences  
The University of Alabama
