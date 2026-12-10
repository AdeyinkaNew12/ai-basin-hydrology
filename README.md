# Hydrographic Characteristics of AI Data Centers Relative to Industrial Infrastructure in the Contiguous United States

## Overview

The archived software and supporting datasets are available on Zenodo:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21780447.svg)](https://doi.org/10.5281/zenodo.21780447)

The study examines the hydrographic, hydrologic, and water resource characteristics associated with artificial intelligence (AI) data centers relative to power plants and industrial facilities across the contiguous United States (CONUS).

The analysis integrates infrastructure locations, hydrographic datasets, retrospective streamflow simulations, baseline water stress indicators, and county-level public supply water-use information.

## Infrastructure Inventory

| Infrastructure category | Number of facilities |
|---|---:|
| AI data centers | 1,383 |
| Power plants | 15,525 |
| EPA Toxics Release Inventory (TRI) facilities | 21,024 |
| Total | 37,932 |

## Primary Manuscript Analyses

| Figure | Analysis | Production script |
|---|---|---|
| Figure 1 | Regional infrastructure distribution across HUC2 watersheds | `figure1_huc2_facility_distribution.py` |
| Figure 2 | Surface water proximity and empirical cumulative distribution functions | `figure2_water_distance_ecdf.py` |
| Figure 3 | Matched-baseline hydrologic-regime effect sizes | `figure3_hydrologic_regimes.py` |
| Figure 4 | Baseline water stress across infrastructure sectors | `figure4_water_stress_analysis.py` |
| Figure 5 | County-level public supply source composition | `figure5_public_supply_source_composition.py` |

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
        ├── figure3_hydrologic_regimes.py
        ├── figure4_water_stress_analysis.py
        ├── figure5_public_supply_source_composition.py
        ├── huc2_regional_comparisons.py
        └── huc8_water_withdrawals.py
```

## Analytical Framework

### Figure 1: Regional Infrastructure Distribution

Evaluates the geographic distribution of AI data centers, power plants, and TRI facilities across HUC2 hydrologic regions in the contiguous United States.

### Figure 2: Surface Water Proximity

Quantifies distances from infrastructure locations to major rivers, lakes and reservoirs, coastlines, and the nearest analyzed surface water feature.

Observed infrastructure distributions are compared with basin-matched random reference locations using empirical cumulative distribution functions (ECDFs).

Statistical comparisons include:

- Kolmogorov-Smirnov tests.
- Benjamini-Hochberg false discovery rate correction.
- Cliff's delta effect sizes.

The processed distance datasets required for this analysis are included in the repository under:

```text
data/processed/water_proximity_ord5/
```

### Figure 3: Hydrologic Regimes

Characterizes watershed hydrologic conditions using retrospective streamflow simulations from the NOAA National Water Model.

Hydrologic signatures include:

- Streamflow coefficient of variation (CVQ).
- Seasonal streamflow concentration.
- Richards-Baker Flashiness Index (RBI).

Infrastructure-associated watersheds are evaluated relative to matched reference watersheds.

### Figure 4: Baseline Water Stress

Evaluates infrastructure distributions across four baseline water stress categories derived from WRI Aqueduct 4.0.

The analysis uses a common CONUS reference distribution generated from 300,000 uniformly sampled locations within watersheds with valid water stress data.

Statistical comparisons include chi-square tests, Cramer's V, high-water-stress odds ratios, watershed-clustered bootstrap confidence intervals, and watershed-scale sensitivity analyses.

### Figure 5: Public Supply Source Composition

Characterizes county-level freshwater public supply settings using USGS water-use estimates.

Counties are classified according to the relative contributions of surface water and groundwater to freshwater public supply withdrawals.

Infrastructure locations are grouped into:

- Surface water dominated.
- Groundwater dominated.
- Unclassified.

These classifications describe county-level public supply settings rather than directly observed facility-specific water sources.

## Supporting Analyses

Additional workflows provide regional infrastructure comparisons and historical freshwater withdrawal context.

- HUC2 regional infrastructure comparisons.
- Historical HUC8 freshwater withdrawal composition.

These analyses are retained separately from the five primary manuscript figures.

## Data Sources

| Dataset | Application |
|---|---|
| Datacenters.com and supplementary facility sources | AI data center locations |
| EIA Form 860 | Power plant locations |
| EPA Toxics Release Inventory | Industrial facility locations |
| HydroBASINS | Watershed boundaries |
| HydroRIVERS | River networks |
| HydroLAKES | Lakes and reservoirs |
| Natural Earth | Coastline boundaries |
| USGS Watershed Boundary Dataset | HUC2 and HUC8 hydrologic regions |
| NOAA National Water Model Version 3.0 | Retrospective streamflow simulations |
| WRI Aqueduct 4.0 | Baseline water stress |
| USGS 2015 Water Use Data | Freshwater withdrawals and public supply composition |
| U.S. Census Bureau TIGER/Line | County boundaries |

Additional information is provided in [Data Documentation](data/README.md).

## Installation

Clone the repository:

```bash
git clone https://github.com/AdeyinkaNew12/ai-basin-hydrology.git
cd ai-basin-hydrology
```

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Path Configuration

Input and output locations are configured through:

```text
src/common_paths.py
```

Additional dataset paths are specified within individual analysis scripts.

Users should configure these paths according to their computing environment.

## Running the Workflows

### Run the Five Primary Manuscript Analyses

```bash
python src/run_all.py
```

### Run Individual Analyses

```bash
python src/run_all.py --analysis huc2_facility_distribution
python src/run_all.py --analysis water_distance_ecdf
python src/run_all.py --analysis hydrologic_regimes
python src/run_all.py --analysis water_stress_analysis
python src/run_all.py --analysis public_supply_source_composition
```

### Run Supporting Analyses

```bash
python src/run_all.py --supporting
```

### Run All Analyses

```bash
python src/run_all.py --all
```

For additional instructions, see [Run Instructions](docs/run_instructions.md).

## Generated Outputs

The five primary workflows generate the following publication figures:

```text
Figure_1_HUC2_Facility_Distribution.png
Figure_2_Water_Feature_Distances.png
Figure_2_Water_Feature_Distances.pdf
Figure_3_Hydrologic_Regimes.png
Figure_4_Water_Stress.png
Figure_5_Public_Supply_Source_Composition.png
Figure_5_Public_Supply_Source_Composition.pdf
```

Statistical tables and additional processed outputs are generated within analysis-specific directories under the configured output location.

## Reproducibility and Data Availability

This repository provides analytical workflows and selected processed datasets supporting the manuscript.

The surface water distance analysis uses processed datasets distributed directly within the repository.

Other workflows require external datasets, appropriate path configuration, and computational resources.

The hydrologic-regime analysis can reuse cached watershed-to-reach mappings and hydrologic metrics when available.

Large external datasets and local computational caches are not distributed through this repository.

## Scope and Limitations

The analyses characterize spatial associations between infrastructure locations and freshwater resource settings.

Geographic proximity to water features does not establish direct water withdrawals, facility-specific water sources, or causal relationships.

County-level public supply composition and watershed-level water stress provide regional water resource context rather than direct measurements of individual facility water consumption.

## Software Release

Version: **v1.4.0**

Archived software releases are available through Zenodo.

## Citation

Please refer to [CITATION.cff](CITATION.cff) for software citation metadata.

## Authors

- Adeyinka Olaseinde
- Jonathan M. Frame

Department of Geological Sciences
The University of Alabama
Tuscaloosa, Alabama, United States
