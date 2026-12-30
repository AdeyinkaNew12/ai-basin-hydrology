# Hydrographic Characteristics of AI Data Centers Relative to Industrial Infrastructure in the Contiguous United States

## Overview

This repository contains the analytical workflows used to characterize the hydrographic, hydrologic, and water resource settings of artificial intelligence (AI) data centers relative to power plants and industrial facilities across the contiguous United States (CONUS).

The analysis integrates infrastructure locations, hydrographic datasets, retrospective streamflow simulations, anthropogenic development indicators, baseline water stress indicators, and county-level public supply water-use information.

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
| Figure 1 | Basin-matched river-distance illustration | `figure1_distance_analysis.py` |
| Figure 2 | Regional infrastructure distribution | `figure2_huc2_facility_distribution.py` |
| Figure 3 | Public supply source composition | `figure3_public_supply_source_composition.py` |
| Figure 4 | Surface water proximity | `figure4_water_distance_ecdf.py` |
| Figure 5 | Multivariable hydrographic associations | `figure5_hydrographic_associations.py` |
| Figure 6 | Hydrologic regimes | `figure6_hydrologic_regimes.py` |
| Figure 7 | Basin-scale water stress | `figure7_water_stress_analysis.py` |

## Analytical Framework

### Regional Infrastructure Distribution

Infrastructure locations are assigned to the 18 HUC2 water resource regions of CONUS to characterize regional spatial distributions across infrastructure sectors.

### Public Supply Source Composition

County-level freshwater public supply withdrawals characterize surface water-dominated and groundwater-dominated public supply settings. Facilities without sufficient information are classified as unclassified.

These classifications represent county-level public supply settings rather than confirmed facility-specific water sources.

The workflow requires a prepared county-level assignment file.

### Surface Water Proximity

Distances to major rivers, lakes and reservoirs, coastlines, and the nearest analyzed surface water feature are compared with basin-matched random reference locations.

Empirical cumulative distribution functions, statistical tests, and effect sizes characterize infrastructure proximity to surface water resources.

### Multivariable Hydrographic Modeling

Conditional logistic regression evaluates hydrographic associations while accounting for surrounding anthropogenic development.

Three model specifications are evaluated:

- M1: hydrographic predictors.
- M2: anthropogenic development predictors.
- M3: combined hydrographic and anthropogenic development predictors.

Hydrographic predictors include distances to major rivers and lakes. Development predictors include population density and developed land percentage within a 1 km buffer.

The workflow includes matched random coordinate recovery, raster extraction, analytical sample construction, conditional logistic regression, watershed-clustered inference, model comparison, and generation of Figure 4 and Table 3.

### Hydrologic Regimes

Retrospective streamflow simulations from the NOAA National Water Model Version 3.0 are used to characterize:

- Streamflow coefficient of variation (CVQ).
- Seasonal streamflow concentration.
- Richards–Baker Flashiness Index (RBI).

Infrastructure-associated watersheds are compared with their respective reference conditions.

### Basin-Scale Water Stress

Infrastructure distributions are characterized using baseline water stress classifications from WRI Aqueduct 4.0.

Statistical comparisons evaluate differences across infrastructure sectors, including watershed-clustered uncertainty estimates.

## Supporting Analyses

- HUC2 regional infrastructure comparisons.
- Historical HUC8 freshwater withdrawal composition.

## Repository Structure

    ai-basin-hydrology/
    ├── README.md
    ├── CITATION.cff
    ├── requirements.txt
    ├── data/
    │   ├── README.md
    │   ├── DC_CONUS.csv
    │   └── processed/
    ├── docs/
    │   └── run_instructions.md
    └── src/
        ├── common_paths.py
        ├── run_all.py
        └── analyses/
            ├── figure1_distance_analysis.py
            ├── figure2_huc2_facility_distribution.py
            ├── figure3_public_supply_source_composition.py
            ├── figure4_water_distance_ecdf.py
            ├── figure5_hydrographic_associations.py
            ├── hydrographic_modeling/
            ├── figure6_hydrologic_regimes.py
            ├── figure7_water_stress_analysis.py
            ├── huc2_regional_comparisons.py
            └── huc8_water_withdrawals.py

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
| USGS Watershed Boundary Dataset | HUC2 and HUC8 regions |
| NOAA National Water Model Version 3.0 | Retrospective streamflow simulations |
| WRI Aqueduct 4.0 | Baseline water stress |
| USGS 2015 Water Use Data | Public supply and freshwater withdrawals |
| U.S. Census Bureau | County and state boundaries |
| WorldPop 2020 | Population density |
| Annual NLCD 2020, Collection 1.1 | Developed land percentage |

See [data documentation](data/README.md).

## Installation

    git clone https://github.com/AdeyinkaNew12/ai-basin-hydrology.git
    cd ai-basin-hydrology
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Running the Workflows

Configure dataset and output locations for your computing environment:

    export AI_BASIN_DATA_ROOT=/path/to/datasets
    export AI_BASIN_OUTPUT_ROOT="$PWD/final_results"

List the available workflows:

    python src/run_all.py --list

Run individual analyses:

    python src/run_all.py --analysis huc2_facility_distribution
    python src/run_all.py --analysis public_supply_source_composition
    python src/run_all.py --analysis water_distance_ecdf
    python src/run_all.py --analysis hydrographic_modeling
    python src/run_all.py --analysis hydrologic_regimes
    python src/run_all.py --analysis water_stress_analysis

Run supporting analyses:

    python src/run_all.py --supporting

Request all workflows:

    python src/run_all.py --all

Some existing workflows require additional analysis-specific path configuration and prepared datasets before execution.

See [workflow execution instructions](docs/run_instructions.md).

## Reproducibility and Data Availability

This repository provides analytical workflows and selected processed datasets supporting the manuscript.

The multivariable hydrographic modeling workflow supports execution from the required hydrographic, population, and land cover datasets, or reuse of existing analytical inputs.

The public supply analysis requires prepared county-level facility assignments. The hydrologic analysis can reuse previously calculated National Water Model metrics.

Generated figures, statistical tables, intermediate results, computational caches, and large external datasets are retained locally rather than included in new source code updates.

## Scope and Limitations

The analyses characterize spatial associations between infrastructure locations and freshwater resource settings.

Geographic proximity does not establish direct water withdrawals, actual facility water sources, or causal siting relationships.

## Software Archive and Citation

Archived software releases are available through [Zenodo](https://doi.org/10.5281/zenodo.24979785).

Please refer to [CITATION.cff](CITATION.cff) for software citation metadata.

## Authors

- Adeyinka Olaseinde
- Jonathan M. Frame

Department of Geological Sciences, The University of Alabama, Tuscaloosa, Alabama, United States.
## Local workflow configuration

Copy the example configuration:

    cp config.example.json config.local.json

Edit the local configuration to specify the locations
of external datasets, output directories, optional
computational caches, and prepared analytical inputs.

Run the six primary manuscript analyses:

    python src/run_all.py

Run all primary and supporting analyses:

    python src/run_all.py --all

The machine-specific configuration is excluded from
version control. See the run instructions for details.

All six manuscript figures are generated in PNG format. Statistical tables and analytical CSV outputs are retained.


### Basin-matched river-distance illustration

Figure 1 uses the verified AI_231 matched pair from
the national surface-water proximity analysis.

The observed and matched random coordinates and their
stored river distances are provided in
`data/figure1_matched_pair.csv`.

The figure script verifies watershed membership and
reproduces the river distances using HydroBASINS Level 8
and HydroRIVERS major rivers.

Run Figure 1 independently:

```bash
python src/run_all.py --analysis distance_analysis
```

The illustration does not require refitting regression
models or repeating the buffer-sensitivity analysis.
