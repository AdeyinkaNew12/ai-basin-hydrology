# Data Documentation

This directory contains selected datasets supporting the manuscript:

*Hydrographic Characteristics of AI Data Centers Relative to Industrial Infrastructure in the Contiguous United States.*

## Infrastructure Datasets

| Infrastructure category | Number of locations |
|---|---:|
| AI data centers | 1,383 |
| Power plants | 15,525 |
| TRI facilities | 21,024 |
| Total | 37,932 |

## Repository Data

The repository includes selected infrastructure and processed datasets.

```text
data/
├── README.md
├── DC_CONUS.csv
└── processed/
    ├── water_proximity_ord5/
    └── figure6_huc8_water_withdrawals/
```

## External Data Sources

| Dataset | Application |
|---|---|
| Datacenters.com and supplementary facility sources | AI data center locations |
| EIA Form 860 | Power plant locations |
| EPA Toxics Release Inventory | Industrial facility locations |
| HydroBASINS | Watershed boundaries |
| HydroRIVERS | Major river networks |
| HydroLAKES | Lakes and reservoirs |
| Natural Earth | Coastline boundaries |
| USGS Watershed Boundary Dataset | HUC2 and HUC8 watershed boundaries |
| NOAA National Water Model Version 3.0 | Retrospective streamflow simulations |
| WRI Aqueduct 4.0 | Annual baseline water stress |
| USGS 2015 Water Use Data | Freshwater withdrawals and public supply source composition |
| U.S. Census Bureau 2019 TIGER/Line | County boundaries |

## Processed Data Requirements

### Surface Water Distance Analysis

The ECDF workflow requires processed distance datasets for observed infrastructure locations and basin-matched random locations.

These datasets contain distances to major rivers, lakes, coastlines, and the nearest analyzed surface water feature.

### Hydrologic-Regime Analysis

The hydrologic workflow requires NOAA National Water Model retrospective streamflow simulations and watershed-to-stream-reach assignments.

Hydrologic signatures are calculated for the period January 2003 through December 2020.

Cached feature-to-basin mappings and hydrologic metrics may be reused when available.

### Water Stress Analysis

The water stress workflow requires WRI Aqueduct 4.0 baseline water stress indicators and HydroBASINS Level 6 and Level 8 watershed boundaries.

### Public Supply Source Composition

The public supply workflow requires USGS 2015 county-level freshwater public supply withdrawal estimates and county boundary information.

### Historical Freshwater Withdrawals

The supporting historical withdrawal workflow requires USGS 2015 freshwater withdrawal estimates and HUC8 watershed boundaries.

## Path Configuration

External datasets should be stored in an appropriate local data directory.

Input and output paths are configured through:

```text
src/common_paths.py
```

Additional paths are specified within individual analysis scripts.

Users should update these paths to match their computing environment.

## Data Availability and Reproducibility

Large external datasets, generated results, and local computational caches are not distributed through the GitHub repository.

External datasets should be obtained from their respective providers, subject to applicable access and licensing conditions.

Complete reproduction requires the necessary external datasets, processed intermediate files, software dependencies, and appropriate path configuration.

County-level public supply information and historical freshwater withdrawal estimates provide regional water resource context rather than direct measurements of facility-specific water use.

## Multivariable Hydrographic Modeling

| Dataset | Purpose |
|---|---|
| WorldPop 2020 population-count raster | Population density within 1 km buffers |
| Annual NLCD 2020, Collection 1.1 | Developed land percentage |
| HydroBASINS Levels 6 and 8 | Conditioning strata and watershed clustering |
| Census 2024 cartographic state boundaries | CONUS boundary and location eligibility |

The workflow also uses the existing processed surface water distance datasets under `data/processed/water_proximity_ord5/`.

External raster and vector datasets should be stored outside version control.

The public supply source composition analysis requires the prepared county-level assignment file described in the workflow execution instructions.

The directory `data/processed/figure6_huc8_water_withdrawals/` retains historical supporting HUC8 withdrawal data. Its directory name reflects the earlier manuscript figure numbering.

See [workflow execution instructions](../docs/run_instructions.md).
