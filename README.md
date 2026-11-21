
# Water Resource Settings of AI Data Centers and Implications for Sustainable Water Management

This repository contains the Python workflows supporting the manuscript *Water Resource Settings of AI Data Centers and Implications for Sustainable Water Management*.

The archived software releases are available through Zenodo:


[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24413874.svg)](https://doi.org/10.5281/zenodo.24413874)

The study evaluates the water resource settings of artificial intelligence (AI) data centers relative to power plants and Toxics Release Inventory (TRI) facilities across the contiguous United States (CONUS).

The workflows integrate infrastructure locations, hydrographic datasets, hydrologic simulations, water stress indicators, public supply source information, and historical freshwater withdrawal estimates to characterize relationships between infrastructure development and water resources.

The analyses include:

- Regional distribution of infrastructure across HUC2 hydrologic regions.
- Water feature proximity analysis using basin-matched random controls.
- Water proximity odds ratios and watershed cluster bootstrap confidence intervals.
- Watershed hydrologic characterization using NOAA National Water Model simulations.
- Basin-level water stress analysis.
- County public supply source composition.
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

Additional path settings are contained within the individual analysis scripts and must be configured for the user's computing environment.

The repository includes selected processed datasets supporting the water proximity and freshwater withdrawal analyses.

Additional external datasets and intermediate files are required for complete workflow execution.

The principal data sources include:

- AI data center location inventories.
- U.S. Energy Information Administration (EIA) power plant inventories.
- U.S. Environmental Protection Agency (EPA) Toxics Release Inventory (TRI).
- HydroBASINS watershed boundaries.
- HydroRIVERS river networks.
- HydroLAKES lake and reservoir boundaries.
- Natural Earth coastline data.
- World Resources Institute (WRI) Aqueduct 4.0 annual baseline water stress indicators.
- NOAA National Water Model Version 3.0 retrospective streamflow simulations.
- USGS Watershed Boundary Dataset.
- USGS 2015 county-level freshwater withdrawal estimates.
- U.S. Census Bureau 2019 TIGER/Line county boundaries.

Additional processed public supply source assignments, watershed mapping files, and intermediate hydrologic datasets are required by specific workflows.

See [Data Documentation](data/README.md) for additional information.

---

## Running the Workflow

After configuring the required datasets and file paths, run all production analyses from the repository root:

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

 characterizes the spatial distribution of AI data centers, power plants, and TRI facilities across HUC2 hydrologic regions.

### Water Feature Proximity Analysis

Script:

```text
figure2_water_distance_ecdf.py
```

Generates empirical cumulative distribution function (ECDF) comparisons of infrastructure distances to major rivers, lakes, coastlines, and the nearest analyzed water features relative to basin-matched random controls.

### Water Proximity Odds Ratio Analysis

Scripts:

```text
figure3_water_proximity_analysis.py
figure3_water_proximity_plot.py
```

Calculates marginal odds ratios for infrastructure proximity to water features at distance thresholds of 1, 3, 5, and 10 km.

Estimates 95% confidence intervals using 2,000 HydroBASINS Level 8 watershed cluster bootstrap replicates and generates the corresponding publication figure.

### Hydrologic Regime Analysis

Script:

```text
figure4_hydrologic_regimes.py
```

Characterizes watershed-scale streamflow behavior using NOAA National Water Model Version 3.0 retrospective simulations for the period 2003–2020.

Hydrologic signatures include:

- Coefficient of variation of daily discharge (CVQ).
- Seasonal concentration of streamflow.
- Richards–Baker Flashiness Index (RBI).

The analysis compares hydrologic characteristics of watersheds associated with infrastructure facilities against reference conditions.

### Water Stress Analysis

Script:

```text
figure5_water_stress_analysis.py
```

Evaluates infrastructure distributions across basin-level water stress categories derived from WRI Aqueduct 4.0 annual baseline water stress indicators.

### Public Supply Source Composition

Script:

```text
figure6_public_supply_source_composition.py
```

Classifies infrastructure locations according to county-level public supply source composition:

- Surface water dominated.
- Groundwater dominated.
- Unclassified.

The analysis compares the distribution of these categories among AI data centers, power plants, and TRI facilities.

County public supply source composition provides regional water supply context rather than direct evidence of facility-specific water sourcing.

### Historical Freshwater Withdrawal Composition

Script:

```text
figure7_huc8_water_withdrawals.py
```

Characterizes historical freshwater withdrawal composition in the 15 HUC8 watersheds containing the highest concentrations of AI data centers.

The analysis integrates USGS 2015 county-level freshwater withdrawal estimates with watershed boundaries using spatial area weighting.

The four selected water use sectors are:

- Public supply.
- Domestic self-supply.
- Industrial self-supply.
- Irrigation.

Historical withdrawal estimates provide context for existing water use and do not represent water withdrawals attributable to AI data centers.

### Regional Infrastructure Comparisons

Script:

```text
huc2_regional_comparisons.py
```

Evaluates regional differences among AI data centers, power plants, and TRI facilities across HUC2 hydrologic regions using river proximity, hydrologic signatures, water stress, and public supply source composition.

---

## Production Figures

| Figure | Description | Script |
|---|---|---|
| Figure 1 | Regional infrastructure distribution across HUC2 hydrologic regions | `figure1_huc2_facility_distribution.py` |
| Figure 2 | ECDF comparisons of water feature distances | `figure2_water_distance_ecdf.py` |
| Figure 3 | Water proximity odds ratios and watershed cluster bootstrap confidence intervals | `figure3_water_proximity_analysis.py`, `figure3_water_proximity_plot.py` |
| Figure 4 | Watershed hydrologic regime comparisons | `figure4_hydrologic_regimes.py` |
| Figure 5 | Basin-level water stress distributions | `figure5_water_stress_analysis.py` |
| Figure 6 | County public supply source composition | `figure6_public_supply_source_composition.py` |
| Figure 7 | Historical freshwater withdrawal composition in HUC8 watersheds | `figure7_huc8_water_withdrawals.py` |

All production scripts are located in `src/analyses/`.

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

The repository provides the computational workflows and selected processed datasets supporting the assessment of water resource settings associated with AI data centers and established industrial infrastructure across CONUS.

Reproducing the complete analyses requires the corresponding external datasets, intermediate files, software dependencies, and appropriate path configuration.

Archived software releases are available through Zenodo.

---

## Citation

Please refer to [CITATION.cff](CITATION.cff) for the software citation metadata.

---

## Authors

- Adeyinka Olaseinde
- Jonathan M. Frame

Department of Geological Sciences  
The University of Alabama


