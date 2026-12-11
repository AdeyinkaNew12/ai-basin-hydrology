
# Run Instructions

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
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

These installation steps are required only during the initial setup or when recreating the Python environment.

## Activate an Existing Environment

For subsequent sessions, navigate to the directory containing the cloned repository and activate the existing Python virtual environment.

```bash
cd ai-basin-hydrology
source venv/bin/activate
```

The repository path should be adjusted according to its location on the user's computing system.

Verify that the correct Python environment is active:

```bash
which python
```

The returned path should point to the Python executable within the repository's `venv/bin/` directory.

There is no need to clone the repository, recreate the virtual environment, or reinstall dependencies for each session unless the environment or software requirements have changed.

All subsequent commands should be executed from the repository root with the virtual environment activated.

## Path Configuration

Input and output paths are configured in:

```text
src/common_paths.py
```

Additional dataset paths are specified within individual analysis scripts.

Users must configure these paths according to their computing environment before executing the workflows.

See [Data Documentation](../data/README.md) for information about required datasets.

## Run Primary Manuscript Workflows

From the repository root:

```bash
python src/run_all.py
```

This command executes the five primary manuscript workflows in sequence:

| Figure | Analysis |
|---|---|
| Figure 1 | HUC2 regional infrastructure distribution |
| Figure 2 | Surface water distance ECDFs |
| Figure 3 | Hydrologic-regime effect sizes |
| Figure 4 | Basin-scale water stress |
| Figure 5 | County public supply source composition |

## Run Individual Analyses

Figure 1:

```bash
python src/run_all.py --analysis huc2_facility_distribution
```

Figure 2:

```bash
python src/run_all.py --analysis water_distance_ecdf
```

Figure 3:

```bash
python src/run_all.py --analysis hydrologic_regimes
```

Figure 4:

```bash
python src/run_all.py --analysis water_stress_analysis
```

Figure 5:

```bash
python src/run_all.py --analysis public_supply_source_composition
```

## Run Supporting Analyses

```bash
python src/run_all.py --supporting
```

Supporting analyses include:

- HUC2 regional infrastructure comparisons.
- Historical HUC8 freshwater withdrawal composition.

## Run All Analyses

To execute both primary and supporting workflows:

```bash
python src/run_all.py --all
```

## Available Workflow Options

```bash
python src/run_all.py --help
```

## Output Structure

The workflows generate publication figures, statistical tables, and processed datasets within analysis-specific output directories.

The default production output structure includes:

```text
final_results/
├── huc2_facility_distribution/
├── water_distance_ecdf/
├── hydrologic_regimes/
├── water_stress_analysis/
├── public_supply_source_composition/
├── figure6_huc8_water_withdrawals/
└── huc2_reviewer_final/
```

Existing supporting-analysis output directory names are retained for compatibility.

## Reproducibility

The repository provides Python workflows and selected processed datasets supporting the manuscript.

Complete workflow execution requires the corresponding external datasets, intermediate files, software dependencies, and appropriate path configuration.

The hydrologic-regime workflow can reuse cached feature-to-basin mappings and hydrologic metrics when available.

Generated outputs and local cache files are not included in the software repository.
