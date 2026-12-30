"""Reproduce Figure 5: multivariable hydrographic associations."""

import subprocess
import sys
from pathlib import Path


def main():

    workflow = (
        Path(__file__).resolve().parent
        / "hydrographic_modeling"
        / "run_hydrographic_workflow.py"
    )

    subprocess.run(
        [sys.executable, str(workflow), *sys.argv[1:]],
        check=True
    )


if __name__ == "__main__":
    main()
