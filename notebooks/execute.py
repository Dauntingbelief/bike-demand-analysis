"""Run the notebook from top to bottom and save it with its outputs."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

PATH = Path(__file__).with_name("bike_demand_analysis.ipynb")

if __name__ == "__main__":
    notebook = nbformat.read(PATH, as_version=4)
    client = NotebookClient(
        notebook, timeout=600, kernel_name="python3", record_timing=False,
        resources={"metadata": {"path": str(PATH.parent)}},
    )
    client.execute()  # raises an error if any cell fails
    nbformat.write(notebook, PATH)
    print(f"Executed {PATH.name}")
