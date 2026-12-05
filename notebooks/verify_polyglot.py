"""Scan notebooks for cells whose metadata language is not Python."""

from __future__ import annotations

import glob
from pathlib import Path

import nbformat


def default_notebook_pattern() -> str:
    """Return a glob for the ``*.ipynb`` files next to this script.

    The notebooks in this repository live in ``notebooks/``. Resolving the
    pattern from ``__file__`` keeps the script working outside a fixed
    checkout path.
    """
    return str(Path(__file__).resolve().parent / "*.ipynb")


def verify_notebooks(pattern: str) -> int:
    """Print how many non-Python code cells match ``pattern``.

    Args:
        pattern: Glob passed to :func:`glob.glob`.

    Returns:
        The number of code cells whose ``metadata.language`` is set and is
        not Python.
    """
    files = glob.glob(pattern)
    print(f"Verifying {len(files)} notebooks...")

    total_polyglot_cells = 0

    for filepath in files:
        if "convert_polyglot" in filepath or "verify_polyglot" in filepath:
            continue

        with open(filepath, encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)

        polyglot_cells = 0
        details = []
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                lang = cell.metadata.get("language")
                if lang and lang.lower() not in ["python", "py"]:
                    polyglot_cells += 1
                    details.append(f"Cell {i}: {lang}")

        if polyglot_cells > 0:
            print(f"{filepath}: {polyglot_cells} polyglot cells found.")
            # print(f"  Details: {', '.join(details)}")
            total_polyglot_cells += polyglot_cells
        else:
            print(f"{filepath}: No polyglot cells found (pure Python or no metadata).")

    print(f"\nTotal polyglot cells across all notebooks: {total_polyglot_cells}")
    return total_polyglot_cells


if __name__ == "__main__":
    verify_notebooks(default_notebook_pattern())
