"""Tests for the notebook polyglot scan."""

from __future__ import annotations

from pathlib import Path

import nbformat
from notebooks.verify_polyglot import default_notebook_pattern, verify_notebooks


def test_default_pattern_scans_this_directory() -> None:
    pattern = Path(default_notebook_pattern())
    assert pattern.name == "*.ipynb"
    assert pattern.parent == Path(__file__).resolve().parent


def _write_notebook(directory: Path, name: str, language: str | None) -> None:
    cell = nbformat.v4.new_code_cell(source="print(1)")
    if language is not None:
        cell.metadata["language"] = language
    notebook = nbformat.v4.new_notebook(cells=[cell])
    nbformat.write(notebook, directory / name)


def test_counts_non_python_cells(tmp_path: Path) -> None:
    _write_notebook(tmp_path, "rust_cell.ipynb", "rust")
    _write_notebook(tmp_path, "python_cell.ipynb", "python")
    _write_notebook(tmp_path, "unlabelled.ipynb", None)

    assert verify_notebooks(str(tmp_path / "*.ipynb")) == 1
