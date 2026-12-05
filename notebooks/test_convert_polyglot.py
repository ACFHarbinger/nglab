"""Tests for splitting fenced notebook cells."""

from __future__ import annotations

from pathlib import Path

import nbformat
from notebooks.convert_polyglot import convert_notebook


def test_splits_fenced_block_into_a_code_cell(tmp_path: Path) -> None:
    path = tmp_path / "demo.ipynb"
    markdown = "Intro\n\n```ts\nconst n = 1;\n```\n\nAfter"
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(markdown)])
    nbformat.write(notebook, path)

    convert_notebook(str(path))

    converted = nbformat.read(path, as_version=4)
    assert [cell.cell_type for cell in converted.cells] == [
        "markdown",
        "code",
        "markdown",
    ]
    code_cell = converted.cells[1]
    assert code_cell.metadata["language"] == "typescript"
    assert "const n = 1;" in code_cell.source
    assert converted.cells[0].source == "Intro"
    assert converted.cells[2].source == "After"
