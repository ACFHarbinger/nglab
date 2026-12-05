"""Tests for the production image command layout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_deploy_cmd as cmd


def test_dockerfile_maps_cmd_onto_copied_server() -> None:
    layout = cmd.layout_from_dockerfile(cmd.DOCKERFILE.read_text(encoding="utf-8"))

    assert layout.module == "src.api.server"
    assert layout.workdir == "/app"
    assert layout.pythonpath.split(":")[0] == "/app"
    assert layout.image_path == "/app/src/api/server.py"
    assert layout.context_path == "python/src/api/server.py"
    assert "fastapi" in layout.installer
    assert "uvicorn" in layout.installer


def test_old_api_main_command_is_rejected() -> None:
    text = cmd.DOCKERFILE.read_text(encoding="utf-8").replace(
        'CMD ["python", "-m", "src.api.server"]',
        'CMD ["python", "-m", "api.main"]',
    )

    with pytest.raises(cmd.CheckError, match=r"src\.api\.server"):
        cmd.layout_from_dockerfile(text)


def test_pythonpath_on_src_does_not_locate_the_package() -> None:
    text = cmd.DOCKERFILE.read_text(encoding="utf-8").replace(
        "PYTHONPATH=/app",
        "PYTHONPATH=/app/src",
    )

    with pytest.raises(cmd.CheckError, match="PYTHONPATH"):
        cmd.layout_from_dockerfile(text)


def test_server_relative_imports_need_src_package(tmp_path: Path) -> None:
    """``from ..models`` works for ``src.api.server`` and fails for ``api.server``."""
    app_root = tmp_path / "app"
    api = app_root / "src" / "api"
    models = app_root / "src" / "models"
    api.mkdir(parents=True)
    models.mkdir()
    (app_root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (api / "__init__.py").write_text("", encoding="utf-8")
    (models / "__init__.py").write_text("", encoding="utf-8")
    (models / "time_series.py").write_text("MARKER = 1\n", encoding="utf-8")
    (api / "ab_testing.py").write_text("MARKER = 2\n", encoding="utf-8")
    (api / "server.py").write_text(
        "from ..models.time_series import MARKER as MODEL\n"
        "from .ab_testing import MARKER as AB\n"
        "def ready() -> tuple[int, int]:\n"
        "    return (MODEL, AB)\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(app_root)
    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.api.server as server; assert server.ready() == (1, 2)",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert ran.returncode == 0, ran.stderr

    env["PYTHONPATH"] = str(app_root / "src")
    ran = subprocess.run(
        [sys.executable, "-c", "import api.server"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert ran.returncode != 0
    assert "beyond top-level package" in ran.stderr


def test_missing_fastapi_is_reported() -> None:
    missing = cmd.missing_server_dependencies(
        "import uvicorn\nfrom fastapi import FastAPI\nimport torch\n",
        {"torch"},
        "uv pip install uvicorn",
    )

    assert missing == ["fastapi"]
