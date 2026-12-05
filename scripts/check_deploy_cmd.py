"""Check that Dockerfile.prod starts the pinned API server.

The production image copies ``python/src`` to ``/app/src``. The pinned
submodule's ``src/api/server.py`` builds a FastAPI ``app`` and, under
``__main__``, calls ``uvicorn.run(app, host="0.0.0.0", port=8000)``.
Its imports are package-relative (``from ..models``, ``from .ab_testing``),
so the process has to be ``python -m src.api.server`` with ``/app`` on
``PYTHONPATH``. ``python -m api.main`` is not a module in that tree, and
``PYTHONPATH=/app/src`` makes ``api`` a top-level package, which rejects
``from ..models``.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "infrastructure" / "global" / "docker" / "Dockerfile.prod"
PYPROJECT = ROOT / "pyproject.toml"
SERVER_SOURCE = ROOT / "python" / "src" / "api" / "server.py"

EXPECTED_MODULE = "src.api.server"
EXPECTED_CONTEXT = "python/src/api/server.py"
EXPECTED_IMAGE = "/app/src/api/server.py"
MAIN_START = 'uvicorn.run(app, host="0.0.0.0", port=8000)'


class CheckError(Exception):
    """The production image command does not match the server layout."""


@dataclass(frozen=True)
class Layout:
    """Resolved runtime command and the context file it executes."""

    module: str
    workdir: str
    pythonpath: str
    image_path: str
    context_path: str
    installer: str


def _logical_lines(text: str) -> list[str]:
    """Join ``\\`` continuations and drop comments."""
    joined: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        code = raw.split("#", 1)[0].rstrip()
        if not code.strip():
            continue
        if code.endswith("\\"):
            buffer += code[:-1].rstrip() + " "
            continue
        buffer += code.strip()
        joined.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        joined.append(buffer.strip())
    return joined


def _runtime_lines(text: str) -> list[str]:
    stages = re.split(r"(?m)^(?=FROM )", text)
    runtime = [stage for stage in stages if re.search(r"(?i)\bAS runtime\b", stage)]
    if len(runtime) != 1:
        message = "Dockerfile.prod must have one runtime stage"
        raise CheckError(message)
    return _logical_lines(runtime[0])


def _resolve(workdir: str, dest: str) -> str:
    path = Path(dest)
    if path.is_absolute():
        return path.as_posix()
    return (Path(workdir) / path).as_posix()


def _env_value(body: str, key: str) -> str | None:
    for token in body.split():
        name, separator, value = token.partition("=")
        if separator and name == key:
            return value
    return None


def _parse_cmd(line: str) -> list[str]:
    try:
        parsed = json.loads(line[4:].strip())
    except json.JSONDecodeError as exc:
        message = f"CMD must be exec-form JSON: {exc}"
        raise CheckError(message) from exc
    if not isinstance(parsed, list) or not all(
        isinstance(part, str) for part in parsed
    ):
        message = "CMD must be a JSON list of strings"
        raise CheckError(message)
    return parsed


def _context_copy(line: str, workdir: str) -> tuple[str, str] | None:
    if not line.startswith("COPY ") or "--from=" in line:
        return None
    parts = [part for part in line.split() if not part.startswith("--")]
    if len(parts) != 3:
        message = f"expected one COPY source and dest, got {line}"
        raise CheckError(message)
    return parts[1], _resolve(workdir, parts[2])


def _walk_runtime(
    text: str,
) -> tuple[str, str, list[tuple[str, str]], list[str] | None]:
    workdir = "/"
    pythonpath = ""
    copies: list[tuple[str, str]] = []
    cmd: list[str] | None = None
    for line in _runtime_lines(text):
        if line.startswith("WORKDIR "):
            workdir = _resolve(workdir, line.split(None, 1)[1])
        elif line.startswith("ENV "):
            value = _env_value(line[4:], "PYTHONPATH")
            if value is not None:
                pythonpath = value
        elif line.startswith("CMD "):
            cmd = _parse_cmd(line)
        else:
            copied = _context_copy(line, workdir)
            if copied is not None:
                copies.append(copied)
    return workdir, pythonpath, copies, cmd


def _image_path(pythonpath: str, copies: list[tuple[str, str]]) -> str:
    relative = Path(*EXPECTED_MODULE.split(".")).with_suffix(".py")
    for entry in pythonpath.split(":"):
        if not entry:
            continue
        candidate = _resolve(entry, relative.as_posix())
        for _source, dest in copies:
            prefix = dest.rstrip("/")
            if candidate == dest or candidate.startswith(prefix + "/"):
                return candidate
    return ""


def _context_path(image_path: str, copies: list[tuple[str, str]]) -> str:
    image = Path(image_path)
    for source, dest in copies:
        try:
            remainder = image.relative_to(dest)
        except ValueError:
            continue
        return (Path(source) / remainder).as_posix()
    return ""


def layout_from_dockerfile(text: str) -> Layout:
    """Return the runtime module and the context file the image copies in."""
    installer = ""
    for line in _logical_lines(text):
        if line.startswith("RUN ") and "uv pip install" in line:
            installer = line

    workdir, pythonpath, copies, cmd = _walk_runtime(text)
    if cmd != ["python", "-m", EXPECTED_MODULE]:
        message = (
            f"CMD must be python -m {EXPECTED_MODULE} "
            f"(src/api/server.py starts uvicorn on app), got {cmd}"
        )
        raise CheckError(message)
    if not pythonpath:
        message = "runtime stage must set PYTHONPATH"
        raise CheckError(message)

    image_path = _image_path(pythonpath, copies)
    if image_path != EXPECTED_IMAGE:
        message = (
            f"PYTHONPATH {pythonpath} does not place {EXPECTED_MODULE} at "
            f"{EXPECTED_IMAGE} (got {image_path or 'no copied path'})"
        )
        raise CheckError(message)

    context_path = _context_path(image_path, copies)
    if context_path != EXPECTED_CONTEXT:
        message = (
            f"image file must be copied from {EXPECTED_CONTEXT}, got {context_path}"
        )
        raise CheckError(message)
    if "fastapi" not in installer or "uvicorn" not in installer:
        message = "the image install must include fastapi and uvicorn"
        raise CheckError(message)

    return Layout(
        module=EXPECTED_MODULE,
        workdir=workdir,
        pythonpath=pythonpath,
        image_path=image_path,
        context_path=context_path,
        installer=installer,
    )


def third_party_imports(source: str) -> set[str]:
    """Top-level third-party modules imported by ``source``."""
    modules: set[str] = set()
    for raw in source.splitlines():
        if raw[:1].isspace() or not raw.strip():
            continue
        if raw.startswith("import "):
            for name in raw[len("import ") :].split(","):
                modules.add(name.strip().split(".", 1)[0].split(" as ", 1)[0])
        elif raw.startswith("from ") and not raw.startswith("from ."):
            module = raw.split()[1]
            modules.add(module.split(".", 1)[0])
    return {name for name in modules if name not in sys.stdlib_module_names}


def project_dependencies(pyproject_text: str) -> set[str]:
    """Distribution names declared in ``[project].dependencies``."""
    data = tomllib.loads(pyproject_text)
    names: set[str] = set()
    for dep in data["project"]["dependencies"]:
        name = re.split(r"[<>=!~\[]", dep, maxsplit=1)[0]
        names.add(name.strip().lower().replace("_", "-"))
    return names


def missing_server_dependencies(
    source: str, dependencies: set[str], installer: str
) -> list[str]:
    """Third-party imports that neither pyproject nor the image install provides."""
    provided = set(dependencies)
    install = installer.lower()
    missing: list[str] = []
    for module in sorted(third_party_imports(source)):
        dist = module.lower().replace("_", "-")
        if dist in provided or dist in install:
            continue
        missing.append(module)
    return missing


def require_pinned_server(layout: Layout, source_path: Path = SERVER_SOURCE) -> None:
    """Fail unless the copied module exists and starts uvicorn on ``app``."""
    if not source_path.is_file():
        message = (
            f"{layout.context_path} is not in the tree; check out the python submodule"
        )
        raise CheckError(message)
    source = source_path.read_text(encoding="utf-8")
    if "app = FastAPI(" not in source or MAIN_START not in source:
        message = f"{source_path} does not start via {MAIN_START}"
        raise CheckError(message)
    if 'if __name__ == "__main__":' not in source:
        message = f"{source_path} has no __main__ block for python -m"
        raise CheckError(message)
    dependencies = project_dependencies(PYPROJECT.read_text(encoding="utf-8"))
    missing = missing_server_dependencies(source, dependencies, layout.installer)
    if missing:
        message = (
            f"image is missing imports required by server.py: {', '.join(missing)}"
        )
        raise CheckError(message)


def main() -> None:
    """Check the Dockerfile on disk and the pinned server source."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    layout = layout_from_dockerfile(text)
    require_pinned_server(layout)
    print(f"ok {layout.module} -> {layout.image_path} from {layout.context_path}")


if __name__ == "__main__":
    try:
        main()
    except CheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
