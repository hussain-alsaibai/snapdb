"""Guard the llms.txt API list against drift.

An agent reads llms.txt before it decides which library to use. The list is
a claim about the public API, and until now nothing checked it.

On 2026-12-27 llms.txt advertised:

    - `db.cdc()` - change data capture log

There is no such method. `def cdc` appears nowhere in the package; the class
is `CDCLog`, and it is passed to SnapDB as `cdc=`. An agent that read the
manifest and wrote the documented call got an AttributeError on first use.

It was not the only one. The same manifest also advertised `db.scan(...)`,
`db.columnar(name)`, `db.vector_index(name, dim=128)` and `db.profile()` -
none of which exist either - and an entire "MCP server" section whose
`from snapdb.mcp_server import serve` line imports a module that was never
in the repository, under any commit. Six documented capabilities, zero of
them real. The manifest was the file an agent trusted most, and it was the
least checked file in the repo.

The README had the same defect and it shipped: the CDC example reopened a
file the process still held, and raised

    RuntimeError: Database is already open in this process: data.snap

on copy-paste. The static tests were green the whole time.

This module checks the manifest against the real package:

- every `db.<name>` it lists must exist on SnapDB
- every top-level name it lists must be exported by the package
- every `from <module> import <name>` it shows must resolve
- every method it lists for a class must exist on that class

PR #39 fixed the README; this guards the manifest.

Issue #41.
"""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path

import pytest

import snapdb

ROOT = Path(__file__).resolve().parents[1]
LLMS = ROOT / "llms.txt"

# Methods llms.txt advertises as db.<name>. Each must exist on SnapDB.
DOCUMENTED_DB_METHODS = [
    "insert", "get", "select", "select_where", "find", "group_by",
    "aggregate", "count_where", "create_index", "create_range_index",
    "replace_schema",
]

# Top-level names llms.txt advertises. Each must be exported by the package.
DOCUMENTED_NAMES = [
    "SnapDB", "Schema", "ColumnDef", "ColumnarTable",
    "Column", "Metrics", "CDCLog", "QueryProfiler",
    "Query", "query", "VectorIndex",
]

# Methods llms.txt advertises for a class. Each must exist on that class.
DOCUMENTED_CLASS_METHODS = {
    "VectorIndex": ["add", "search", "remove", "clear", "to_dict", "from_dict"],
    "QueryProfiler": ["enable", "disable", "stats", "report", "reset"],
}

# Constructor kwargs llms.txt advertises. Each must be a real parameter.
DOCUMENTED_CLASS_KWARGS = {
    "CDCLog": ["callback", "log_file"],
}


def _text() -> str:
    assert LLMS.is_file(), "llms.txt is missing"
    return LLMS.read_text(encoding="utf-8")


def _api_section() -> str:
    """Return the text of the '## Public API' section."""
    text = _text()
    marker = "## Public API"
    assert marker in text, "llms.txt has no '## Public API' section"
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize("name", DOCUMENTED_DB_METHODS)
def test_documented_db_method_exists(name: str) -> None:
    """Every db.<name> the manifest lists must exist on SnapDB."""
    assert hasattr(snapdb.SnapDB, name), (
        f"llms.txt documents db.{name}() but SnapDB has no such method"
    )


@pytest.mark.parametrize("name", DOCUMENTED_NAMES)
def test_documented_name_is_exported(name: str) -> None:
    """Every name the manifest lists must be exported by the package."""
    assert hasattr(snapdb, name), (
        f"llms.txt documents {name} but snapdb does not export it"
    )


@pytest.mark.parametrize("cls_name", sorted(DOCUMENTED_CLASS_METHODS))
def test_documented_class_method_exists(cls_name: str) -> None:
    """Every method the manifest lists for a class must exist on it."""
    cls = getattr(snapdb, cls_name)
    for method in DOCUMENTED_CLASS_METHODS[cls_name]:
        assert hasattr(cls, method), (
            f"llms.txt documents {cls_name}.{method}() but it does not exist"
        )


def test_every_listed_db_method_is_actually_listed() -> None:
    """The guard above only catches names we remember to list.

    This catches the reverse: a db.* name in the manifest that the curated
    list forgot, which would mean no guard covered it.
    """
    listed = set(re.findall(r"^- `db\.([A-Za-z_][A-Za-z0-9_]*)", _api_section(), re.M))
    unknown = sorted(listed - set(DOCUMENTED_DB_METHODS))
    assert not unknown, (
        f"llms.txt lists db methods no guard covers: {unknown}"
    )


def test_no_method_is_documented_twice() -> None:
    """A duplicated manifest line is a drift signal, not a style choice."""
    listed = re.findall(r"^- `db\.([A-Za-z_][A-Za-z0-9_]*)", _api_section(), re.M)
    dupes = sorted({n for n in listed if listed.count(n) > 1})
    assert not dupes, f"llms.txt lists these twice: {dupes}"


@pytest.mark.parametrize("cls_name", sorted(DOCUMENTED_CLASS_KWARGS))
def test_documented_class_kwarg_exists(cls_name: str) -> None:
    """Every constructor kwarg the manifest lists must be a real parameter."""
    cls = getattr(snapdb, cls_name)
    params = inspect.signature(cls.__init__).parameters
    for kwarg in DOCUMENTED_CLASS_KWARGS[cls_name]:
        assert kwarg in params, (
            f"llms.txt documents {cls_name}({kwarg}=...) but it is not a parameter"
        )


def test_every_documented_import_resolves() -> None:
    """Every `from X import Y` in the manifest must actually import.

    This is the check that would have caught the MCP section, which
    advertised `from snapdb.mcp_server import serve` for a module that was
    never in the repository, under any commit.
    """
    pattern = re.compile(
        r"^\s*from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+([^\n]+)",
        re.M,
    )
    failures = []
    for module_name, imported in pattern.findall(_text()):
        for name in [n.strip() for n in imported.split(",") if n.strip()]:
            if name == "*":
                continue
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                failures.append(
                    f"llms.txt imports {module_name}, which does not exist"
                )
                continue
            if not hasattr(module, name):
                failures.append(
                    f"llms.txt imports {name} from {module_name}, "
                    f"which does not export it"
                )
    assert not failures, "llms.txt documents imports that do not resolve:\n" + (
        "\n".join(failures)
    )


def test_documented_signature_matches_reality() -> None:
    """The CDC line names a class and its kwargs; keep them honest."""
    params = inspect.signature(snapdb.CDCLog.__init__).parameters
    for kw in ("callback", "log_file"):
        assert kw in params, f"CDCLog has no {kw} parameter"

    snapdb_params = inspect.signature(snapdb.SnapDB.__init__).parameters
    assert "cdc" in snapdb_params, (
        "SnapDB has no cdc parameter, so llms.txt cannot say 'pass as cdc='"
    )


def test_install_line_is_present() -> None:
    """llms.txt is the manifest an agent reads; it must name the install."""
    text = _text()
    assert "pip install pysnapdb" in text, (
        "llms.txt does not tell an agent how to install the package"
    )
