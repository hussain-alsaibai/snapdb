"""Guard: the sdist must be self-consistent and its suite must run as shipped.

Three defects shipped in pysnapdb 0.18.0 on PyPI and none of them was visible
in a checkout, because a checkout has files an sdist does not:

1. ``tests/test_version_consistency.py`` read ``CHANGELOG.md`` and
   ``package.json`` from the repo root, and neither is in the sdist
   (2 failures after ``pip download && pytest``).
2. ``tests/test_delta_encoding.py`` and ``tests/test_dict_encoding.py`` define
   a helper called ``test()`` whose first parameter is ``name``, which pytest
   collects as a test nobody can call (``fixture 'name' not found``).
   ``pytest tests/ -q`` reported 2 errors on every CI run; they were tolerated
   because the run was not ``-x`` and nothing read the collected-error count.
3. Nothing compared the two halves, so (1) and (2) both survived a green build.

This file is that comparison. The packaging assertions only run inside an
unpacked sdist (``PKG-INFO`` beside the package); in a checkout they would be
asserting something the checkout cannot see.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
PKG_INFO = ROOT / "PKG-INFO"
IS_SDIST = PKG_INFO.is_file()


def _field(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}\s*=\s*(.+)$", text, re.MULTILINE)
    assert match, f"pyproject.toml has no {name}"
    return match.group(1).strip().strip('"')


class TestSdistCompleteness:
    """Only meaningful inside an unpacked sdist."""

    @pytest.mark.skipif(not IS_SDIST, reason="not running from an unpacked sdist")
    def test_files_the_suite_reads_are_shipped(self) -> None:
        """Anything the suite reads from the repo root must be in the tarball.

        The list used to be the literal ``("CHANGELOG.md", "package.json")``,
        which is why 0.18.5 shipped a tarball that failed its own suite: 0.18.3
        added ``examples/agent_memory.py`` and a test that compiles it, and the
        guard named the two files it had been written for. A hand-maintained
        list of "files the suite reads" is a list that goes stale the next time
        the suite reads a new one, and the failure only appears in the tarball,
        which nobody runs before publishing.

        The list is now derived from the suite itself: every path expression of
        the form ROOT / "a" / "b" in ``tests/`` is checked. A path the suite
        builds some other way still has to be added by hand -- the point is
        that the common spelling is discovered, not remembered.

        This file is excluded from its own scan. The first version of the scan
        included it and the docstring's example spelling was matched as a real
        reader, so the guard failed on a tarball that was correct.
        """
        referenced = set()
        for test_file in (ROOT / "tests").glob("*.py"):
            if test_file.name == Path(__file__).name:
                continue
            text = test_file.read_text(encoding="utf-8")
            for first, second in re.findall(
                r'parents\[1\]\s*/\s*"([^"]+)"(?:\s*/\s*"([^"]+)")?', text
            ):
                referenced.add(f"{first}/{second}" if second else first)

        # Named explicitly as well: these are read from the repo root by
        # tests that build the path differently, and they must stay shipped.
        referenced.update({"CHANGELOG.md", "package.json"})

        missing = sorted(name for name in referenced if not (ROOT / name).exists())
        assert not missing, (
            "sdist is missing files the test suite reads: "
            f"{missing}. Ship them in MANIFEST.in or stop reading them from "
            "the repo root."
        )
        # An empty set would make the assertion above vacuous, and a guard
        # that cannot fail is indistinguishable from one that passes.
        assert len(referenced) >= 3, (
            "the reference scan found fewer paths than known readers; the "
            f"regex is not matching the suite it is supposed to read: {referenced}"
        )

    @pytest.mark.skipif(not IS_SDIST, reason="not running from an unpacked sdist")
    def test_every_example_is_shipped_and_compiles(self) -> None:
        """An example missing from the tarball is a tarball whose suite fails."""
        examples = sorted((ROOT / "examples").glob("*.py"))
        assert examples, "sdist has no examples/ files"
        for path in examples:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")

    @pytest.mark.skipif(not IS_SDIST, reason="not running from an unpacked sdist")
    def test_sdist_version_matches_pkg_info(self) -> None:
        text = PKG_INFO.read_text(encoding="utf-8")
        match = re.search(r"^Version:\s*(\S+)", text, re.MULTILINE)
        assert match, "PKG-INFO has no Version field"
        assert _field(PYPROJECT.read_text(encoding="utf-8"), "version") == match.group(1)


class TestSuiteHasNoCollectorSmoke:
    """A module-level helper named ``test`` is collected by pytest, not called."""

    def test_no_collectable_helper_shadows_pytest(self) -> None:
        offenders = []
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            text = path.read_text(encoding="utf-8")
            # `def test(...)` at module level is collected with its first
            # parameter as a fixture name. That is never a test — it is a
            # helper that happens to be named like one.
            if re.search(r"^def test\(", text, re.MULTILINE):
                offenders.append(path.name)
        assert not offenders, (
            "these test modules define a pytest-collectable helper named "
            f"`test(...)`: {offenders}. Rename it to `check(...)`."
        )
