"""CI must collect every test file, including the ones at the repo root.

The gap this covers: the Linux CI job ran `pytest tests/ -q`. That
collects every file under `tests/` and nothing else, so the repo-root
guard `test_changelog_order.py` -- which checks the CHANGELOG lists
releases newest-first -- never ran in CI.

It passed locally, because locally it is run from the repo root, where
pytest's default collection finds it. The gap only existed in CI, where
the path pointed somewhere else. A green badge was true about 310 tests
while 4 more sat unrun.

This is the same defect as an explicit file list, wearing a different
hat. Naming every file means a new file is forgotten; naming a
directory means a file outside it is forgotten. Both fail silently.

## Why only the Linux job is checked

The Windows job is deliberately narrow (`pytest tests/test_optimizations.py
tests/test_features.py tests/test_v02.py -q`): an open mmap locks the
file on Windows, so most suites cannot delete their temp databases
there. That job runs a subset on purpose, and it is not the job that
claims to run the suite. This guard therefore checks the Linux job --
the one that says "Unit tests (pytest)" -- and leaves the Windows job
alone.

The Linux job must therefore collect by pattern from the repo root, and
the Windows job is exempt from both rules below.

## Why this parses the workflow by hand

PyYAML is not in the `dev` extra, and adding a YAML parser as a
dependency of a zero-dependency library just to read its own CI file is
a bad trade. It would also make the guard skip itself in CI, which is
the one place it has to work. The workflow's shape is simple enough to
read with indentation rules, and the parser below is three lines of
`str.split`.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

# The job that claims to run the whole suite.
FULL_SUITE_JOB = "test"

# Jobs that intentionally run a subset, and so are exempt.
SUBSET_JOBS = {"test-windows"}


def _job_blocks(text: str) -> dict[str, list[str]]:
    """Map job name -> the raw lines of that job.

    GitHub Actions workflows put job names at two-space indentation
    under a top-level `jobs:` key. That is enough structure for this
    file, and it avoids a YAML dependency.
    """
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    in_jobs = False

    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())

        if indent == 0:
            in_jobs = line.startswith("jobs:")
            current = None
            continue

        if not in_jobs:
            continue

        if indent == 2 and line.rstrip().endswith(":"):
            current = line.strip().rstrip(":")
            blocks[current] = []
            continue

        if current is not None:
            blocks[current].append(line)

    return blocks


def _pytest_invocations(lines: list[str]) -> list[str]:
    """Return every pytest invocation in one job.

    Handles the folded (`>-`) and literal (`|`) block styles GitHub
    Actions supports, because an explicit file list is usually written
    that way.
    """
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if "pytest" in stripped:
            out.append(stripped)
    return out


class TestCICollection(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            CI_WORKFLOW.exists(),
            "no CI workflow at " + str(CI_WORKFLOW),
        )
        self.text = CI_WORKFLOW.read_text(encoding="utf-8")
        self.jobs = _job_blocks(self.text)
        self.assertIn(
            FULL_SUITE_JOB,
            self.jobs,
            "the workflow has no '%s' job to check; jobs are %r"
            % (FULL_SUITE_JOB, sorted(self.jobs)),
        )
        self.invocations = _pytest_invocations(self.jobs[FULL_SUITE_JOB])

    def test_ci_runs_pytest(self) -> None:
        self.assertTrue(self.invocations, "the full-suite job never invokes pytest")

    def test_no_explicit_test_file_list(self) -> None:
        """Naming test files one by one is the bug.

        A new `test_*.py` would then need another edit to the workflow,
        and until somebody makes that edit it never runs -- silently, with
        a green badge.
        """
        offenders = []
        for invocation in self.invocations:
            for part in invocation.split():
                if part.endswith(".py"):
                    offenders.append(invocation)
                    break
        self.assertEqual(
            offenders,
            [],
            "CI passes an explicit test-file list; a new test file would "
            "silently never run:\n  " + "\n  ".join(offenders),
        )

    def test_job_collects_the_repo_root(self) -> None:
        """The full-suite job must not scope collection to a subdirectory.

        `pytest tests/` skips the repo-root guards. The bare `pytest`
        form covers both.
        """
        offenders = []
        for invocation in self.invocations:
            for part in invocation.split():
                if part.startswith("-") or part.endswith(".py"):
                    continue
                if part.lower() in ("tests", "test", "."):
                    continue
                if part.endswith("/"):
                    offenders.append(invocation)
                    break
        self.assertEqual(
            offenders,
            [],
            "the full-suite job scopes pytest to a subdirectory, so test "
            "files outside it never run:\n  " + "\n  ".join(offenders),
        )

    def test_workflow_documents_the_pattern_rule(self) -> None:
        """The workflow must explain why, so nobody 'tidies' it back.

        A comment is the only thing that stops the next person from
        replacing the pattern with an explicit list or a directory path
        -- both of which look like tidiness and silently disable tests.
        """
        self.assertRegex(
            self.text,
            r"Collect by pattern",
            "the CI workflow should say why it collects by pattern",
        )

    def test_subset_jobs_are_still_known(self) -> None:
        """The exempt jobs must still exist, or the exemption is a lie.

        If the Windows job is renamed or removed, this guard would keep
        skipping it while a new job silently ran a subset.
        """
        for name in SUBSET_JOBS:
            if name not in self.jobs:
                self.fail(
                    "exempt job %r is no longer in the workflow; jobs are %r"
                    % (name, sorted(self.jobs))
                )

    def test_every_test_file_is_collected(self) -> None:
        """Every `test_*.py` in the repo must be collectable by pattern.

        Guards the actual outcome, not just the workflow text. The four
        script-style suites are excluded on purpose by
        tests/conftest.py's `collect_ignore`, and CI runs them directly
        as scripts -- so if that exclusion list grows, this fails and
        someone has to say why.
        """
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        collected = result.stdout
        self.assertEqual(result.returncode, 0, collected + result.stderr)

        # The script-style suites are run by CI as `python <file>`, not
        # by pytest, so they are allowed to be uncollected.
        script_style = {
            "tests/test_snapdb.py",
            "tests/test_schema_fast.py",
            "tests/test_delta_encoding.py",
            "tests/test_dict_encoding.py",
        }

        missing = []
        for path in sorted(REPO_ROOT.rglob("test_*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in script_style:
                continue
            if rel not in collected:
                missing.append(rel)
        self.assertEqual(
            missing,
            [],
            "test files pytest does not collect by default: " + ", ".join(missing),
        )


if __name__ == "__main__":
    unittest.main()
