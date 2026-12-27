"""Execute the README's runnable Python blocks.

test_readme_consistency.py checks the README against the API by *inspection*:
it parses the blocks and asks whether the names they mention exist. That
catches "the README documents a method that was deleted", but it cannot
catch "the README asks the reader to open the same file twice", because
both spellings pass every static check.

That is how the Quick Start shipped a block that raised

    RuntimeError: Database is already open in this process: data.snap

on copy-paste. A reader who followed the docs got a crash. The static
tests were green the whole time.

So this module actually *runs* the README blocks in a subprocess, in a
throwaway directory, and requires them to exit cleanly. Only blocks that
are self-contained (they import snapdb themselves) are executed; a block
that continues an earlier one is skipped rather than guessed at.

Issue #41.
"""

import os
import pathlib
import re
import subprocess
import sys
import textwrap

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

FENCE = chr(96) * 3
BLOCK_RE = re.compile(FENCE + r"python\n(.*?)" + FENCE, re.S)

# Blocks that open a database or bind a port are run in their own process
# with their own working directory, so they cannot collide with each other.
TIMEOUT = 60


def _blocks():
    text = README.read_text(encoding="utf-8")
    return BLOCK_RE.findall(text)


def _is_self_contained(block):
    """A block is runnable on its own if it imports snapdb itself.

    The README deliberately mixes standalone examples with continuation
    fragments ("# now add an index", using a name defined above). A
    fragment raises NameError under a naive runner, which is not a defect
    in the documentation. Only blocks that stand alone are executed.
    """
    return bool(re.search(r"^\s*from\s+snapdb\s+import|^\s*import\s+snapdb\b",
                          block, re.M))


def _run_block(block, tmp_path):
    """Execute one block in a fresh interpreter inside tmp_path."""
    script = tmp_path / "block.py"
    script.write_text(textwrap.dedent(block), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    # A subprocess started in tmp_path puts tmp_path on sys.path, not the
    # repo - so "import snapdb" fails unless the repo is put there too.
    # CI installs the package (pip install -e ".[dev,numpy]"), but a bare
    # checkout has no install, and the guard must hold in both.
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) + os.pathsep + existing if existing
        else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        env=env,
    )


def test_readme_has_runnable_blocks():
    """Guard the guard: if this ever finds no blocks, it is testing nothing."""
    blocks = _blocks()
    assert blocks, "README contains no python code blocks"
    runnable = [b for b in blocks if _is_self_contained(b)]
    assert runnable, "README has no self-contained python block to execute"


def test_readme_runnable_blocks_execute(tmp_path):
    """Every self-contained README block must run without raising.

    This is the regression guard for issue #41: the Quick Start used to
    reopen the same database file in the same process, which raises
    RuntimeError("Database is already open in this process").
    """
    failures = []
    ran = 0
    for idx, block in enumerate(_blocks()):
        if not _is_self_contained(block):
            continue
        ran += 1
        # Each block gets its own directory so two blocks that both write
        # "data.snap" cannot interfere.
        work = tmp_path / ("block_{:02d}".format(idx))
        work.mkdir()
        try:
            proc = _run_block(block, work)
        except subprocess.TimeoutExpired:
            failures.append("block {}: timed out after {}s".format(idx, TIMEOUT))
            continue
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()
            detail = "\n".join(tail[-6:]) if tail else "(no stderr)"
            failures.append("block {} exited {}:\n{}".format(
                idx, proc.returncode, detail))

    assert ran > 0, "no self-contained README block was executed"
    assert not failures, (
        "README python blocks failed when executed:\n\n" + "\n\n".join(failures)
    )
