"""The CHANGELOG must list releases newest-first.

The blocks had drifted: tiny-cli shipped 1.3.6 but its CHANGELOG listed
1.3.5, 1.3.4, 1.3.3 and only then 1.3.6, buried in the middle of the file.
tiny-validator had 0.7.4 above 0.7.5. snapdb had 0.18.1 above 0.18.2.
tiny-router had 0.7.0 above 0.7.3. fast-cache had 0.8.0 above 0.7.3.

A reader who opens a CHANGELOG to answer 'what changed in the latest
release' takes the first version heading they see. When that is not the
newest, the file misleads about the current state of the project - and a
reader hunting for the 1.3.6 notes finds them sandwiched between older
releases and concludes the release was never shipped.

This checks the order of the version headings only. The prose inside each
block is not inspected.
"""

import os
import re
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))

# A version heading, with or without brackets, with or without a 'v'.
VERSION_HEADING = re.compile(r"^##\s+\[?v?(\d+(?:\.\d+)*)")

# Headings that are not versions and are exempt from the ordering rule.
# 'Unreleased' is by convention first; a docs-only section keeps its place.
IGNORED = re.compile(r"unreleased", re.IGNORECASE)


def changelog_path():
    return os.path.join(ROOT, "CHANGELOG.md")


def version_headings():
    """Every version heading in the file, in file order."""
    with open(changelog_path(), encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    found = []
    for line in lines:
        if not line.startswith("## "):
            continue
        if IGNORED.search(line):
            continue
        m = VERSION_HEADING.match(line)
        if m:
            found.append(tuple(int(part) for part in m.group(1).split(".")))
    return found


class TestChangelogOrder(unittest.TestCase):
    def test_changelog_exists(self):
        self.assertTrue(os.path.isfile(changelog_path()), "CHANGELOG.md is missing")

    def test_versions_are_descending(self):
        versions = version_headings()
        self.assertGreaterEqual(len(versions), 2, "not enough version headings to check")
        for newer, older in zip(versions, versions[1:]):
            self.assertGreater(
                newer,
                older,
                "CHANGELOG.md lists %s after %s; releases must run newest-first"
                % (".".join(map(str, older)), ".".join(map(str, newer))),
            )

    def test_unreleased_is_at_the_top(self):
        """An 'Unreleased' section buried mid-file is a section nobody reads."""
        with open(changelog_path(), encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        headings = [l for l in lines if l.startswith("## ")]
        unreleased = [
            i for i, h in enumerate(headings) if IGNORED.search(h)
        ]
        if not unreleased:
            self.skipTest("no Unreleased section")
        self.assertEqual(
            unreleased[0],
            0,
            "the Unreleased section is at heading %d, not the top" % unreleased[0],
        )

    def test_newest_version_is_first(self):
        versions = version_headings()
        self.assertTrue(versions, "no version headings found")
        self.assertEqual(versions[0], max(versions))


if __name__ == "__main__":
    unittest.main()
