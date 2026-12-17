"""What ``--check`` and every start does before the server is built."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from applications.aether import startup as ST
from applications.aether.bridge import HUB
from applications.tools import slai


class Readiness(unittest.TestCase):
    def test_checking_builds_no_agent(self) -> None:
        """Regression: the check used to build every agent through the hub's default constructor, and the game then ran with those."""
        root = slai.activate(slai.find_slai_root(None))
        before = dict(HUB._agents)                                          # noqa: SLF001 - there is no public list of what has been built
        with tempfile.TemporaryDirectory() as tmp:
            findings = ST.check_environment(root, Path(tmp) / "missing", data_dir=Path(tmp))
        self.assertEqual(dict(HUB._agents), before)                         # noqa: SLF001
        names = {f.name for f in findings}
        for spec in HUB.specs.values():
            self.assertIn(f"Agent: {spec.label}", names)

    def test_a_missing_client_is_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            finding = ST.check_client(ST.HERE, Path(tmp) / "missing")
        self.assertEqual(finding.status, "error")


if __name__ == "__main__":
    unittest.main()
