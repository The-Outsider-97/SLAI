"""Tests for the shared start-up checks: Python range, dependencies, the build record and the finding report."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from applications.tools import startup as ST
from applications.tools.agents import AgentHub, AgentSpec
from applications.tools.errors import StartupError


class CheckTests(unittest.TestCase):
    def test_python_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.10,<3.13"\n', encoding="utf-8")
            self.assertEqual(ST.check_python(root, "App", (3, 11, 4)).status, "ok")
            self.assertEqual(ST.check_python(root, "App", (3, 9, 1)).status, "error")
            self.assertEqual(ST.check_python(root, "App", (3, 13, 0)).status, "warn")
        self.assertEqual(ST.check_python(None, "App", (3, 8, 0)).status, "error")
        self.assertEqual(ST.check_python(None, "App", (3, 12, 0)).status, "ok")

    def test_dependency_findings(self) -> None:
        req = ("numpy", "numpy", "1.24", "the Spatial Agent")
        have = lambda name: "2.0.1"
        self.assertEqual(ST.check_dependency(req, "App", required=True, installed=have, importable=lambda m: True).status, "ok")
        old = ST.check_dependency(req, "App", required=True, installed=lambda n: "1.20.0", importable=lambda m: True)
        self.assertEqual((old.status, "older" in old.detail), ("error", True))
        gone = ST.check_dependency(req, "App", required=False, installed=lambda n: None, importable=lambda m: False)
        self.assertEqual(gone.status, "warn")
        self.assertIn("still starts", gone.fix)

    def test_slai_checkout_can_be_required(self) -> None:
        self.assertEqual(ST.check_slai(None, "App").status, "warn")
        self.assertEqual(ST.check_slai(None, "App", required=True).status, "error")
        self.assertEqual(ST.check_slai(Path("."), "App", required=True).status, "ok")

    def test_required_agent_that_does_not_import_blocks_start(self) -> None:
        def importer(name: str):
            raise ImportError("missing dependency")
        hub = AgentHub([AgentSpec("spatial", "Spatial Agent", "spatial_agent", "SpatialAgent"), AgentSpec("x", "X Agent", "x_agent", "X")], importer=importer)
        found = ST.check_agents(hub, ["spatial", "x"], required=["spatial"])
        self.assertEqual([f.status for f in found], ["error", "warn"])
        self.assertIn("no substitute", found[0].fix)
        self.assertIn("ImportError", found[0].detail)
        self.assertEqual(len(ST.blocking(found)), 1)

    def test_render(self) -> None:
        text = ST.render([ST.Finding("Python", "ok", "3.11"), ST.Finding("numpy", "error", "not installed", "pip install numpy")])
        self.assertIn("[ERROR] numpy", text)
        self.assertIn("-> pip install numpy", text)
        self.assertTrue(text.endswith("Cannot start: 1 blocking problem(s), 0 warning(s)."))


class ClientBuildTests(unittest.TestCase):
    def make(self, root: Path) -> tuple[Path, Path]:
        app, tools = root / "myapp", root / "tools"
        (app / "src" / "client").mkdir(parents=True)
        (tools / "web" / "src").mkdir(parents=True)
        (app / "src" / "client" / "main.ts").write_text("export {};\n", encoding="utf-8")
        (tools / "web" / "src" / "dom.ts").write_text("export {};\n", encoding="utf-8")
        (app / "tsconfig.build.json").write_text("{}", encoding="utf-8")
        (tools / "tsconfig.json").write_text("{}", encoding="utf-8")
        dist = app / "dist"
        (dist / "js" / "myapp" / "src" / "client").mkdir(parents=True)
        (dist / "js" / "tools" / "web" / "src").mkdir(parents=True)
        (dist / "index.html").write_text("<html></html>", encoding="utf-8")
        (dist / "js" / "myapp" / "src" / "client" / "main.js").write_text("", encoding="utf-8")
        (dist / "js" / "tools" / "web" / "src" / "dom.js").write_text("", encoding="utf-8")
        (dist / ST.BUILD_RECORD).write_text(json.dumps({"files": ST.client_inputs(app)}), encoding="utf-8")
        return app, dist

    def test_a_current_build_is_ok_and_a_changed_source_is_reported_by_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, dist = self.make(Path(tmp))
            self.assertEqual(ST.check_client(app, dist).status, "ok")
            (app / "src" / "client" / "main.ts").write_text("export const x = 1;\n", encoding="utf-8")
            found = ST.check_client(app, dist)
            self.assertEqual(found.status, "warn")
            self.assertIn("myapp/src/client/main.ts", found.detail)

    def test_touching_a_file_without_changing_it_does_not_make_the_build_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, dist = self.make(Path(tmp))
            path = app / "src" / "client" / "main.ts"
            path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(ST.check_client(app, dist).status, "ok")

    def test_missing_output_and_missing_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, dist = self.make(Path(tmp))
            (dist / "js" / "myapp" / "src" / "client" / "main.js").unlink()
            found = ST.check_client(app, dist)
            self.assertEqual(found.status, "error")
            self.assertIn("main.js", found.detail)
            (dist / "index.html").unlink()
            self.assertIn("not built", ST.check_client(app, dist).detail)

    def test_build_without_record_cannot_be_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, dist = self.make(Path(tmp))
            (dist / ST.BUILD_RECORD).unlink()
            self.assertEqual(ST.check_client(app, dist).status, "warn")

    def test_hash_matches_the_build_script_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = self.make(Path(tmp))
            inputs = ST.client_inputs(app)
            self.assertEqual(inputs["myapp/src/client/main.ts"], hashlib.sha256(b"export {};\n").hexdigest())
            self.assertIn("tools/tsconfig.json", inputs)

    def test_build_explains_what_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp)
            with self.assertRaises(StartupError) as caught:
                ST.build_client(app)
            self.assertTrue("node_modules" in caught.exception.message or "Node.js" in caught.exception.message)


if __name__ == "__main__":
    unittest.main()
