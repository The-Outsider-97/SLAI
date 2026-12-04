"""The desktop program's pieces agree with each other: ``desktop.json`` (read by the launcher build), the Tauri shell (Rust constants, window and product
names, versions) and the application itself (its protocol line and options). Nothing here needs Rust or PyInstaller."""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from .. import __version__
from ..app import DEFAULT_PORT, SLUG, TITLE, main
from ...tools.desktop import Linked, engine_name, prefix

APP = Path(__file__).resolve().parent.parent
TAURI = APP / "src-tauri"
DESC = json.loads((APP / "desktop.json").read_text(encoding="utf-8"))


def rust_const(name: str) -> str:
    m = re.search(rf'const {name}: (?:&str|u16) = "?([^";]+)"?;', (TAURI / "src" / "desktop.rs").read_text(encoding="utf-8"))
    assert m, name
    return m.group(1)


class DesktopDescription(unittest.TestCase):
    def test_description_names_this_application(self):
        self.assertEqual(DESC["slug"], SLUG)
        self.assertEqual(DESC["title"], TITLE)
        self.assertEqual(DESC["module"], f"applications.{APP.name}")
        self.assertTrue((APP / "__main__.py").is_file())
        self.assertTrue((APP.parent.parent / DESC["requirements"].replace("\\", "/")).is_file())

    def test_description_makes_a_launcher_description(self):
        keys = ("slug", "title", "module", "needs", "requirements", "build_script")
        linked = Linked(**{k: DESC[k] for k in keys})
        self.assertEqual(linked.folder, APP.name)

    def test_the_rust_shell_speaks_the_same_protocol(self):
        self.assertEqual(rust_const("READY_PREFIX"), prefix(SLUG) + "_READY ")
        self.assertEqual(rust_const("ERROR_PREFIX"), prefix(SLUG) + "_ERROR ")
        self.assertEqual(rust_const("ENGINE_EXE"), engine_name(SLUG))
        self.assertEqual(rust_const("TITLE"), TITLE)
        self.assertEqual(int(rust_const("PREFERRED_PORT")), DESC["port"])
        self.assertNotEqual(DESC["port"], DEFAULT_PORT)                  # the window's own port must not be the browser version's, so both can run

    def test_the_rust_shell_starts_the_application_module_with_the_desktop_options(self):
        rs = (TAURI / "src" / "desktop.rs").read_text(encoding="utf-8")
        self.assertIn(f'"{DESC["module"]}"', rs)
        for flag in ("--no-browser", "--ready-line", "--exit-on-stdin-close", "--port-fallback"):
            self.assertIn(flag, rs)
        self.assertIn("window.shadowSovereigntyFailed", rs)
        self.assertIn("window.shadowSovereigntyFailed", (TAURI / "splash" / "splash.js").read_text(encoding="utf-8"))

    def test_names_and_versions_agree(self):
        conf = json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["productName"], DESC["productName"])
        self.assertEqual(conf["identifier"], DESC["identifier"])
        self.assertEqual(conf["app"]["windows"][0]["title"], DESC["productName"])
        self.assertEqual(conf["version"], __version__)
        cargo = (TAURI / "Cargo.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{__version__}"', cargo)
        self.assertEqual(json.loads((APP / "package.json").read_text(encoding="utf-8"))["version"], __version__)
        for icon in conf["bundle"]["icon"]:
            self.assertTrue((TAURI / icon).is_file(), icon)

    def test_the_shell_grants_the_page_nothing_and_ships_the_launcher(self):
        cap = json.loads((TAURI / "capabilities" / "default.json").read_text(encoding="utf-8"))
        self.assertEqual(cap["permissions"], [])
        win = json.loads((TAURI / "tauri.windows.conf.json").read_text(encoding="utf-8"))
        self.assertEqual(win["bundle"]["resources"], {"engine/": "engine/"})

    def test_the_start_up_screens_are_the_shared_one_with_the_atlas_logo(self):
        page = (APP / "src" / "client" / "index.html").read_text(encoding="utf-8")
        tag = re.search(r'<script src="startup/loader\.js"[^>]*>', page)
        self.assertIsNotNone(tag, "the page must load the shared start-up screen")
        attrs = dict(re.findall(r'data-(\w+)="([^"]*)"', tag.group(0)))
        self.assertEqual(attrs["name"], TITLE)
        self.assertEqual(attrs["variant"], "branded")                    # the stage-reporting layout SLAI Writer uses
        self.assertTrue((APP / "assets" / attrs["logo"].rsplit("/", 1)[1]).is_file())
        splash = (TAURI / "splash" / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="startup/loader.css"', splash)               # the native window shows the same screen before the page does
        self.assertIn('class="slai-startup spadra-startup slai-startup-live"', splash)
        self.assertIn(f"<h1>{TITLE}</h1>", splash)
        self.assertIn(attrs["subtitle"], splash)
        self.assertEqual((TAURI / "splash" / "logo.png").stat().st_size > 0, True)
        self.assertIn("npm run splash", json.loads((APP / "package.json").read_text(encoding="utf-8"))["scripts"]["app:build:windows"])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_the_splash_gets_the_shared_stylesheet_from_the_kit(self):
        with tempfile.TemporaryDirectory() as out:
            done = subprocess.run(["node", str(APP.parent / "tools" / "build" / "publish-startup.mjs"), out], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual((Path(out) / "startup" / "loader.css").read_bytes(), (APP.parent / "tools" / "web" / "startup" / "loader.css").read_bytes())

    def test_the_splash_page_needs_no_inline_code(self):
        html = (TAURI / "splash" / "index.html").read_text(encoding="utf-8")
        self.assertNotRegex(html, r"<script>[^<]")
        self.assertNotIn("style=", html)


class DesktopStart(unittest.TestCase):
    def test_a_failed_start_is_one_error_line_for_the_window(self):
        with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryDirectory() as data:
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main(["--no-browser", "--ready-line", "--client-dir", empty, "--data-dir", data])
        self.assertNotEqual(code, 0)
        lines = [l for l in out.getvalue().splitlines() if l.startswith(prefix(SLUG) + "_ERROR ")]
        self.assertEqual(len(lines), 1, out.getvalue())
        self.assertIn("Web client", lines[0])

    def test_without_the_ready_option_no_protocol_line_is_printed(self):
        with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryDirectory() as data:
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                main(["--no-browser", "--client-dir", empty, "--data-dir", data])
        self.assertNotIn("_ERROR ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
