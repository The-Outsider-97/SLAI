"""The shared packager: file lists, the start-up of a finished package and the edits it makes to the Android project Tauri generates.

What this cannot test: the frozen engine and the phone's files with a real application (``package_app.py smoke`` uses those), Gradle and Kotlin."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.tools.packager import android, entry  # noqa: E402
from applications.tools.packager.core import RECORD, App, PackagingError, local_imports  # noqa: E402
from applications.tools.packager.page import check_page  # noqa: E402
from applications.tools.packager.stage import stage  # noqa: E402

DESCRIPTION = {"_note": "ignored", "slug": "demo", "title": "Demo", "port": 47999, "module": "demo_app", "code": ["demo_app/**/*.py"], "data_dir": "demo_app.x:folder",
               "phone_only": ["demo_app/mobile.py"], "agents": ["privacy"], "agents_left_out": {"language": "adds nothing"},
               "phone": {"id": "app.slai.demo", "start": "demo_app.mobile:start"}}
GRADLE = """plugins {
    id("com.android.application")
    id("rust")
}
android {
    namespace = "app.slai.demo"
}
apply(from = file("tauri.build.gradle.kts"))
"""


class Demo(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.write("packaging/app.json", json.dumps(DESCRIPTION))
        self.write("packaging/requirements-android.txt", "# a comment\nnumpy\njsonschema<4.18   # why\n")
        self.write("demo_app/__init__.py", "")
        self.write("demo_app/x.py", "import src.utils.sldc_sheets\n")
        self.write("demo_app/mobile.py", "from . import x\n")
        self.write("dist/index.html", "<html>")
        self.write("dist/a.js.map", "{}")
        self.app = App.load(self.folder)

    def write(self, rel: str, text: str) -> None:
        path = self.folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class Files(Demo):
    def lists(self, *files: str) -> None:
        for name in ("slai-files.txt", "slai-files-android.txt"):
            self.write(f"packaging/{name}", "# written by trace\n" + "\n".join(files))

    def test_an_import_that_is_not_in_the_list_is_named(self) -> None:
        self.lists("src/__init__.py")
        with self.assertRaises(PackagingError) as caught:
            self.app.files(False).check()
        self.assertIn("demo_app/x.py imports src.utils.sldc_sheets", str(caught.exception))

    def test_a_listed_file_that_is_gone_is_named(self) -> None:
        self.lists("src/utils/no_such_file.py")
        with self.assertRaises(PackagingError) as caught:
            self.app.files(False).check()
        self.assertIn("no_such_file.py is listed but does not exist", str(caught.exception))

    def test_phone_only_code_and_source_maps_stay_out_of_the_windows_package(self) -> None:
        self.lists("src/__init__.py")
        self.assertNotIn("demo_app/mobile.py", self.app.files(False).code)
        self.assertIn("demo_app/mobile.py", self.app.files(True).code)
        self.assertEqual([p for p in self.app.files(False).data() if p.startswith("dist/")], ["dist/index.html"])

    def test_only_what_a_module_needs_to_load_counts_for_slais_files(self) -> None:
        text = "import os\ndef f():\n    import src.utils.sldc_sheets\ntry:\n    import src.agents.reader\nexcept ImportError:\n    pass\n"
        self.assertEqual(local_imports(self.app, "src/x.py", text, loading_only=True), set())
        self.assertIn("src.utils.sldc_sheets", local_imports(self.app, "src/x.py", text))

    def test_the_phones_archive_changes_its_version_only_with_its_content(self) -> None:
        self.write("demo_app/x.py", "A = 1\n")
        self.lists()
        stage(self.app, self.folder / "one")
        stage(self.app, self.folder / "two")
        version = lambda name: (self.folder / name / "app.version").read_text()                              # noqa: E731
        self.assertEqual(version("one"), version("two"))
        self.write("demo_app/x.py", "A = 2\n")
        stage(self.app, self.folder / "two")
        self.assertNotEqual(version("one"), version("two"))
        with zipfile.ZipFile(self.folder / "one" / "app.zip") as archive:
            record = json.loads(archive.read(RECORD))
        self.assertEqual((record["phoneStart"], record["agentsLeftOut"]), ("demo_app.mobile:start", {"language": "adds nothing"}))


class Android(Demo):
    def setUp(self) -> None:
        super().setUp()
        self.write("demo_app/x.py", "")
        self.write("packaging/slai-files-android.txt", "")
        self.write("src-tauri/gen/android/app/build.gradle.kts", GRADLE)
        self.write("src-tauri/gen/android/build.gradle.kts", "buildscript {\n    dependencies {\n        classpath(\"x\")\n    }\n}\n")
        self.write("src-tauri/gen/android/gradle.properties", "a=b\n")
        self.write("src-tauri/gen/android/app/src/main/AndroidManifest.xml", "<manifest><application android:label=\"x\"></application></manifest>")
        self.android = self.folder / "src-tauri" / "gen" / "android"

    def everything(self) -> dict[str, bytes]:
        return {p.relative_to(self.android).as_posix(): p.read_bytes() for p in self.android.rglob("*") if p.is_file()}

    def test_the_project_gets_python_the_app_and_its_host_and_a_second_run_changes_nothing(self) -> None:
        android.patch(self.app)
        first = self.everything()
        gradle = first["app/build.gradle.kts"].decode()
        self.assertLess(gradle.index("com.android.application"), gradle.index("com.chaquo.python"))
        self.assertIn('install("jsonschema<4.18")', gradle)
        self.assertNotIn("why", gradle)
        host = first["app/src/main/java/app/slai/demo/EngineHost.kt"].decode()
        self.assertIn("package app.slai.demo", host)
        self.assertNotRegex(host + first["app/src/main/java/app/slai/demo/MainActivity.kt"].decode(), r"__[A-Z]+__")
        self.assertIn('android:allowBackup="false"', first["app/src/main/AndroidManifest.xml"].decode())
        self.assertIn("app/src/main/assets/app.zip", first)
        android.patch(self.app)
        self.assertEqual(self.everything(), first)

    def test_readers_earlier_block_is_replaced(self) -> None:
        old = "// ---- SReader (added by src-tauri/mobile/patch_android.py) ----\nchaquopy {\n}\n// ---- end of SReader ----\n"
        self.write("src-tauri/gen/android/app/build.gradle.kts", GRADLE + old)
        android.patch(self.app)
        self.assertEqual((self.android / "app" / "build.gradle.kts").read_text().count("chaquopy {"), 1)

    def test_a_template_it_does_not_know_stops_the_build_and_says_what_to_add(self) -> None:
        self.write("src-tauri/gen/android/build.gradle.kts", "plugins {}\n")
        with self.assertRaises(PackagingError) as caught:
            android.patch(self.app)
        self.assertIn("com.chaquo.python", str(caught.exception))


class Page(unittest.TestCase):
    """CADCon 1.1.0 was built without its shared stylesheet: every feature worked and the window had no colours."""

    FILES = {"/": ("text/html", '<html><link rel="stylesheet" href="/tools/ui.css"><script type="module" src="js/main.js"></script></html>'),
             "/tools/ui.css": ("text/css", ":root { --bg: #111; } body { background: var(--bg); color: var(--ink, red); }"),
             "/js/main.js": ("text/javascript", 'import { a } from "./a.js";\nconst text = "import nothing from here";'), "/js/a.js": ("text/javascript", "export const a = 1;")}

    def check(self, files: dict) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):                                     # noqa: N802
                kind, body = files.get(self.path.split("?")[0], (None, ""))
                self.send_response(200 if kind else 404)
                self.send_header("Content-Type", kind or "text/plain")
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *_args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return check_page(server.server_address[1], "t")

    def test_a_complete_page_passes(self) -> None:
        self.assertIn("all 3 files", self.check(self.FILES))

    def test_a_missing_stylesheet_or_script_stops_the_build(self) -> None:
        for gone in ("/tools/ui.css", "/js/a.js"):
            with self.assertRaises(PackagingError) as caught:
                self.check({k: v for k, v in self.FILES.items() if k != gone})
            self.assertIn(gone, str(caught.exception))

    def test_a_colour_no_stylesheet_defines_is_named(self) -> None:
        with self.assertRaises(PackagingError) as caught:
            self.check({**self.FILES, "/tools/ui.css": ("text/css", "body { color: var(--lost); }")})
        self.assertIn("--lost", str(caught.exception))


class StartUp(unittest.TestCase):
    def test_options_are_found_in_both_spellings_and_removed(self) -> None:
        args = ["--port", "1", "--slai-root", "/x", "--client-dir=/y", "--data-dir", "d"]
        self.assertEqual((entry.option(args, "--slai-root"), entry.option(args, "--client-dir")), ("/x", "/y"))
        self.assertEqual(entry.without(entry.without(args, "--slai-root"), "--client-dir"), ["--port", "1", "--data-dir", "d"])


class RealApplications(unittest.TestCase):
    """The four packaged applications in this folder: their lists still match SLAI, and an agent left out is not in them."""

    def test_the_lists_match_the_code(self) -> None:
        for name in ("CADCon", "Documaster", "Reader", "SciCal"):
            folder = ROOT / "applications" / name
            if not (folder / "packaging" / "app.json").is_file():
                continue
            app = App.load(folder)
            for phone in (False, True) if app.phone else (False,):
                with self.subTest(app=name, phone=phone):
                    files = app.files(phone)
                    files.check()
                    for role in app.agents_left_out:
                        self.assertNotIn(f"src/agents/{role}_agent.py", files.code)
                    for role in app.agents:
                        self.assertIn(f"src/agents/{role}_agent.py", files.code)


if __name__ == "__main__":
    unittest.main()
