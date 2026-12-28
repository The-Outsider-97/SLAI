"""The desktop program's shared parts: the protocol lines, running an application inside the SLAI checkout's own Python (no quiet fallback), the
port fallback and the watch on the window."""
from __future__ import annotations

import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from .. import desktop
from ..desktop import Linked, LinkedError, announce_error, announce_ready, find_linked, prefix, run_linked, watch_parent
from ..server import launch

APP = Linked(slug="demo_app", title="Demo App", module="applications.demo_app", needs="json", requirements="applications/demo_app/requirements.txt")


def make_checkout(tmp: Path, main: str, with_venv: bool = True) -> Path:
    root = tmp / "SLAI"
    (root / "src" / "utils").mkdir(parents=True)
    (root / "src" / "utils" / "sldc.py").write_text("")
    pkg = root / "applications" / "demo_app"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(main)
    if with_venv:
        (root / "venv" / "bin").mkdir(parents=True)
        (root / "venv" / "bin" / "python").symlink_to(sys.executable)
        (root / "venv" / "Scripts").mkdir()
        (root / "venv" / "Scripts" / "python.exe").symlink_to(sys.executable)
    return root


class Protocol(unittest.TestCase):
    def test_protocol(self):
        with self.subTest("prefix is the upper case slug"):
            self.assertEqual(prefix("shadow_sovereignty"), "SHADOW_SOVEREIGNTY")
            self.assertEqual(prefix("my-app"), "MY_APP")
        with self.subTest("ready line is one line of json"):
            out = io.StringIO()
            with redirect_stdout(out):
                announce_ready("demo_app", port=1234, token="t", url="http://127.0.0.1:1234/?token=t", version="1.0")
            head, _, body = out.getvalue().strip().partition(" ")
            self.assertEqual(head, "DEMO_APP_READY")
            self.assertEqual(json.loads(body), {"port": 1234, "token": "t", "url": "http://127.0.0.1:1234/?token=t", "version": "1.0"})
        with self.subTest("error line is folded into one line"):
            out = io.StringIO()
            with redirect_stdout(out):
                announce_error("demo_app", "first\n  second   third")
            self.assertEqual(out.getvalue(), "DEMO_APP_ERROR first second third\n")


@unittest.skipIf(os.name == "nt", "builds a POSIX-style test checkout")
class LinkedLaunch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / "install"
        self.base.mkdir()
        self.env = dict(os.environ, XDG_DATA_HOME=self.tmp.name)
        self.env.pop("SLAI_ROOT", None)

    def point_at(self, root: Path) -> None:
        (self.base / desktop.NOTE).write_text(str(root))

    def test_no_note_and_no_variable_is_a_clear_error(self):
        with self.assertRaises(LinkedError) as cm:
            find_linked(APP, self.base, {})
        self.assertIn("could not find your SLAI folder", str(cm.exception))

    def test_a_moved_checkout_is_a_clear_error(self):
        (self.base / desktop.NOTE).write_text(str(Path(self.tmp.name) / "gone"))
        with self.assertRaises(LinkedError):
            find_linked(APP, self.base, {})

    def test_a_checkout_without_the_application_says_so(self):
        root = make_checkout(Path(self.tmp.name), "")
        (root / "applications" / "demo_app" / "__main__.py").unlink()
        self.point_at(root)
        with self.assertRaises(LinkedError) as cm:
            find_linked(APP, self.base, {})
        self.assertIn("Demo App's code was not found", str(cm.exception))

    def test_a_checkout_without_its_python_environment_says_so(self):
        self.point_at(make_checkout(Path(self.tmp.name), "", with_venv=False))
        with self.assertRaises(LinkedError) as cm:
            find_linked(APP, self.base, {})
        self.assertIn("venv", str(cm.exception))

    def test_a_missing_package_names_the_requirements_file(self):
        self.point_at(make_checkout(Path(self.tmp.name), ""))
        needy = Linked(slug="demo_app", title="Demo App", module="applications.demo_app", needs="a_package_that_does_not_exist_1",
                       requirements="applications/demo_app/requirements.txt")
        with self.assertRaises(LinkedError) as cm:
            find_linked(needy, self.base, {})
        self.assertIn("applications/demo_app/requirements.txt", str(cm.exception))

    def test_runs_the_application_in_the_checkout_and_passes_the_ready_line_on(self):
        root = make_checkout(Path(self.tmp.name), 'import os, sys\nprint("DEMO_APP_READY " + os.environ["SLAI_ROOT"] + " " + " ".join(sys.argv[1:]), flush=True)\n')
        self.point_at(root)
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_linked(APP, ["--no-browser", "--ready-line"], self.base, self.env)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), f"DEMO_APP_READY {root.resolve()} --no-browser --ready-line")

    def test_the_environment_variable_wins_over_the_note(self):
        root = make_checkout(Path(self.tmp.name), "")
        self.assertEqual(find_linked(APP, self.base, dict(self.env, SLAI_ROOT=str(root)))[1], root.resolve())

    def test_a_crash_before_ready_is_an_error_not_a_silent_switch(self):
        self.point_at(make_checkout(Path(self.tmp.name), "import sys\nsys.exit(3)\n"))
        with self.assertRaises(LinkedError) as cm, redirect_stdout(io.StringIO()):
            run_linked(APP, [], self.base, self.env)
        self.assertIn("exit code 3", str(cm.exception))

    def test_an_error_line_from_the_application_is_passed_on_and_is_not_a_launcher_error(self):
        self.point_at(make_checkout(Path(self.tmp.name), 'import sys\nprint("DEMO_APP_ERROR the agent is missing", flush=True)\nsys.exit(1)\n'))
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_linked(APP, [], self.base, self.env)
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue().strip(), "DEMO_APP_ERROR the agent is missing")

    def test_what_the_application_prints_on_stderr_is_kept_in_the_log(self):
        self.point_at(make_checkout(Path(self.tmp.name), 'import sys\nprint("boom details", file=sys.stderr)\nsys.exit(4)\n'))
        with self.assertRaises(LinkedError), redirect_stdout(io.StringIO()):
            run_linked(APP, [], self.base, self.env)
        self.assertIn("boom details", desktop.log_path(APP, self.env).read_text(encoding="utf-8"))


class PortFallback(unittest.TestCase):
    def test_a_taken_port_is_replaced_only_when_asked(self):
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        self.addCleanup(busy.close)

        def make(p):
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", port if p is None else p))
            except OSError:
                s.close()
                raise
            return s

        with self.assertRaises(OSError):
            launch.listen(make, port, fallback=False)
        s = launch.listen(make, port, fallback=True)
        self.addCleanup(s.close)
        self.assertNotEqual(s.getsockname()[1], port)

    def test_options_are_off_by_default(self):
        import argparse
        p = argparse.ArgumentParser()
        launch.add_server_arguments(p, title="Demo", default_port=1)
        a = p.parse_args([])
        self.assertFalse(a.port_fallback or a.ready_line or a.exit_on_stdin_close)
        a = p.parse_args(["--port-fallback", "--ready-line", "--exit-on-stdin-close"])
        self.assertTrue(a.port_fallback and a.ready_line and a.exit_on_stdin_close)


@unittest.skipIf(os.name == "nt", "the POSIX branch of the watch")
class ParentWatch(unittest.TestCase):
    def test_calls_back_when_the_parent_changes(self):
        fired = threading.Event()
        real = os.getppid
        calls = {"n": 0}

        def fake():
            calls["n"] += 1
            return real() if calls["n"] < 3 else real() + 1
        os.getppid = fake
        try:
            watch_parent(fired.set, title="Demo", poll_seconds=0.01)
            self.assertTrue(fired.wait(3))
        finally:
            os.getppid = real


class Serve(unittest.TestCase):
    def test_serve_prints_the_ready_line_when_asked(self):
        class Server:
            port = 4321

            def serve_forever(self, poll_interval=0.25):
                return None

            def server_close(self):
                pass

            def shutdown(self):
                pass

        out = io.StringIO()
        with redirect_stdout(out):
            launch.serve(Server(), title="Demo", version="9", url="http://127.0.0.1:4321/?token=x", open_browser=False, slug="demo_app", token="x", ready_line=True)
        lines = [l for l in out.getvalue().splitlines() if l.startswith("DEMO_APP_READY")]
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0].split(" ", 1)[1])["port"], 4321)

    def test_serve_prints_no_ready_line_by_default(self):
        class Server:
            port = 1

            def serve_forever(self, poll_interval=0.25):
                return None

            def server_close(self):
                pass

        out = io.StringIO()
        with redirect_stdout(out):
            launch.serve(Server(), title="Demo", version="9", url="u", open_browser=False, slug="demo_app")
        self.assertNotIn("_READY", out.getvalue())


if __name__ == "__main__":
    unittest.main()
