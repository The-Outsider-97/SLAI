"""Every call site of a communication primitive is classified, and the denominators are explicit."""
import ast
import functools
import os
import unittest
from collections import Counter
from pathlib import Path

from src.communication.communication_paths import INVENTORY, PRIMITIVES

ROOT = Path(__file__).resolve().parent.parent
SKIP = ('/tests/', 'src/communication/')


@functools.lru_cache(maxsize=1)
def _sites():
    found = Counter()
    for top in ('src', 'applications'):
        for directory, folders, files in os.walk(ROOT / top):
            # A Python environment or a build inside an application's folder holds other people's code, not call sites of SLAI.
            folders[:] = [name for name in folders if name not in ('node_modules', 'dist', '__pycache__', '.git', 'site-packages', 'target')
                          and not os.path.isfile(os.path.join(directory, name, 'pyvenv.cfg'))]
            place = Path(directory).relative_to(ROOT).parts
            if place[0] == 'applications' and len(place) > 1 and place[1] != 'tools':          # what the packager made of an application: copies of SLAI and of libraries
                folders[:] = [name for name in folders if name not in ('build', 'src-tauri')]
            for name in files:
                if name.endswith('.py'):
                    _scan(Path(directory) / name, found)
    return found


def call_sites():
    return _sites()


def _scan(path, found):
    relative = path.relative_to(ROOT).as_posix()
    if any(part in '/' + relative for part in SKIP) or path.name.startswith('test_'):
        return
    try:
        tree = ast.parse(path.read_text(encoding='utf-8', errors='ignore'))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in PRIMITIVES:
            found[(relative, node.func.attr)] += 1


def checked_out(entry):
    """False for an application kept in its own repository (a submodule) that this checkout does not contain."""
    top, name = Path(entry.file).parts[:2]
    return top != 'applications' or any((ROOT / top / name).glob('*.py'))


HERE = [entry for entry in INVENTORY if checked_out(entry)]


class PathInventoryTests(unittest.TestCase):
    def test_every_call_site_of_a_primitive_is_classified(self):
        classified = {(entry.file, entry.primitive) for entry in INVENTORY}
        unclassified = sorted(set(call_sites()) - classified)
        self.assertEqual(unclassified, [], 'Classify new communication paths in communication_paths.INVENTORY '
                                           '(a message must use the protected contract)')

    def test_path_inventory(self):
        with self.subTest("the inventory names no path that no longer exists"):
            stale = sorted((entry.file, entry.primitive) for entry in HERE if (entry.file, entry.primitive) not in call_sites())
            self.assertEqual(stale, [])
        with self.subTest("a message path is never exempt"):
            for entry in INVENTORY:
                if entry.classification == 'message':
                    self.assertIn(entry.status, ('covered', 'designated'), entry)
                if entry.status in ('covered', 'designated', 'governed'):
                    self.assertTrue(entry.via, entry)
                if entry.status == 'exempt':
                    self.assertTrue(entry.why, entry)
        with self.subTest("the mechanisms named exist"):
            from src.communication import communication_integration
            for entry in INVENTORY:
                if entry.via in ('protect_message', 'capture_publication'):
                    self.assertTrue(callable(getattr(communication_integration, entry.via)), entry)

    def test_denominators(self):
        sites = call_sites()
        by_status = Counter(entry.status for entry in INVENTORY)
        self.assertEqual(sum(by_status.values()), len(INVENTORY))
        self.assertEqual(len(sites), len(HERE))
        print(f"\ncommunication paths: {len(INVENTORY)} classified of {len(sites)} call-site groups "
              f"({sum(sites.values())} calls); {dict(by_status)}")


if __name__ == '__main__':
    unittest.main()
