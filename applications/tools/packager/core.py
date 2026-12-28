"""What an application packages: its description, its file lists and the checks that keep the two honest."""
from __future__ import annotations

import ast
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

SLAI = Path(__file__).resolve().parents[3]
TOOLS = "applications/tools/"
SLAI_TOPS = ("src", "logs", "checkpointing", "modules")
RECORD = "packaged-app.json"                 # carried in the package: the start-up and the application read it


class PackagingError(RuntimeError):
    pass


@dataclass
class App:
    """``packaging/app.json``. Paths are relative to the application's folder unless noted."""

    folder: Path
    slug: str                                # upper-cased it is the prefix of the start-up lines (SREADER_READY ...)
    title: str
    port: int
    module: str                              # what `python -m` starts; its `main(argv)` is the engine
    code: list[str]                          # globs: the application's own Python files
    data_dir: str                            # "module:function" giving the person's data folder
    mount: str = ""                          # where the application's folder sits inside the package ("" = at the top)
    leave_out: list[str] = field(default_factory=list)            # globs: own files that are not packaged at all
    phone_only: list[str] = field(default_factory=list)
    desktop_only: list[str] = field(default_factory=list)
    data: list[str] = field(default_factory=list)                 # globs: own data files read at run time
    client: str = "dist"
    shared: list[str] = field(default_factory=list)               # SLAI-relative files the application imports from applications/
    always: list[str] = field(default_factory=list)               # globs, SLAI-relative: parts a person's file can call on that no exercise covers fully
    web: list[str] = field(default_factory=list)                  # SLAI-relative files the page itself asks for (shared stylesheets)
    source_from: list[str] = field(default_factory=list)          # SLAI-relative folders loaded by file path: carried as source
    packages: list[str] = field(default_factory=list)             # third-party import names on Windows; anything else is kept out
    plain_packages: dict[str, list[str]] = field(default_factory=dict)   # name -> folders left out: carried as ordinary, replaceable files (LGPL packages)
    collect_data: list[str] = field(default_factory=list)
    package_parts_left_out: list[str] = field(default_factory=list)   # large parts of those packages that nothing here loads
    never_reached: list[str] = field(default_factory=list)        # local modules named in the code that no feature gets to
    start_args: list[str] = field(default_factory=list)           # {bundle}, {client} and {data} are filled in
    smoke_args: list[str] = field(default_factory=list)           # {work} is filled in
    agents_left_out: dict[str, str] = field(default_factory=dict)  # role -> why, shown by the application
    agents: list[str] = field(default_factory=list)               # the SLAI agents the package is meant to run
    phone: dict = field(default_factory=dict)                     # {"id": Android package, "start": "module:function", "colors": {...}}

    @classmethod
    def load(cls, folder: Path) -> "App":
        folder = Path(folder).resolve()
        path = folder / "packaging" / "app.json"
        if not path.is_file():
            raise PackagingError(f"{path} was not found. Run this from an application's folder, or pass --app.")
        raw = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
        return cls(folder=folder, **raw)

    # ------------------------------------------------------------------ names
    @property
    def engine(self) -> str:
        return f"{self.slug}-engine"

    @property
    def prefix(self) -> str:
        return self.slug.upper()

    def inside(self, rel: str) -> str:
        """The place of one of the application's own files inside the package."""
        return f"{self.mount}/{rel}" if self.mount else rel

    def source(self, path: str) -> Path:
        """Where a packaged file comes from."""
        if self.mount:
            return self.folder / path[len(self.mount) + 1:] if path.startswith(self.mount + "/") else SLAI / path
        own = self.folder / path
        return own if path.split("/")[0] in self._own_tops() and own.exists() else SLAI / path

    def _own_tops(self) -> set[str]:
        return {pattern.split("/")[0] for pattern in (*self.code, *self.data, self.client)}

    @property
    def local_tops(self) -> set[str]:
        tops = {*SLAI_TOPS, "applications"}
        if not self.mount:
            tops |= {top for top in self._own_tops() if (self.folder / top / "__init__.py").is_file()}
        return tops

    def list_path(self, phone: bool) -> Path:
        return self.folder / "packaging" / ("slai-files-android.txt" if phone else "slai-files.txt")

    def dist(self) -> Path:
        return self.folder / self.client

    # ------------------------------------------------------------------ files
    def _glob(self, patterns: list[str]) -> set[str]:
        return {p.relative_to(self.folder).as_posix() for pattern in patterns for p in self.folder.glob(pattern) if p.is_file() and "__pycache__" not in p.parts}

    def own_code(self, phone: bool) -> tuple[str, ...]:
        skip = self._glob([*self.leave_out, *(self.desktop_only if phone else self.phone_only)])
        return tuple(sorted(self.inside(rel) for rel in self._glob(self.code) - skip))

    def files(self, phone: bool) -> "FileList":
        path = self.list_path(phone)
        if not path.is_file():
            raise PackagingError(f"{path.name} is missing. Run: package_app.py trace{' --phone' if phone else ''}")
        listed = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))
        own = tuple(self.shared) + self.own_code(phone)
        carried = tuple(p for p in listed if p.startswith(tuple(self.source_from))) if self.source_from else ()
        slai_code = tuple(p for p in listed if p.endswith(".py") and p not in own and p not in carried)
        slai_data = tuple(p for p in listed if not p.endswith(".py") and p not in carried)
        return FileList(self, phone, own, slai_code, slai_data, carried)

    def record(self, phone: bool) -> bytes:
        """What the package says about itself."""
        body = {"slug": self.slug, "title": self.title, "module": self.module, "dataDir": self.data_dir, "startArgs": self.start_args, "client": self.inside(self.client),
                "agents": self.agents, "agentsLeftOut": self.agents_left_out, "platform": "android" if phone else "windows"}
        if phone:
            body["phoneStart"] = self.phone["start"]
        return (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()


@dataclass
class FileList:
    app: App
    phone: bool
    own: tuple[str, ...]
    slai_code: tuple[str, ...]
    slai_data: tuple[str, ...]
    carried: tuple[str, ...]                 # source files loaded by path

    @property
    def code(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.own + self.slai_code))

    @property
    def modules(self) -> frozenset[str]:
        return frozenset(module_name(path) for path in self.code)

    def data(self) -> dict[str, Path]:
        """``{path inside the package: source}`` for everything that is not frozen code."""
        app = self.app
        dist = app.dist()
        if not (dist / "index.html").is_file():
            raise PackagingError("The web client is not built. Run 'npm install' and 'npm run build' in the application's folder first.")
        files = {app.inside(f"{app.client}/{p.relative_to(dist).as_posix()}"): p for p in sorted(dist.rglob("*"))
                 if p.is_file() and not p.name.endswith((".map", ".d.ts")) and p.name not in ("build.json", ".build-record.json")}
        files.update({app.inside(rel): app.folder / rel for rel in sorted(app._glob(app.data))})
        files.update({rel: SLAI / rel for rel in (*self.slai_data, *self.carried, *app.web)})
        missing = [str(source) for source in files.values() if not source.is_file()]
        if missing:
            raise PackagingError("Missing files:\n  " + "\n  ".join(missing))
        return files

    def third_party(self) -> set[str]:
        """Every third-party package named anywhere in the packaged code, needed or not."""
        names: set[str] = set()
        for path in (*self.code, *self.carried):
            for node in ast.walk(ast.parse(self.app.source(path).read_text(encoding="utf-8-sig"))):
                if isinstance(node, ast.Import):
                    names.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names.add(node.module.split(".")[0])
        return {n for n in names if n not in sys.stdlib_module_names and n not in self.app.local_tops}

    def standard_library(self, sources: list[Path]) -> set[str]:
        """The standard-library modules files carried as source import: PyInstaller cannot see into those, and a frozen Python has only what it saw."""
        found: set[str] = set()
        for source in sources:
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
                found.update(name for name in names if name.split(".")[0] in sys.stdlib_module_names and name != "collections.abc")
        return found

    # ------------------------------------------------------------------ the check
    def check(self) -> None:
        """Every import of a packaged file must be packaged too. The application's own files must have all of theirs; an SLAI file must have what
        it needs to load (what its functions import later is listed only if a feature gets there, which the trace records and the smoke test uses)."""
        app = self.app
        modules, carried = self.modules, frozenset(module_name(p) for p in self.carried)
        problems: list[str] = []
        for path in (*self.code, *self.carried):
            source = app.source(path)
            if not source.is_file():
                problems.append(f"{path} is listed but does not exist")
                continue
            loading_only = path in self.slai_code or path in self.carried or path in app.shared
            for name in sorted(local_imports(app, path, source.read_text(encoding="utf-8-sig"), loading_only=loading_only)):
                known = name in modules or name in carried or any(m.startswith(name + ".") for m in modules)          # or a folder without __init__.py
                if not known and not any(name == skip or name.startswith(skip + ".") for skip in app.never_reached):
                    problems.append(f"{path} imports {name}, which is not in the list")
        if problems:
            raise PackagingError("The file list no longer matches the code. If SLAI changed, run: package_app.py trace" + (" --phone" if self.phone else "")
                                 + "\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------------------------------------------- reading imports
def module_name(path: str) -> str:
    parts = path[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def has_exactly(folder: Path, name: str) -> bool:
    """Whether ``folder`` holds ``name`` in this exact spelling. Windows ignores case, Python imports do not: ``Router`` is not ``router.py``."""
    return folder.is_dir() and name in os.listdir(folder)


def loading_nodes(node: ast.AST):
    """The statements that run when a module is imported: not function bodies, guarded imports, type-only or ``__main__`` blocks."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try)):
            continue
        if isinstance(child, ast.If) and any(word in ast.dump(child.test) for word in ("TYPE_CHECKING", "__main__")):
            continue
        yield child
        yield from loading_nodes(child)


def local_imports(app: App, path: str, text: str, *, loading_only: bool = False) -> set[str]:
    """The SLAI and application modules ``path`` imports: anywhere in the file, or only those needed to import it."""
    module = module_name(path)
    package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
    tops = app.local_tops
    found: set[str] = set()

    def exists(name: str) -> bool:
        base = app.source(name.replace(".", "/") + "/__init__.py").parent if name else SLAI
        file = app.source(name.replace(".", "/") + ".py")
        return has_exactly(file.parent, file.name) or (has_exactly(base.parent, base.name) and (base / "__init__.py").is_file())

    tree = ast.parse(text)
    for node in (loading_nodes(tree) if loading_only else ast.walk(tree)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(parts + ([node.module] if node.module else []))
            if base:
                found.add(base)
                found.update(f"{base}.{alias.name}" for alias in node.names if base.split(".")[0] in tops and exists(f"{base}.{alias.name}"))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            if getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
                found.add(node.args[0].value)
    return {name for name in found if name.split(".")[0] in tops}
