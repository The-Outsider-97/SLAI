"""Add an application's Python service (Chaquopy) to the Android project that ``tauri android init`` generated.

Safe to run again: it refreshes the copied files and changes each Gradle or manifest line only once. If a generated file does not look the way this
expects (a newer Tauri template), it stops and says which edit to make instead of guessing.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .core import App, PackagingError
from .stage import stage

HERE = Path(__file__).resolve().parent
CHAQUOPY = "17.2.0"              # supports Android Gradle plugin 9.5, which Tauri CLI 2.13 generates
PYTHON = "3.13"                  # the build computer needs a Python of the same version
BEGIN, END = "// ---- SLAI application (added by applications/tools/packager/android.py) ----", "// ---- end of SLAI application ----"
OLD_BLOCK = re.compile(r"// ---- \w+ \(added by src-tauri/mobile/patch_android\.py\) ----.*?// ---- end of \w+ ----\n?", re.S)


def read(path: Path) -> str:
    if not path.is_file():
        raise PackagingError(f"{path} not found. Run 'npm run tauri -- android init' first.")
    return path.read_text(encoding="utf-8")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def requirements(app: App) -> list[str]:
    lines = (app.folder / "packaging" / "requirements-android.txt").read_text(encoding="utf-8").splitlines()
    return [text for text in (line.split("#")[0].strip() for line in lines) if text]


def gradle_block(app: App) -> str:
    installs = "".join(f'            install("{name}")\n' for name in requirements(app))
    return f'''{BEGIN}
chaquopy {{
    defaultConfig {{
        version = "{PYTHON}"
        pip {{
{installs}        }}
    }}
}}

// Python {PYTHON} exists for 64-bit processors only, so the 32-bit variants Tauri's template defines are switched off.
androidComponents {{
    beforeVariants {{ variant ->
        if (variant.productFlavors.any {{ it.second == "arm" || it.second == "x86" }}) variant.enable = false
    }}
}}
{END}
'''


def patch_manifest(manifest: Path) -> None:
    text = read(manifest)
    wanted = {"android:networkSecurityConfig": "@xml/network_security_config",      # plain HTTP to 127.0.0.1 only
              "android:allowBackup": "false"}                                        # documents stay on this phone
    for name, value in wanted.items():
        if name in text:
            continue
        new = text.replace("<application", f'<application\n        {name}="{value}"', 1)
        if new == text:
            raise PackagingError(f'no <application> tag in AndroidManifest.xml. Add {name}="{value}" to it.')
        text = new
    write(manifest, text)


def patch_gradle(app: App, android: Path) -> None:
    root = android / "build.gradle.kts"
    text = read(root)
    classpath = f'classpath("com.chaquo.python:gradle:{CHAQUOPY}")'
    if "com.chaquo.python:gradle" in text:
        text = re.sub(r'classpath\("com\.chaquo\.python:gradle:[^"]+"\)', classpath, text)
    else:
        text, found = re.subn(r"(buildscript\s*\{.*?dependencies\s*\{)", lambda m: f"{m.group(1)}\n        {classpath}", text, count=1, flags=re.S)
        if not found:
            raise PackagingError(f"could not edit build.gradle.kts. Add {classpath} to its buildscript dependencies.")
    write(root, text)

    gradle = android / "app" / "build.gradle.kts"
    text = read(gradle)
    if 'id("com.chaquo.python")' not in text:
        text, found = re.subn(r'(id\("com\.android\.application"\)[^\n]*)', r'\1\n    id("com.chaquo.python")', text, count=1)      # after the Android plugin
        if not found:
            raise PackagingError('could not edit app/build.gradle.kts. Add id("com.chaquo.python") to its plugins block.')
    text = OLD_BLOCK.sub("", text)
    text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", "", text, flags=re.S)
    if "chaquopy {" in text:
        raise PackagingError("app/build.gradle.kts still has an older Python block. Delete the folder src-tauri/gen/android and run the build again.")
    write(gradle, text.rstrip() + "\n\n" + gradle_block(app))

    properties = android / "gradle.properties"                 # the CPU types when Gradle is run without Tauri's command line, which passes its own
    text = read(properties)
    for line in ("abiList=arm64-v8a,x86_64", "archList=arm64,x86_64", "targetList=aarch64,x86_64"):
        if not re.search(rf"^{line.split('=')[0]}=", text, flags=re.M):
            text = text.rstrip("\n") + f"\n{line}\n"
    write(properties, text)


def host_source(app: App, name: str) -> str:
    colors = app.phone.get("colors", {})
    text = (HERE / "android" / name).read_text(encoding="utf-8")
    for mark, value in {"__ID__": app.phone["id"], "__SLUG__": app.slug, "__TITLE__": app.title, "__PORT__": str(app.port),
                        "__DARK__": colors.get("dark", "#1d2026"), "__LIGHT__": colors.get("light", "#e8ebf1")}.items():
        text = text.replace(mark, value)
    return text


def patch(app: App, android: Path | None = None) -> int:
    android = android or app.folder / "src-tauri" / "gen" / "android"
    if not app.phone:
        raise PackagingError(f"{app.title} is not made for phones (app.json has no 'phone' part).")
    namespace = re.search(r'namespace\s*=\s*"([^"]+)"', read(android / "app" / "build.gradle.kts"))
    if not namespace or namespace.group(1) != app.phone["id"]:
        raise PackagingError(f"the Android package must be {app.phone['id']} (the identifier in tauri.conf.json); the host files use it.")
    main = android / "app" / "src" / "main"
    for path in (main.rglob("*") if main.is_dir() else ()):     # copies keep a source file's read-only mark, and Windows then refuses to replace them
        if path.is_file():
            path.chmod(0o644)
    for old in ("assets", "python"):                            # this packager's own output, and what earlier versions of it left there
        shutil.rmtree(main / old, ignore_errors=True)
    count = stage(app, main / "assets")
    (main / "python").mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "entry.py", main / "python" / "slai_boot.py")
    for name in ("EngineHost.kt", "MainActivity.kt"):
        write(main / "java" / Path(*app.phone["id"].split(".")) / name, host_source(app, name))
    write(main / "res" / "xml" / "network_security_config.xml", (HERE / "android" / "network_security_config.xml").read_text(encoding="utf-8"))
    icons = app.folder / "src-tauri" / "mobile" / "android" / "res"
    if icons.is_dir():
        shutil.copytree(icons, main / "res", dirs_exist_ok=True)
    patch_manifest(main / "AndroidManifest.xml")
    patch_gradle(app, android)
    return count
