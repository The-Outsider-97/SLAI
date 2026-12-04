"""Starting the atlas: what ``--check`` reports. The generic checks, the client build and the build record live in ``applications.tools.startup``; this
module only says which of them the atlas needs."""
from __future__ import annotations

from pathlib import Path

from ..tools import startup as T
from ..tools.startup import Finding, blocking, build_client, check_client, render      # noqa: F401  (re-exported for __main__)
from .slai_bridge import HUB

TITLE = "Shadow Sovereignty"
HERE = Path(__file__).resolve().parent
REQUIRED = (
    ("numpy", "numpy", "1.24", "ownership of the 2028 × 1014 cells and every geometry operation"),
    ("Pillow", "PIL", "10.0", "reading the id rasters of the map"),
    ("PyYAML", "yaml", "6.0", "SLAI's configuration repository"),
)
DATA_FILES = ("geography.json", "hydrology.json", "ids-regions.png", "ids-islands.png", "ids-continents.png")


def check_data(data_dir: Path) -> Finding:
    missing = [n for n in DATA_FILES if not (data_dir / n).is_file()]
    if missing:
        return Finding("Map data", "error", f"{', '.join(missing)} missing from {data_dir}",
                       "Restore the data folder of the application, or rebuild it with tools/prepare_assets.py.")
    return Finding("Map data", "ok", str(data_dir))


def check_environment(root: Path | None, client_dir: Path, data_dir: Path | None = None, *, app_dir: Path = HERE) -> list[Finding]:
    """Everything the atlas needs. The Spatial Agent is *required*: the atlas has no substitute for it, so without it the atlas does not start."""
    found = [T.check_python(root, TITLE), T.check_environment_marker(root, TITLE), T.check_slai(root, TITLE, required=True)]
    found += [T.check_dependency(r, TITLE, required=True) for r in REQUIRED]
    found.append(check_data(data_dir or app_dir / "data"))
    found += T.check_agents(HUB, ["spatial"], required=["spatial"])
    found.append(check_client(app_dir, client_dir))
    return found
