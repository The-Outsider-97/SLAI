"""``python ..\\tools\\package_app.py trace|list|build|smoke|android [--phone]`` from an application's folder. See packager/__init__.py."""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])          # the SLAI folder, in place of this one (whose config.py and others would shadow an application's)
from applications.tools.packager.cli import main                # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
