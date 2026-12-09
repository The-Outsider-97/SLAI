"""Start the Communication Center from anywhere (same as ``python -m applications.communication_center`` from the SLAI folder)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the SLAI folder, so that ``applications`` and ``src`` import

if __name__ == "__main__":
    from applications.communication_center.app import main
    raise SystemExit(main())
