"""Start Aether from anywhere:  python applications/aether/run_aether.py  (same as  python -m applications.aether  from the SLAI folder)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the SLAI folder, so that ``applications`` can be imported

if __name__ == "__main__":
    from applications.aether.app import main
    raise SystemExit(main())
