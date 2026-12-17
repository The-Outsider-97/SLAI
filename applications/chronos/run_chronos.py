"""Start Chronos from anywhere:  python applications/chronos/run_chronos.py  (same as  python -m applications.chronos  from the SLAI folder)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the SLAI folder, so that ``applications`` can be imported

if __name__ == "__main__":
    from applications.chronos.app import main
    raise SystemExit(main())
