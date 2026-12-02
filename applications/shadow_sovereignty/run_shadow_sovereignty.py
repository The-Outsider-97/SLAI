"""Start Shadow Sovereignty from anywhere:  python applications/shadow_sovereignty/run_shadow_sovereignty.py  (same as  python -m applications.shadow_sovereignty
from the SLAI folder)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the SLAI folder, so that ``applications`` can be imported

if __name__ == "__main__":
    from applications.shadow_sovereignty.app import main
    raise SystemExit(main())
