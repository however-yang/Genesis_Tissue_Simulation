"""Run this file in VS Code, or use python -m HYC.HYC_External_Driver."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HYC.HYC_External_Driver.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
