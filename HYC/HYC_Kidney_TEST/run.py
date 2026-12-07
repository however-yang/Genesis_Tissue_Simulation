"""Run this file in VS Code to start the fixed-camera kidney test."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HYC.HYC_Kidney_TEST.scenario import main


if __name__ == "__main__":
    raise SystemExit(main())
