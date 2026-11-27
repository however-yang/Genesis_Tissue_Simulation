"""Compatibility launcher for the relocated HYC project."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from HYC.HYC_Kidney_TEST.scenario import main
if __name__ == '__main__':
    raise SystemExit(main())
