"""Replay catalogued scenarios through the shared external-driver CLI."""
import sys

from HYC.HYC_External_Driver.cli import main

raise SystemExit(main(sys.argv[1:] or ["--list-cases"]))
