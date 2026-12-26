"""Published OptiLean designs. Bypass the old to_netlist() CLI entry points."""
from pathlib import Path
from runpy import run_path

UPSTREAM = Path(__file__).resolve().parent / "upstream"
PROOF = UPSTREAM / "contracts/c3_router/lean"
Core = run_path(str(UPSTREAM / "results/c1/lean/designs/63b6b55d79/design.py"))["AccelGolden"]
Router = run_path(str(UPSTREAM / "contracts/src/router/router.py"))["RouterGolden"]
