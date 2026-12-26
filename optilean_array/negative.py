"""A swapped pair of X memory inputs must break the one-step refinement."""
from pathlib import Path
from subprocess import run

from spire.backends.lean import LeanExportOptions
from mesh import Mesh

ir = Mesh().to_ir()
regs = {s.name: s for s in ir._internals_of(("reg",))}
a, b = regs["xr_data_0_0"], regs["xr_data_1_0"]
a._driver, b._driver = b._driver, a._driver
source = ir.to_lean(options=LeanExportOptions(namespace="RTL", interface_module="MeshIO"))
parts = [source, *(Path(p).read_text() for p in ("Claim.lean", "build/Layout.lean", "Bridge.lean"))]
body = "\n".join(line for part in parts for line in part.splitlines() if not line.startswith("import "))
test = Path("build/Swapped.lean")
test.write_text("import ArrayInstance\nimport MeshIO\n" + body.replace("@[ext] structure", "structure") + "\n")
r = run(["lake", "env", "lean", str(test)], text=True, capture_output=True)
Path("build/swapped.log").write_text(r.stdout + r.stderr)
line = next(n for n, s in enumerate(test.read_text().splitlines(), 1) if "have h : s = { t with" in s)
errors = [s for s in r.stdout.splitlines() if ": error:" in s]
if r.returncode != 1 or len(errors) != 1 or f"{test}:{line}:" not in errors[0] or "Tactic `rfl` failed" not in errors[0]:
    raise SystemExit("Unexpected negative test outcome. See build/swapped.log")
print("PASS swapped memory responses rejected by advance_encode")
