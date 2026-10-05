"""Which yosys / abc spire runs out of process — the single switch point for every launch option.

Both come from the pinned ``pyosys`` wheel, so a plain pip install, the dev container and CI all run the
identical tool builds: yosys as pyosys in a child interpreter, abc as the ``yosys-abc`` executable the wheel
ships inside its package directory (not on PATH). Users: the design-DB gate (``design_db._yosys.run_yosys``,
CEC in ``design_db.verify``) and ``optimize.abc_optimize``. Everything else in spire runs pyosys in-process.

The old way used the system binaries on PATH (``/usr/local/bin`` in the dev container); it is kept commented
out in both functions — switching back means editing only these two functions.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Optional

#: the pyosys child: run each command on the (fresh) global design; log_error exits the child.
_PYOSYS_CHILD = (
    "import sys\n"
    "from pyosys import libyosys as ys\n"
    "for cmd in sys.argv[1:]:\n"
    "    ys.run_pass(cmd)\n"
)


def _pyosys_dirs() -> List[str]:
    spec = importlib.util.find_spec("pyosys")
    return list(spec.submodule_search_locations or []) if spec is not None else []


def find_yosys_abc() -> Optional[str]:
    """Path of the ``yosys-abc`` bundled in the pyosys wheel; None if the wheel is missing or ships none."""
    for d in _pyosys_dirs():
        p = Path(d) / "yosys-abc"
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None
    # Old way: the system yosys-abc on PATH (/usr/local/bin in the dev container). To switch back, replace
    # the body above with (needs `import shutil`):
    # return shutil.which("yosys-abc")


def yosys_argv(cmds: List[str]) -> Optional[List[str]]:
    """argv that runs a yosys command list out of process: pyosys in a child interpreter (crash-isolated,
    a ``log_error`` only kills the child). None if pyosys is not installed."""
    if not _pyosys_dirs():
        return None
    return [sys.executable, "-c", _PYOSYS_CHILD, *cmds]
    # Old way: the system yosys binary on PATH (/usr/local/bin in the dev container) when present. To switch
    # back, put this first in the body above (needs `import shutil`):
    # if shutil.which("yosys") is not None:
    #     return ["yosys", "-q", "-p", "; ".join(cmds)]
