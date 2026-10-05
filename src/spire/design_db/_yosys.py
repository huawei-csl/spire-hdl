"""Out-of-process yosys for the gate: pyosys in a child interpreter (see ``spire._eda_tools``).

The gate is fed arbitrary candidate input, so yosys must run **out of process**: a pyosys
``log_error`` (e.g. ``write_aiger`` on an unsupported construct) hard-exits its host process. The
command list runs through pyosys inside a **child interpreter**, so a yosys failure is a nonzero
returncode, never a dead host. Which yosys runs is decided in ``spire._eda_tools.yosys_argv``.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List

from spire._eda_tools import yosys_argv
from spire.design_db.store import DesignDBError


def run_yosys(cmds: List[str], cwd: Path, timeout_s: float) -> subprocess.CompletedProcess:
    """Run a yosys command list out of process; returns the completed process (rc + output).

    Raises ``DesignDBError`` if pyosys is not installed, and lets ``subprocess.TimeoutExpired``
    propagate (callers own the budget semantics).
    """
    argv = yosys_argv(cmds)
    if argv is None:
        raise DesignDBError("pyosys is not installed — insert/CEC unavailable")
    return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
