"""Strict verification of a submitted proof.

Build two independent projects. The challenge contains only frozen files, the
generated circuit and a placeholder for the expected theorem. CheckExport.lean
compares the exports and rechecks SAT certificates. The Lean kernel must also
accept the solution export. Neither process imports the submitted module.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Sequence

from spire.design_db.store import DesignDBError

CHECKER = Path(__file__).with_name("CheckExport.lean")
CHALLENGE_PREFIX = "Ch_"           # the challenge module of proof module P is Ch_P

STD_AXIOMS = ("propext", "Quot.sound", "Classical.choice")
# The constants the kernel treats specially; `lake comparator` passes the same list (Lake/CLI/Check.lean).
PRIMITIVES = ("Quot", "Quot.mk", "Quot.lift", "Quot.ind", "Nat.add", "Nat.sub", "Nat.mul", "Nat.pow", "Nat.gcd",
              "Nat.div", "Nat.mod", "Nat.beq", "Nat.ble", "Nat.land", "Nat.lor", "Nat.xor", "Nat.shiftLeft",
              "Nat.shiftRight", "String.ofList", "Char.ofNat", "List", "eagerReduce", "Nat", "String", "String.mk",
              "Char", "optParam", "autoParam", "semiOutParam", "outParam")
# The checker `bv_decide` trusts. Exported from the challenge, so the checker evaluates certificates with the
# toolchain's definition and not with one the proof brought along.
CERT_CHECKER = "Std.Tactic.BVDecide.Reflect.verifyBVExpr"

_AXIOMS = re.compile(r"^AXIOMS ?(.*)$", re.M)


class CheckError(DesignDBError):
    """The checker did not accept. `kind` is 'build' (the proof does not compile) or 'reject' (it compiles but the
    checker or the kernel replay refuses it); `kind` 'setup' means the checker itself could not run."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def find_bwrap() -> str:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise CheckError("setup", "`bwrap` (bubblewrap) is not on PATH: the hardened Lean gate builds and exports "
                                  "the proof in a sandbox, as `lake comparator` does. Install bubblewrap.")
    return bwrap


def sysroot(project: Path) -> Path:
    """The toolchain folder of `project` (elan reads its `lean-toolchain`); the sandbox gets no elan."""
    try:
        out = subprocess.run(["lean", "--print-prefix"], cwd=str(project), capture_output=True, text=True,
                             timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError("setup", f"cannot ask lean for its toolchain folder: {exc}") from None
    if out.returncode != 0 or not out.stdout.strip():
        raise CheckError("setup", f"cannot ask lean for its toolchain folder:\n{out.stdout}{out.stderr}")
    return Path(out.stdout.strip())


def require_sandbox() -> None:
    """Fail before starting an agent if host isolation is unavailable."""
    proc = subprocess.run([find_bwrap(), "--ro-bind", "/", "/", "--unshare-all", "--", "/bin/true"],
                          capture_output=True, text=True, timeout=30)
    if proc.returncode:
        raise CheckError("setup", f"Bubblewrap cannot start: {proc.stderr.strip()}")


def _command(project: Path, root: Path, args: list, *, sandbox: bool, build=False, env=None) -> list:
    """Run the same toolchain in both modes. Only the build may write to .lake."""
    cmd = [str(root / "bin" / args[0]), *args[1:]]
    if not sandbox:
        return ["env", *(f"{k}={v}" for k, v in (env or {}).items()), *cmd]
    lake = str(project / ".lake")
    variables = {"PATH": f"{root}/bin:/usr/bin:/bin", "LEAN_ABORT_ON_PANIC": "1", "HOME": "/tmp/home", **(env or {})}
    return [find_bwrap(), "--ro-bind", "/", "/", "--tmpfs", "/home", "--tmpfs", "/root",
            "--tmpfs", "/tmp", "--dir", "/tmp/home", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/run", "--tmpfs", "/var", "--clearenv",
            "--ro-bind", str(project), str(project), "--ro-bind", str(root), str(root),
            "--bind" if build else "--ro-bind", lake, lake,
            *(arg for k, v in variables.items() for arg in ("--setenv", k, v)),
            "--unshare-all", "--die-with-parent", "--new-session", "--chdir", str(project), "--", *cmd]


def prepare_project(project: Path, *, timeout: float = 300.0) -> None:
    """`lake update`, outside the sandbox: it writes `lake-manifest.json`, which a build needs and cannot write
    itself with the project read-only. It reads the lakefile, which the gate wrote, and no module of the project,
    so no code under test runs here. Offline: the gate's projects have no dependencies."""
    project = Path(project).resolve()
    if (project / "lake-manifest.json").exists():
        return
    try:
        proc = subprocess.run(["lake", "update"], cwd=str(project), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError("setup", f"`lake update` in {project} failed: {exc}") from None
    if proc.returncode != 0 or not (project / "lake-manifest.json").exists():
        raise CheckError("setup", f"`lake update` in {project} wrote no manifest:\n{proc.stdout}{proc.stderr}")


def sandboxed_lake(project: Path, *args: str, timeout: float) -> subprocess.CompletedProcess:
    """Used for library modules and for basic verification of untrusted submissions."""
    project = Path(project).resolve()
    prepare_project(project)
    cmd = _command(project, sysroot(project), ["lake", *args], sandbox=True, build=args[0] == "build")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _build_export(project: Path, module: str, decls: Sequence[str], out: Path, root: Path, *,
                  sandbox: bool, build_budget_s: float, timeout: float) -> str:
    prepare_project(project)
    (project / ".lake").mkdir(parents=True, exist_ok=True)
    cmd = _command(project, root, ["lake", "build", module], sandbox=sandbox, build=True)
    try:
        proc = subprocess.run(cmd, cwd=project, capture_output=True, text=True, timeout=build_budget_s)
    except subprocess.TimeoutExpired:
        raise CheckError("build", f"lake build exceeded {build_budget_s:g} s") from None
    log = proc.stdout + proc.stderr
    if proc.returncode:
        kind = "setup" if proc.stderr.startswith("bwrap:") else "build"
        raise CheckError(kind, f"lake build failed (exit {proc.returncode}):\n{log}")
    lean_path = f"{project}/.lake/build/lib/lean:{root}/lib/lean"
    cmd = _command(project, root, ["leanexport", module, "--", *decls], sandbox=sandbox,
                   env={"LEAN_PATH": lean_path})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        try:
            proc = subprocess.run(cmd, cwd=project, stdout=fh, stderr=subprocess.PIPE, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise CheckError("setup", f"leanexport of {module} exceeded {timeout:g} s") from None
    if proc.returncode != 0:
        raise CheckError("setup", f"leanexport of {module} failed (exit {proc.returncode}):\n{proc.stderr}")
    return log


@dataclass(frozen=True)
class LeanBuild:
    """The part of verification allowed to execute submitted Lean code.

    A caller can run this in a separate environment with just the solution
    project. A strict_proof build exports declarations for the judge to verify.
    """
    kind: Literal["strict_proof", "basic_proof", "library_module"]
    module: str
    budget_s: float
    theorem: str = ""
    statement: str = ""
    timeout: float = 1800.0

    def run(self, project: Path, export: Optional[Path] = None, *, sandbox: BuildSandbox = False) -> dict:
        if callable(sandbox):
            return sandbox(self, project, export)

        from spire.design_db.verify import ProofFailed, ProofRejected, SpecRejected
        from spire.design_db.verify_lean import _build, _check

        if self.kind == "strict_proof":
            if export is None:
                raise CheckError("setup", "missing export destination")
            log = _build_export(project, self.module, [self.theorem, *STD_AXIOMS, *PRIMITIVES],
                                export, sysroot(project), sandbox=sandbox,
                                build_budget_s=self.budget_s, timeout=self.timeout)
            return {"log": log}
        if self.kind == "library_module":
            log = _build(project, self.module, self.budget_s, SpecRejected,
                         f"module {self.module}: does not build", sandbox=sandbox)
            return {"log": log}
        if self.kind != "basic_proof":
            raise CheckError("setup", f"unknown Lean build {self.kind!r}")
        log = _build(project, self.module, self.budget_s, ProofFailed, "proof does not check", sandbox=sandbox)
        axioms = _check(project, self.module, self.theorem, self.statement, ProofRejected, sandbox=sandbox)
        return {"log": log, "axioms": axioms}


# True selects Bubblewrap. An external runner supplies its own isolation.
BuildSandbox = bool | Callable[[LeanBuild, Path, Optional[Path]], dict]


def challenge_lean(theorem: str, statement: str, circuit_module: str) -> str:
    """The challenge: the statement with a placeholder proof, from the gate's own text. It imports the certificate
    checker so the checker can evaluate certificates with the toolchain's definition."""
    return (f"-- Written by the gate: the statement one candidate must prove, with no proof.\n"
            f"import Std.Tactic.BVDecide\nimport Spec\nimport {circuit_module}\n"
            f"theorem {theorem} : {statement} := sorry\n")


def check_proof(*, solution: Path, solution_module: str, theorem: str, statement: str, circuit_module: str,
                challenge_files: Dict[str, str], workdir: Path, build_budget_s: float,
                sandbox: BuildSandbox = True, check_budget_s: float = 1800.0, toolchain: Optional[str] = None) -> Dict[str, Any]:
    """Check the proof in `solution` (a Lake project the caller wrote, with the proof module in it).

    `challenge_files`: the trusted .lean files of the challenge project (the slot's frozen files and the generated
    circuit module); the challenge module itself is written here. Returns `{"axioms": {theorem: [...]}, "log"}`;
    raises CheckError.
    """
    from spire.design_db.lean.bridge import write_lean_project
    solution, workdir = Path(solution).resolve(), Path(workdir).resolve()
    challenge = workdir / "challenge"
    challenge_module = CHALLENGE_PREFIX + solution_module
    files = {**challenge_files,
             f"{challenge_module}.lean": challenge_lean(theorem, statement, circuit_module)}
    challenge.mkdir(parents=True, exist_ok=True)
    # the project scaffolding first, the caller's files after it: the slot's frozen SpireSemantics and Structured
    # win over the package's current copies, as in `verify_lean._project`
    write_lean_project(challenge, [n[:-5] for n in files if n.endswith(".lean")], toolchain=toolchain)
    for name, text in files.items():
        (challenge / name).write_text(text)
    root = sysroot(solution)
    ch_export, sol_export = workdir / "challenge.ndjson", workdir / "solution.ndjson"
    std = list(STD_AXIOMS) + list(PRIMITIVES)

    build = LeanBuild("strict_proof", solution_module, build_budget_s, theorem, timeout=check_budget_s)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        ch = pool.submit(_build_export, challenge, challenge_module, [theorem, *std, CERT_CHECKER], ch_export, root,
                         sandbox=sandbox is True, build_budget_s=build_budget_s, timeout=check_budget_s)
        sol = pool.submit(build.run, solution, sol_export, sandbox=sandbox)
        try:
            ch.result()
        except CheckError as exc:
            raise CheckError("setup", f"cannot build or export the reference statement: {exc}") from None
        sol_log = sol.result()["log"]
    t_export = time.monotonic() - t0

    def compare_exports() -> subprocess.CompletedProcess:
        return subprocess.run([f"{root}/bin/lean", "--run", str(CHECKER), str(ch_export), str(sol_export), theorem],
                              cwd=str(workdir), capture_output=True, text=True, timeout=check_budget_s,
                              env={**os.environ, "PATH": f"{root}/bin:{os.environ.get('PATH', '')}"})

    def run_replay() -> subprocess.CompletedProcess:
        return subprocess.run([f"{root}/bin/leanchecker", "--silent", "--from-export", str(sol_export)],
                              cwd=str(workdir), capture_output=True, text=True, timeout=check_budget_s,
                              env={**os.environ, "PATH": f"{root}/bin:{os.environ.get('PATH', '')}"})

    t1 = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            j_task, r_task = pool.submit(compare_exports), pool.submit(run_replay)
            j, r = j_task.result(), r_task.result()
    except subprocess.TimeoutExpired as exc:
        raise CheckError("reject", f"the checker did not finish within {check_budget_s:g} s: {exc}") from None
    t_check = time.monotonic() - t1
    j_log, r_log = (j.stdout + j.stderr).strip(), (r.stdout + r.stderr).strip()
    log = (f"{sol_log}\nchecker: {j_log}\nkernel replay: "
           f"{'accepted the export' if r.returncode == 0 else r_log or 'rejected the export'}\n"
           f"checker timing: build and export of both projects {t_export:.1f} s, checker and kernel replay "
           f"{t_check:.1f} s (each pair in parallel), exports "
           f"{ch_export.stat().st_size / 1e6:.0f} + {sol_export.stat().st_size / 1e6:.0f} MB\n")
    if j.returncode != 0:
        raise CheckError("reject", f"the checker refuses the proof:\n{j_log or j.stdout + j.stderr}")
    if r.returncode != 0:
        raise CheckError("reject", "the kernel replay of the proof's export failed "
                                   f"(leanchecker --from-export):\n{r_log}")
    m = _AXIOMS.search(j.stdout)
    if m is None:
        raise CheckError("reject", f"the checker printed no axiom report:\n{j_log}")
    return {"axioms": {theorem: m.group(1).split()}, "log": log}
