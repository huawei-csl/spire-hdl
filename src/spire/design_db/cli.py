"""``spire db`` — the human/agent window into the design DB.

Subcommands (S2): ``init | ls | show <name-or-key> [--pareto] [--objective O] [--metric M] |
insert <design.v> --slot <key>``.
``show`` prints JSON so agents and humans share the same interface. ``verify`` arrives with the
sim tiers (S3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from spire.design_db.select import OBJECTIVES
from spire.design_db.store import DB_ENV, DesignDB, DesignDBError, fmt_ts_local, resolve_db_root
from spire.design_db.verify import VerificationError, read_verification


def _open(db_arg: Optional[str], *, create: bool = False) -> DesignDB:
    """Read-only commands must never create a DB as a side effect (create=False default)."""
    return DesignDB.open(db_arg, create=create)


def _resolve_slot(d: DesignDB, token: str) -> str:
    """A slot reference: a manifest name, a full spec_key, or a unique key prefix (≥ 8 chars)."""
    manifest = d.read_json(d.manifest_path, {"slots": {}})
    entry = manifest.get("slots", {}).get(token)
    if entry:
        return entry["spec_key"]
    if (d.v1 / token).is_dir():
        return token
    if len(token) >= 8 and d.v1.is_dir():
        hits = [p.name for p in d.v1.iterdir() if p.is_dir() and p.name.startswith(token)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise DesignDBError(f"ambiguous slot prefix {token!r}: {len(hits)} matches")
    raise DesignDBError(f"unknown slot {token!r} (not a manifest name, key, or unique key prefix)")


def _cmd_init(args: argparse.Namespace) -> int:
    root = resolve_db_root(args.db, create=True)
    print(root)
    return 0


def _cmd_ls(args: argparse.Namespace) -> int:
    d = _open(args.db)
    manifest = d.read_json(d.manifest_path, {"slots": {}})
    rows = manifest.get("slots", {})
    indexes = {e["spec_key"]: d.derive_index(e["spec_key"])         # derived, never stale
               for e in rows.values() if e.get("spec_key")}
    counts = {k: len(idx) for k, idx in indexes.items()}
    last = {k: max((e["created"] for e in idx.values()              # newest admit (epoch; legacy
                    if isinstance(e.get("created"), (int, float))), default=None)   # stamps skipped)
            for k, idx in indexes.items()}
    if args.json:
        out = {**manifest, "slots": {n: {**e, "n_designs": counts.get(e.get("spec_key"), 0),
                                         "last_created": last.get(e.get("spec_key"))}
                                     for n, e in rows.items()}}
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    if not rows:
        if d.root.exists():
            print(f"(empty design DB at {d.root})")
        else:
            print(f"(no design DB found — `spire db init` would create {d.root})")
        return 0
    for name, e in sorted(rows.items()):
        print(f"{name:32s} {e.get('class', '?'):13s} designs={counts.get(e.get('spec_key'), 0):<3d} "
              f"last={fmt_ts_local(last.get(e.get('spec_key'))) or '-':19s} key={e['spec_key'][:12]}…")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    d = _open(args.db)
    key = _resolve_slot(d, args.slot)
    slot = d.slot_dir(key)
    designs = d.read_index(key)                     # derived from designs/ (cache refreshed)
    for entry in designs.values():                  # local-time renderings: display-only, never stored
        for f in ("created", "last_rediscovered"):
            if isinstance(entry.get(f), (int, float)):
                entry[f + "_local"] = fmt_ts_local(entry[f])
    out = {
        "spec_key": key,
        "spec": d.read_json(slot / "spec.json"),
        "verification": read_verification(d, key),              # in the current form (method, spec)
        "designs": designs,
    }
    if args.pareto:
        from spire.design_db.select import pareto_front
        out["pareto"] = pareto_front(key, metric=args.metric, db=args.db)
    if args.objective:
        from spire.design_db.select import rank_designs
        out["ranking"] = rank_designs(key, args.objective, metric=args.metric, db=args.db)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _gated_insert(run) -> int:
    """Run an insert-like callable with clean stdout; print the result JSON or REJECTED."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # keep stdout = our JSON only
            res = run()
    except VerificationError as exc:
        print(f"REJECTED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"design_id": res.design_id, "deduped": res.deduped,
                      "metrics": res.metrics}, indent=2, sort_keys=True))
    return 0


def _proof_sandbox() -> Optional[bool]:
    """The CLI in a disposable agent container may lack user namespaces."""
    value = os.environ.get("SPIRE_PROOF_SANDBOX")
    if value not in (None, "0", "1"):
        raise DesignDBError("SPIRE_PROOF_SANDBOX must be 0 or 1")
    return None if value is None else value == "1"


def _cmd_insert(args: argparse.Namespace) -> int:
    from spire.design_db.insert import insert_design
    d = _open(args.db, create=True)
    key = _resolve_slot(d, args.slot)
    return _gated_insert(lambda: insert_design(key, Path(args.design), source=args.source, db=args.db,
                                               budget_s=args.budget, proof=_opt_path(args.proof),
                                               sandbox=_proof_sandbox()))


def _opt_path(value: Optional[str]) -> Optional[Path]:
    return Path(value) if value else None


def _cmd_add_spec(args: argparse.Namespace) -> int:
    from spire.design_db.verify import VerificationError
    from spire.design_db.verify_lean import DEFAULT_LAKE_BUDGET_S, add_spec
    d = _open(args.db, create=False)
    key = _resolve_slot(d, args.slot)
    try:
        record = add_spec(key, args.name, Path(args.spec), Path(args.proof), author=args.author, db=args.db,
                          dry_run=args.check, keep_dir=_opt_path(args.workspace),
                          lake_budget_s=args.budget if args.budget is not None else DEFAULT_LAKE_BUDGET_S)
    except VerificationError as exc:
        print(f"REJECTED ({type(exc).__name__}): {str(exc)[:1500]}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in record.items() if k != "log"}, indent=2, sort_keys=True))
    return 0


def _cmd_add_lean_module(args: argparse.Namespace) -> int:
    from spire.design_db.verify import VerificationError
    from spire.design_db.verify_lean import DEFAULT_LAKE_BUDGET_S, add_lean_module
    d = _open(args.db, create=False)
    key = _resolve_slot(d, args.slot)
    try:
        record = add_lean_module(key, Path(args.module), author=args.author, db=args.db, dry_run=args.check,
                            keep_dir=_opt_path(args.workspace),
                            lake_budget_s=args.budget if args.budget is not None else DEFAULT_LAKE_BUDGET_S)
    except VerificationError as exc:
        print(f"REJECTED ({type(exc).__name__}): {str(exc)[:1500]}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in record.items() if k != "log"}, indent=2, sort_keys=True))
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    from spire.design_db.insert import seed_original
    d = _open(args.db, create=True)
    key = _resolve_slot(d, args.slot)
    return _gated_insert(lambda: seed_original(key, db=args.db, budget_s=args.budget))


def _parse_metric_pairs(pairs: list) -> dict:
    values = {}
    for p in pairs:
        if "=" not in p:
            raise DesignDBError(f"metric must be KEY=VALUE, got {p!r}")
        k, v = p.split("=", 1)
        try:
            values[k.strip()] = float(v)
        except ValueError:
            raise DesignDBError(f"metric {k.strip()!r} must be numeric, got {v!r}")
    return values


def _cmd_annotate(args: argparse.Namespace) -> int:
    from spire.design_db.annotate import annotate
    d = _open(args.db, create=False)
    key = _resolve_slot(d, args.slot)
    values = _parse_metric_pairs(args.values)
    raw = json.loads(Path(args.raw).read_text()) if args.raw else None
    result = annotate(key, args.design, tech=args.tech, values=values, raw=raw,
                      force=args.force, db=args.db)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _candidate_path(args, d, key):
    if args.golden:
        return d.slot_dir(key) / "golden.v"
    return _opt_path(args.design)


def _cmd_cost(args: argparse.Namespace) -> int:
    """What a candidate would cost in the slot: no gate run, no proof, no admit, no write."""
    from spire.design_db.insert import cost_design
    from spire.design_db.verify import CECInapplicable, SlotUnverified, VerificationError
    d = _open(args.db, create=False)
    key = _resolve_slot(d, args.slot)
    try:
        result = cost_design(key, _candidate_path(args, d, key), design_id=args.design_id,
                             db=args.db, objective=args.objective, metric=args.metric)
    except (SlotUnverified, CECInapplicable) as exc:
        raise DesignDBError(str(exc))
    except VerificationError as exc:                     # a design that fails the testbench has no cost
        print(json.dumps({"admitted": False, "verdict": "FAIL", "type": type(exc).__name__,
                          "reason": str(exc).splitlines()[0][:300]}, indent=2, sort_keys=True))
        print(f"FAIL ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Advisory verification: run the slot's set oracle against a candidate, no admit, no write."""
    from spire.design_db.insert import check_design
    from spire.design_db.verify import CECInapplicable, SlotUnverified, VerificationError
    d = _open(args.db, create=False)
    key = _resolve_slot(d, args.slot)
    workdir = args.workspace
    if args.golden and args.proof:
        raise DesignDBError("--golden uses the slot's own proof and cannot be combined with --proof")
    try:
        result = check_design(key, _candidate_path(args, d, key), design_id=args.design_id,
                              db=args.db, budget_s=args.budget,
                              proof=_opt_path(args.proof), workdir=workdir, sandbox=_proof_sandbox())
    except (SlotUnverified, CECInapplicable) as exc:
        raise DesignDBError(str(exc))                    # a setup problem, not a candidate verdict
    except VerificationError as exc:
        fail = {"verdict": "FAIL", "type": type(exc).__name__, "reason": str(exc).splitlines()[0][:300]}
        if workdir:
            fail["workspace"] = workdir
            if args.design:
                fail["next"] = f"write/repair the D<hash>_Proof.lean in {workdir}, `lake build` there, then insert --proof"
        print(json.dumps(fail, indent=2, sort_keys=True))
        print(f"FAIL ({type(exc).__name__}): {exc}", file=sys.stderr)   # full reason (e.g. Lean errors), as insert
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_set_verification(args: argparse.Namespace) -> int:
    """Configure (and, for sim tiers, freeze) a slot's verification oracle — the method every
    later insert/verify for this slot is judged by. Fail-and-choose, never an auto-fallback."""
    from spire.design_db.verify import DEFAULT_CEC_BUDGET_S, freeze_cec_verification
    if args.from_folder is not None:
        if args.settings is not None:
            raise DesignDBError("--settings does not go with --from: a benchmark folder's metadata.json has the "
                                "slot's cost settings")
        if args.proof_check is not None:
            raise DesignDBError("with --from, set lean.proof_check in metadata.json")
        return _set_verification_from(args)
    settings = None
    if args.settings is not None:                           # the slot's cost settings, one JSON object
        try:
            settings = json.loads(Path(args.settings).read_text())
        except (OSError, ValueError) as exc:
            raise DesignDBError(f"--settings {args.settings}: {exc}") from None
    if args.testbench:
        raise DesignDBError("--testbench goes with --from FOLDER (the folder's own testbench)")
    if args.slot is None:
        raise DesignDBError("--slot is required (or --lean --from FOLDER, which registers the slot)")
    if args.check and args.stimulus is None and not args.lean:
        raise DesignDBError("--check requires --stimulus <file> or --lean (dry run, nothing frozen)")
    if args.workspace is not None and not args.lean:
        raise DesignDBError("--workspace only applies to --lean (keeps the Lean freeze project)")
    d = _open(args.db, create=True)
    key = _resolve_slot(d, args.slot)
    slot = d.slot_dir(key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {args.slot!r}")
    chosen = [m for m, on in (("cec", args.cec), ("auto", args.auto),
                              ("stimulus", args.stimulus is not None),
                              ("lean", args.lean), ("lean-sat", args.lean_sat)) if on]
    if len(chosen) > 1:
        raise DesignDBError("choose exactly one of --cec | --auto | --stimulus | --lean | --lean-sat")
    if not chosen:
        if spec.get("class") == "combinational":
            chosen = ["cec"]                                # the default-picker (class check)
        else:
            raise DesignDBError("sequential slot — choose the verification explicitly: "
                                "--auto (Tier-1 sim harness) | --stimulus <file> (authored); "
                                "CEC is inapplicable")
    mode = chosen[0]
    if args.proof_check is not None and mode != "lean":
        raise DesignDBError("--proof-check only applies to --lean")
    if args.check and mode == "stimulus":
        from spire.design_db.verify_sim import check_stimulus
        result = check_stimulus(key, stimulus_file=args.stimulus, n_vectors=args.vectors,
                                seed=args.seed, db=args.db)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.author is not None and mode not in ("stimulus", "lean"):
        raise DesignDBError("--author only applies to --stimulus and --lean freezes")
    existing = read_verification(d, key)
    if mode in ("lean", "lean-sat"):
        if existing is not None and existing.get("method", "cec") != "cec" and not args.check:
            raise DesignDBError("slot already has a frozen verification (immutable); --check still dry-runs")
        from spire.design_db.verify_lean import DEFAULT_LAKE_BUDGET_S, freeze_lean_verification
        verification = freeze_lean_verification(
            key, author=args.author, db=args.db, dry_run=args.check, keep_dir=_opt_path(args.workspace),
            auto=mode == "lean-sat", settings=settings, proof_check=args.proof_check,
            lake_budget_s=args.budget if args.budget is not None else DEFAULT_LAKE_BUDGET_S)
        return _print_frozen(args, key, verification)
    if mode == "cec":
        verification = freeze_cec_verification(
            key, budget_s=args.budget if args.budget is not None else DEFAULT_CEC_BUDGET_S, settings=settings,
            db=args.db)
    else:
        from spire.design_db.verify_sim import freeze_sim_verification
        verification = freeze_sim_verification(
            key, stimulus_file=args.stimulus, n_vectors=args.vectors, seed=args.seed,
            sim_budget_s=args.budget if args.budget is not None else 300.0,
            stimulus_author=args.author, settings=settings, db=args.db)
    return _print_frozen(args, key, verification)


def _set_verification_from(args: argparse.Namespace) -> int:
    """`set-verification --lean | --testbench --from FOLDER`: register and freeze a contract slot from a benchmark
    folder, proof-gated (Lean) or judged by the folder's own testbench (sim)."""
    if args.lean == args.testbench or args.cec or args.auto or args.stimulus is not None or args.lean_sat:
        raise DesignDBError("--from goes with exactly one of --lean | --testbench")
    if args.slot is not None:
        raise DesignDBError("--from registers the slot from the folder's starting point; drop --slot")
    _open(args.db, create=True)
    if args.testbench:
        if args.workspace is not None:
            raise DesignDBError("--workspace only applies to --lean")
        from spire.design_db.verify_sim import DEFAULT_CONTRACT_SIM_BUDGET_S, freeze_sim_contract
        verification = freeze_sim_contract(
            args.from_folder, author=args.author, db=args.db, dry_run=args.check,
            sim_budget_s=args.budget if args.budget is not None else DEFAULT_CONTRACT_SIM_BUDGET_S)
        return _print_frozen(args, verification.pop("spec_key"), verification)
    from spire.design_db.verify_lean import DEFAULT_LAKE_BUDGET_S, freeze_lean_contract
    verification = freeze_lean_contract(
        args.from_folder, author=args.author, db=args.db, dry_run=args.check, keep_dir=_opt_path(args.workspace),
        lake_budget_s=args.budget if args.budget is not None else DEFAULT_LAKE_BUDGET_S)
    verification.pop("log", None)
    return _print_frozen(args, verification.pop("spec_key"), verification)


def _print_frozen(args: argparse.Namespace, key: str, verification: dict) -> int:
    """Common tail of set-verification: seed the golden (all tiers, unless --no-seed, a dry run, or a contract
    folder whose starting point is not admitted), print."""
    from spire.design_db.verify import starting_point_admitted
    if (not args.check and not args.no_seed and not verification.get("dry_run")
            and starting_point_admitted(verification)):
        import contextlib, io
        from spire.design_db.insert import seed_original
        with contextlib.redirect_stdout(io.StringIO()):
            res = seed_original(key, db=args.db)
        verification = {**verification, "seed": {"design_id": res.design_id, "deduped": res.deduped}}
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="spire", description="Spire command-line tools")
    top = parser.add_subparsers(dest="ns", required=True)
    dbp = top.add_parser("db", help=f"design DB (root: --db / ${DB_ENV} / nearest design_db/)")
    sub = dbp.add_subparsers(dest="cmd", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", default=None, help="DB root (default: resolve/auto-create)")

    def _candidate_args(p: argparse.ArgumentParser) -> None:
        _common(p)
        p.add_argument("--slot", required=True, help="manifest name, spec_key, or unique key prefix")
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("design", nargs="?", help="candidate: .py (spire, elaborated here) or .v/.sv")
        source.add_argument("--design", dest="design_id", metavar="ID", help="admitted design ID or ten-character hash")
        source.add_argument("--golden", action="store_true", help="the slot's frozen golden design")

    p = sub.add_parser("init", help="create (or print) the DB root")
    _common(p); p.set_defaults(func=_cmd_init)

    p = sub.add_parser("ls", help="list registered slots")
    _common(p); p.add_argument("--json", action="store_true"); p.set_defaults(func=_cmd_ls)

    p = sub.add_parser("show", help="dump one slot as JSON")
    _common(p); p.add_argument("slot", help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--pareto", action="store_true", help="include the area/delay Pareto front")
    p.add_argument("--objective", default=None, choices=OBJECTIVES,
                   help="include every design ranked by this objective, lowest first (e.g. arp, warp, wacp, swacp)")
    p.add_argument("--metric", default=None, metavar="SYSTEM",
                   help="measurement system for --pareto/--objective, e.g. asap7 (default: a technology once "
                        "scored, else transistors, else aig)")
    p.set_defaults(func=_cmd_show)

    p = sub.add_parser("insert", help="insert a design through the verification gate — spire "
                                      "(.py with build(); source stored) or Verilog (.v/.sv)")
    _common(p); p.add_argument("design", help="candidate: .py (spire, elaborated here) or .v/.sv")
    p.add_argument("--slot", required=True, help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--source", default="cli", help="provenance source tag (default: cli)")
    p.add_argument("--budget", type=float, default=None, help="verification budget in seconds")
    p.add_argument("--proof", default=None, metavar="FILE",
                   help="Lean-gated slots: the candidate's D<hash>_Proof.lean")
    p.set_defaults(func=_cmd_insert)

    p = sub.add_parser("seed", help="insert the slot's own golden as the baseline candidate (source=original); "
                                    "set-verification does this by default — use for slots frozen with --no-seed")
    _common(p); p.add_argument("--slot", required=True,
                               help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--budget", type=float, default=None, help="CEC budget in seconds")
    p.set_defaults(func=_cmd_seed)

    p = sub.add_parser("annotate", help="attach a per-technology metric block to a stored design "
                                        "(makes metric=<tech> selectable)")
    _common(p); p.add_argument("--slot", required=True,
                               help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--design", required=True, help="design_id or a unique prefix of one")
    p.add_argument("--tech", required=True,
                   help="measurement-system name, e.g. asap7 (selectable via metric=<tech>)")
    p.add_argument("values", nargs="+", metavar="KEY=VALUE",
                   help="numeric metric readings, e.g. area=123.4 delay=456.7 adp=56789")
    p.add_argument("--raw", default=None, metavar="FILE",
                   help="optional JSON file: the full tool stats blob (stored under .raw)")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing block for this tech")
    p.set_defaults(func=_cmd_annotate)

    p = sub.add_parser("set-verification",
                       help="choose (and, for sim tiers, freeze) a slot's verification oracle — "
                            "the method every later insert/verify is judged by (explicit; "
                            "no auto-fallback; combinational defaults to CEC at registration)")
    _common(p); p.add_argument("--slot", default=None,
                               help="manifest name, spec_key, or unique key prefix (required unless --from)")
    p.add_argument("--cec", action="store_true", help="Tier-0 CEC (combinational only)")
    p.add_argument("--auto", action="store_true", help="freeze the Tier-1 auto sim harness")
    p.add_argument("--stimulus", default=None, metavar="FILE",
                   help="freeze a Tier-2 sim verification from an authored stimulus generator")
    p.add_argument("--budget", type=float, default=None,
                   help="verification budget in seconds (cec: yosys/abc, default 120; sim: verilator, default 300; "
                        "lean: lake, default 600)")
    p.add_argument("--lean", action="store_true",
                   help="freeze the Lean oracle: Spec = equivalence to the golden (model captured at registration); "
                        "add nicer, proven-equivalent specs later with `add-spec`")
    p.add_argument("--proof-check", choices=("strict", "basic"),
                   help="with --lean: compare exports and replay the kernel (strict, default), "
                        "or check the statement and axioms in process (basic, trusted proofs only)")
    p.add_argument("--testbench", action="store_true",
                   help="with --from: a contract slot judged by the folder's own testbench (the simulation arm): "
                        "tb.sv with its frozen defaults and sim.testbench_checks (-G overrides; their longest runs "
                        "are the observed worst case), plus sim.python_checks (scripts run on the design.py in "
                        "Spire's simulator, e.g. upsets); sim.objective names the cost; sim.delay_limit: a design "
                        "whose delay is above it is rejected; sim.keep_registers: the "
                        "metrics count every register as written, duplicated ones too; rtlscout_metric (top "
                        "level, for both arms): area and delay (the limit's too) are measured by an RTLScout cost, "
                        'e.g. {"name": "area", "technology": "asap7", "target_delay": 500}')
    p.add_argument("--from", default=None, metavar="FOLDER", dest="from_folder",
                   help="with --lean: a contract slot from a benchmark folder — registers the slot "
                        "(golden: context/starting_point.py, its build()) and freezes the folder's own spec. "
                        "Reads only <lean.dir>/Spec.lean and GoldenCircuitProof.lean, which must prove "
                        "lean.starting_point_proof.theorem (checked here, once); lean.statement, the shape of every "
                        "candidate's statement (e.g. 'Spec.Correct <WORST_CYCLES> <Circuit>.machine', <NAME> a "
                        "constant the candidate's design.py declares); lean.state_addressing; lean.proof_check (strict or basic); "
                        "lean.keep_registers (the "
                        "metrics count every register as written, duplicated ones too); lean.delay_limit (a design "
                        "whose delay is above it is rejected); rtlscout_metric (top level: area and delay, the "
                        "limit's too, are measured by an RTLScout cost); and copies "
                        "description.md, tb.sv, vectors.dat into the slot. lean.* are metadata.json entries")
    p.add_argument("--settings", default=None, metavar="FILE",
                   help="with --cec | --auto | --stimulus | --lean | --lean-sat (a slot judged against its golden): "
                        "the slot's cost settings, a JSON object with any of objective (area | delay | adp | edap: "
                        "what ranks the designs), delay_limit (a design above it is rejected), keep_registers and "
                        'rtlscout_metric (area and delay measured by an RTLScout cost, e.g. {"name": "area", '
                        '"technology": "asap7", "target_delay": 500}). They are the settings a benchmark folder '
                        "gives a contract slot, read by the same code; set them at the first freeze, before the "
                        "golden is seeded")
    p.add_argument("--lean-sat", action="store_true", dest="lean_sat",
                   help="freeze a lean-sat oracle: the gate proves each candidate with a fixed whole-design "
                        "bv_decide template (kernel-checked SAT-as-CEC) — no proof authored or accepted; combinational")
    p.add_argument("--vectors", type=int, default=256, help="number of stimulus vectors (sim)")
    p.add_argument("--seed", type=int, default=0, help="stimulus RNG seed (sim, auto)")
    p.add_argument("--author", default=None,
                   help="recorded author for --stimulus / --lean-spec freezes (unset if omitted; "
                        "agent layers pass e.g. agent:rtl-dv-prep, agent:lean-spec-author)")
    p.add_argument("--check", action="store_true",
                   help="dry run, nothing frozen and nothing seeded: --stimulus loads the generator and produces "
                        "vectors; --lean compiles the frozen files")
    p.add_argument("--no-seed", action="store_true",
                   help="do not admit the golden as the baseline design after freezing (default: seed, all tiers)")
    p.add_argument("--workspace", default=None, metavar="DIR",
                   help="--lean: keep the Lean freeze project in DIR")
    p.set_defaults(func=_cmd_set_verification)

    p = sub.add_parser("verify", help="advisory: run the slot's set oracle against a candidate "
                                      "design (no admit, no write) — the check `insert` gates on")
    _candidate_args(p)
    p.add_argument("--budget", type=float, default=None, help="verification budget in seconds")
    p.add_argument("--proof", default=None, metavar="FILE",
                   help="Lean-gated slots: D<hash>_Proof.lean (omitted with --workspace: write the workspace only)")
    p.add_argument("--workspace", default=None, metavar="DIR",
                   help="Lean-gated slots: keep the Lean project in DIR (pass or fail) — the agent workspace "
                        "(frozen files, spec layers, admitted designs, D<hash>_Circuit.lean)")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("cost", help="what a candidate would cost in the slot (no gate run, no proof, no admit, no "
                                    "write): the gate's area and delay, a contract slot's cycles from its "
                                    "testbench, the slot's objective, and the best admitted design to compare with")
    _candidate_args(p)
    p.add_argument("--objective", default=None, help="default: the slot's objective, else adp")
    p.add_argument("--metric", default=None, help="measurement system (default: transistors)")
    p.set_defaults(func=_cmd_cost)

    p = sub.add_parser("add-spec", help="Lean-gated slots: admit a spec layer NAME — NAME.lean defines NAME.Correct, "
                                        "PROOF proves NAME.equiv : ∀ e, NAME.Correct e ↔ Spec.Correct e (append-only)")
    _common(p); p.add_argument("name", help="layer name (capitalised identifier, e.g. Mmac)")
    p.add_argument("spec", help="NAME.lean")
    p.add_argument("proof", help="NAMEProof.lean")
    p.add_argument("--slot", required=True, help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--author", default=None, help="recorded author, e.g. agent:lean-spec-author")
    p.add_argument("--budget", type=float, default=None, help="lake build budget in seconds (default 600)")
    p.add_argument("--check", action="store_true", help="dry run: build and audit, admit nothing")
    p.add_argument("--workspace", default=None, metavar="DIR", help="keep the Lean project in DIR")
    p.set_defaults(func=_cmd_add_spec)

    p = sub.add_parser("add-lean-module", help="Lean-gated slots: admit a library module NAME.lean (e.g. a skill's lemma "
                                          "library) so proofs may `import NAME`; it must build (append-only)")
    _common(p); p.add_argument("module", help="NAME.lean")
    p.add_argument("--slot", required=True, help="manifest name, spec_key, or unique key prefix")
    p.add_argument("--author", default=None, help="recorded author, e.g. skill:design-db-structured-fold")
    p.add_argument("--budget", type=float, default=None, help="lake build budget in seconds (default 600)")
    p.add_argument("--check", action="store_true", help="dry run: build, admit nothing")
    p.add_argument("--workspace", default=None, metavar="DIR", help="keep the Lean project in DIR")
    p.set_defaults(func=_cmd_add_lean_module)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except DesignDBError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
