"""Selection over a slot's admitted designs — pure, deterministic functions on ``index.json``.

Selection never generates anything: it reads the metric vectors the insert gate stamped and picks a
``design_id``. The measurement system (``metric``) resolves deterministically when not given:
technology PPA (once ``db score`` ran) → ``transistors`` → ``aig``. Objectives can be a plain metric
name (``"area" | "delay" | "adp" | "edap" | "arp" | "warp" | "acp" | "wacp" | "swacp"``, argmin) or one of the
combinators below.

``arp`` and ``warp`` are for task-level (contract) slots: area × cycles × delay, the area and delay of the measurement
system, the cycles the gate recorded for the design (`design_cycles`): ``arp`` the testbench's mean cycles per run,
``warp`` the worst-case cycles (proved in a Lean slot). ``acp`` and ``wacp`` are the two without the delay, area ×
cycles: for a slot in which the delay is a limit every design has to keep (its ``delay_limit``), not a factor.

``swacp`` is ``wacp`` for a slot whose design is one part of a fixed system (a router next to a core): the system's
worst-case cycles × the system's area, both from the slot's ``objective_constants``, which the gate stamps into
every design's metrics. Cycles: ``bound`` when the design's worst-case cycles are at ``cap``, ``slope`` fewer for
every cycle below it (`system_cycles`). Area: the design's plus the constant of the rest, given per measurement
system (`system_area`); under a system without a constant the objective is not measurable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from spire.design_db.store import DesignDB, DesignDBError

OBJECTIVES = ("area", "delay", "adp", "edap", "arp", "warp", "acp", "wacp", "swacp")
CYCLE_OBJECTIVES = ("arp", "warp", "acp", "wacp", "swacp")
MEAN_CYCLE_OBJECTIVES = ("arp", "acp")       # the testbench's mean cycles per run; the others: the worst-case cycles
NO_DELAY_OBJECTIVES = ("acp", "wacp", "swacp")   # no delay factor
SYSTEM_OBJECTIVES = ("swacp",)               # system cycles × system area, from the slot's objective constants

ObjectiveSpec = Union[str, "constrained", "weighted", "lexicographic"]


@dataclass(frozen=True)
class constrained:
    """Minimize one objective subject to upper bounds on others, e.g.
    ``constrained(minimize="area", subject_to={"delay": 500})``."""
    minimize: str
    subject_to: Mapping[str, float]


@dataclass(frozen=True)
class weighted:
    """Minimize a weighted sum, e.g. ``weighted({"area": 1.0, "delay": 0.1})``."""
    weights: Mapping[str, float]


@dataclass(frozen=True)
class lexicographic:
    """Minimize objectives in priority order, e.g. ``lexicographic(("area", "delay"))``."""
    objectives: Sequence[str]


@dataclass
class SelectionResult:
    design_id: str
    entry: Dict[str, Any]
    objective: str          # repr of the objective spec
    metric: str             # resolved measurement system


# Built-in systems the insert gate stamps, in default-resolution preference (after technologies).
BUILTIN_SYSTEMS = ("transistors", "aig")


def _is_system_block(v: Any) -> bool:
    """A measurement system is a self-describing block: raw ``metrics`` + an ``objectives`` map."""
    return isinstance(v, dict) and isinstance(v.get("metrics"), dict)


def _system_names(index: Dict[str, Any]) -> set:
    """Every measurement system present across the slot's designs."""
    names: set = set()
    for entry in index.values():
        for k, v in (entry.get("metrics") or {}).items():
            if _is_system_block(v):
                names.add(k)
    return names


def resolve_metric(index: Dict[str, Any], metric: Optional[str]) -> str:
    """Deterministic system resolution: explicit (validated) or technology → transistors → aig."""
    names = _system_names(index)
    if metric is not None:
        if metric in names:
            return metric
        raise DesignDBError(f"metric {metric!r} not available for this slot — "
                            f"available: {sorted(names)}")
    techs = sorted(n for n in names if n not in BUILTIN_SYSTEMS)
    if techs:
        return techs[0]
    for n in BUILTIN_SYSTEMS:
        if n in names:
            return n
    raise DesignDBError("slot has no measurement systems (no admitted designs?)")


def _lookup(metrics: Dict[str, Any], system: str, path: str) -> Optional[float]:
    """Resolve an objectives path: ``field`` (this system's metrics) or ``other.field`` (a sibling
    system's metrics — how the transistor system borrows the AIG depth for its delay axis)."""
    sys_name, field = path.split(".", 1) if "." in path else (system, path)
    block = metrics.get(sys_name)
    if not isinstance(block, dict):
        return None
    return (block.get("metrics") or {}).get(field)


def metric_value(metrics: Dict[str, Any], objective: str, system: str) -> Optional[float]:
    """The value of one objective under one measurement system, or None if not measurable.

    Fully data-driven: each system block carries an ``objectives`` map (objective → a ``field`` in
    its own metrics, or a ``sibling.field`` path). ``adp`` is derived (area·delay) when a system
    does not map it explicitly; ``edap`` and any other objective are only available if mapped.
    """
    block = metrics.get(system)
    if not isinstance(block, dict):
        return None
    mapping = block.get("objectives") or {}
    if objective in mapping:
        return _lookup(metrics, system, mapping[objective])
    if objective == "adp":                                   # derived by default
        a = metric_value(metrics, "area", system)
        delay = metric_value(metrics, "delay", system)
        return a * delay if a is not None and delay is not None else None
    if objective in SYSTEM_OBJECTIVES:                       # derived: system cycles · system area
        k = metrics.get("objective_constants")
        a, cycles = metric_value(metrics, "area", system), design_cycles(metrics, objective)
        total = system_area(k, a, system) if k and a is not None else None
        return system_cycles(k, cycles) * total if None not in (total, cycles) else None
    if objective in CYCLE_OBJECTIVES:                        # derived: area · cycles · delay, or area · cycles
        a = metric_value(metrics, "area", system)
        delay = 1 if objective in NO_DELAY_OBJECTIVES else metric_value(metrics, "delay", system)
        cycles = design_cycles(metrics, objective)
        return a * cycles * delay if None not in (a, delay, cycles) else None
    return None


def design_cycles(metrics: Dict[str, Any], objective: str) -> Optional[float]:
    """The cycles of a cycle objective, not per measurement system (the gate records them in ``metrics.json``):
    ``arp`` and ``acp`` the testbench's mean cycles per run (``testbench.cycles_mean``), ``warp``, ``wacp`` and
    ``swacp`` the worst-case cycles (``worst_cycles.value``: the design's proved WORST_CYCLES in a Lean slot, the
    longest run observed in a simulation slot). None when the design has none."""
    if objective in MEAN_CYCLE_OBJECTIVES:
        return (metrics.get("testbench") or {}).get("cycles_mean")
    return (metrics.get("worst_cycles") or {}).get("value")


def system_cycles(constants: Mapping[str, Any], cycles: float) -> float:
    """``swacp``: the worst-case cycles of the system a slot's design is a part of. ``bound`` when the design's own
    worst-case cycles are at ``cap``, ``slope`` fewer for every cycle below it."""
    return constants["bound"] - constants["slope"] * (constants["cap"] - cycles)


def system_area(constants: Mapping[str, Any], area: float, system: str) -> Optional[float]:
    """``swacp``: the area of that system under one measurement system, the design's plus the constant of the rest
    (``area.<system>``). None when the slot gives no constant for the system."""
    rest = (constants.get("area") or {}).get(system)
    return None if rest is None else area + rest


def _score(metrics: Dict[str, Any], objective: ObjectiveSpec, system: str) -> Optional[Tuple]:
    """A sortable score tuple (lower is better), or None if the candidate is ineligible."""
    if isinstance(objective, str):
        v = metric_value(metrics, objective, system)
        return None if v is None else (v,)
    if isinstance(objective, lexicographic):
        vals = tuple(metric_value(metrics, o, system) for o in objective.objectives)
        return None if any(v is None for v in vals) else vals
    if isinstance(objective, weighted):
        total = 0.0
        for o, w in objective.weights.items():
            v = metric_value(metrics, o, system)
            if v is None:
                return None
            total += w * v
        return (total,)
    if isinstance(objective, constrained):
        for o, bound in objective.subject_to.items():
            v = metric_value(metrics, o, system)
            if v is None or v > bound:
                return None
        v = metric_value(metrics, objective.minimize, system)
        return None if v is None else (v,)
    raise DesignDBError(f"unsupported objective spec: {objective!r}")


def _obj_repr(objective: ObjectiveSpec) -> str:
    return objective if isinstance(objective, str) else repr(objective)


def pick_design(spec_key: str, *, objective: ObjectiveSpec = "area",
                metric: Optional[str] = None, pin: Optional[str] = None,
                sources: Optional[Sequence[str]] = None,
                db: Optional[Any] = None) -> Optional[SelectionResult]:
    """Pick one admitted design of a slot — a pure query, no side effects on the library.
    Returns None when no eligible design exists.

    ``pin`` bypasses metrics and demands an exact ``design_id`` — a missing pin is a broken
    reproducibility lock and raises.

    When no explicit ``pin`` is given, active **temporary selection overrides**
    (``$SPIREHDL_DB_PINS`` / ``selection_overrides(...)`` — see ``overrides.py``) are
    consulted, keyed by spec_key or manifest name; an override behaves like a pin.

    Readers never create: the store is opened without auto-creation, so a missing DB reads as
    an empty slot (returns None) instead of materializing ``./design_db``.
    """
    d = DesignDB.open(db, create=False)
    index = d.read_index(spec_key)

    if pin is None:
        from spire.design_db.overrides import current_overrides
        ov = current_overrides()
        if ov:
            hit = ov.get(spec_key)
            if hit is None:                     # manifest names are accepted as override keys
                man = d.read_json(d.manifest_path, {"slots": {}})
                for name, entry in man.get("slots", {}).items():
                    if entry.get("spec_key") == spec_key and name in ov:
                        hit = ov[name]
                        break
            if hit is not None:
                pin = hit

    if pin is not None:
        if pin not in index:
            raise DesignDBError(f"pinned design {pin!r} not found in slot {spec_key[:12]}… "
                                f"(broken reproducibility lock)")
        result = SelectionResult(pin, index[pin], f"pin:{pin}", metric or "pinned")
    else:
        if sources:
            index = {k: v for k, v in index.items()
                     if any(v.get("source", "").startswith(s) for s in sources)}
        if not index:
            return None
        system = resolve_metric(index, metric)
        eligible = []
        for design_id, entry in index.items():
            score = _score(entry.get("metrics", {}), objective, system)
            if score is not None:
                eligible.append((score, design_id, entry))
        if not eligible:
            return None
        eligible.sort(key=lambda t: (t[0], t[1]))       # value, then id — fully deterministic
        _, design_id, entry = eligible[0]
        result = SelectionResult(design_id, entry, _obj_repr(objective), system)

    return result


def pareto_front(spec_key: str, objectives: Sequence[str] = ("area", "delay"), *,
                 metric: Optional[str] = None, db: Optional[Any] = None) -> List[Dict[str, Any]]:
    """The non-dominated set (minimizing all ``objectives``), sorted by the first objective."""
    d = DesignDB.open(db, create=False)
    index = d.read_index(spec_key)
    if not index:
        return []
    system = resolve_metric(index, metric)
    pts = []
    for design_id, entry in index.items():
        vals = [metric_value(entry.get("metrics", {}), o, system) for o in objectives]
        if all(v is not None for v in vals):
            pts.append((vals, design_id, entry))
    front = []
    for vals, design_id, entry in pts:
        dominated = any(
            all(ov <= v for ov, v in zip(ovals, vals)) and any(ov < v for ov, v in zip(ovals, vals))
            for ovals, oid, _ in pts if oid != design_id
        )
        if not dominated:
            front.append({"design_id": design_id, "source": entry.get("source"), "metric": system,
                          **dict(zip(objectives, vals))})
    front.sort(key=lambda r: (r[objectives[0]], r["design_id"]))
    return front


def rank_designs(spec_key: str, objective: str, *, metric: Optional[str] = None,
                 db: Optional[Any] = None) -> Dict[str, Any]:
    """Every admitted design of a slot ranked by one plain objective under one measurement system, lowest first, with
    its area and delay (and its cycles for a cycle objective, and the system's cycles and area for ``swacp``).
    ``unmeasured`` lists the designs the objective cannot be computed for, e.g. not yet scored on that system, or
    without the cycles."""
    if objective not in OBJECTIVES:
        raise DesignDBError(f"unknown objective {objective!r} — one of {OBJECTIVES}")
    d = DesignDB.open(db, create=False)
    index = d.read_index(spec_key)
    if not index:
        return {"objective": objective, "metric": metric, "ranking": [], "unmeasured": []}
    system = resolve_metric(index, metric)
    rows, unmeasured = [], []
    for design_id, entry in index.items():
        m = entry.get("metrics") or {}
        value = metric_value(m, objective, system)
        if value is None:
            unmeasured.append(design_id)
            continue
        row = {"design_id": design_id, "source": entry.get("source"), objective: value,
               "area": metric_value(m, "area", system), "delay": metric_value(m, "delay", system)}
        if objective in CYCLE_OBJECTIVES:
            row["cycles"] = design_cycles(m, objective)
        if objective in SYSTEM_OBJECTIVES:
            k = m["objective_constants"]
            row.update(system_cycles=system_cycles(k, row["cycles"]), system_area=system_area(k, row["area"], system))
        rows.append(row)
    rows.sort(key=lambda r: (r[objective], r["design_id"]))
    return {"objective": objective, "metric": system, "ranking": rows, "unmeasured": sorted(unmeasured)}
