"""Spire design DB — a content-addressed store of verification-gated implementations.

For each subcircuit (a *slot*, keyed by its golden spec) the DB holds correct implementations,
each with metric vectors and provenance. Producers (optimization tools, agents, humans) insert
through the verification gate; consumers pick deterministically — most ergonomically via the
``@from_design_db`` decorator, which splices the selected implementation in place of the decorated
function (miss ⇒ the original logic).

S1 shipped registration, the verification seam (Tier-0 CEC, bounded budget, fail-and-choose) and
the insert gate; S2 adds selection, the decorator, and the ``spire db`` CLI. Heavy spire imports
(pyosys/aigverse) happen lazily inside the functions that need them, so importing this package
stays dependency-light.
"""
from spire.design_db.annotate import annotate  # noqa: F401
from spire.design_db.build import NO_PROOF, AdmitResult, admit, ensure_verification  # noqa: F401
from spire.design_db.decorator import SELECTION_LOG_ENV, from_design_db  # noqa: F401
from spire.design_db.insert import (InsertResult, check_design, cost_design, insert_design,  # noqa: F401
                                    seed_original)
from spire.design_db.keys import CANONICAL_TOP, golden_and_key, normalize, port_spec, spec_key  # noqa: F401
from spire.design_db.overrides import PINS_ENV, selection_overrides  # noqa: F401
from spire.design_db.select import (SelectionResult, constrained, lexicographic,  # noqa: F401
                                    metric_value, pareto_front, pick_design, rank_designs, resolve_metric,
                                    weighted)
from spire.design_db.store import (DB_DIRNAME, DB_ENV, DesignDB, DesignDBError,  # noqa: F401
                                   register_slot, resolve_db_root)
from spire.design_db.verify import (DEFAULT_CEC_BUDGET_S, METHODS, SPECS, CECInapplicable, CECTimeout,  # noqa: F401
                                    ProofFailed, ProofRejected, SlotUnverified, SpecRejected,
                                    TestbenchDisagrees, VerificationError, VerificationFailed,
                                    cec_check, current_record, default_verification, detect_class,
                                    freeze_cec_verification, is_contract, read_verification)
from spire.design_db.verify_lean import (add_lean_module, add_spec, freeze_lean_contract,  # noqa: F401
                                         freeze_lean_verification, run_lean_gate)
from spire.design_db.verify_sim import (SimTimeout, check_stimulus,  # noqa: F401
                                        freeze_sim_contract, freeze_sim_verification, run_frozen_tb)
