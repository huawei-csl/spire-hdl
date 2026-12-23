"""``VerifiedComponent``: a Component with an optional ``model()`` beside ``elaborate()``, one graph per instance
chosen by a scoped build policy, and passed through the design DB on request.

``build_context(variant="model")`` makes ``build()`` construct ``model()`` wherever a class defines one; ``db=`` /
``verify=`` register the model as the slot golden and gate ``elaborate()`` (see ``spire.design_db.build.admit``).
Plain :class:`~spire.component.Component` is untouched by all of this.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional, Self

from spire.component import Component
from spire.ir import SpireIR


# --- build policy for verified components ------------------------------------------------------------------------

@dataclass(frozen=True)
class BuildPolicy:
    """What ``Component.build()`` does while this policy is active — see :func:`build_context`."""
    variant: str = "impl"            # "impl": elaborate()  |  "model": model() wherever a class defines one
    db: Optional[Any] = None         # design-DB root; None with verify=True resolves the default root
    verify: bool = False             # gate elaborate() against model() through the DB; raise on anything but PASS
    tier: Optional[str] = None       # oracle for a slot that has none and no lean_proof(): "sim" (sequential slots)
    source: str = "build"            # design_id prefix of admitted designs
    budget_s: Optional[float] = None
    workspace: Optional[Any] = None  # Lean: where the proof workspace goes when lean_proof() has nothing yet

    @property
    def uses_db(self) -> bool:
        return self.db is not None or self.verify


_POLICY: ContextVar[Optional[BuildPolicy]] = ContextVar("spire_build_policy", default=None)


@contextmanager
def build_context(variant: str = "impl", **policy: Any):
    """Select what ``build()`` constructs for every Component created inside the block.

    ``variant="model"`` builds ``model()`` wherever a class defines one — children inherit the choice, a class
    without ``model()`` elaborates as usual. ``db=`` / ``verify=`` pass modelled components through the design DB:
    ``model()`` is the slot's golden, ``elaborate()`` the design under verification. Blocks nest, innermost wins.
    """
    if variant not in ("impl", "model"):
        raise ValueError(f"build_context: variant must be 'impl' or 'model', got {variant!r}")
    token = _POLICY.set(BuildPolicy(variant=variant, **policy))
    try:
        yield
    finally:
        _POLICY.reset(token)


def active_build_policy() -> Optional[BuildPolicy]:
    return _POLICY.get()


class VerifiedComponent(Component):
    """A Component with an optional ``model()`` beside ``elaborate()``, passed through the design DB on request.

    ``build()`` (call it from ``__init__``) constructs exactly one graph: ``elaborate()``, or ``model()`` under
    ``build_context(variant="model")``. When the active :class:`BuildPolicy` names a design DB, ``model()`` is
    registered as the slot's golden and, with ``verify=True``, ``elaborate()`` is inserted through the slot's gate
    (CEC / frozen simulation / Lean). Plain :class:`Component` is untouched by all of this; mix this class into an
    existing component (``class Fast(Existing, VerifiedComponent)``) to give it a model.
    """

    _variant: str = "impl"            # which implementation build() ran: "impl" (elaborate) or "model"
    _built: bool = False
    slot_name: Optional[str] = None   # design DB: stable manifest name of this component's slot (permanent binding)

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        # build() can request the other variant while __init__ is still running.
        obj = super().__new__(cls)
        obj._ctor_args = (args, kwargs)
        return obj

    def clone(self) -> Self:
        """Build a fresh instance under the active build context.

        The default runs the constructor again with the original arguments, including references to mutable
        objects. Override this to reuse resolved configuration. Set any fields the override needs before
        calling ``build()``, which can call ``clone()`` to construct the other variant for the design DB.
        """
        args, kwargs = self._ctor_args
        return type(self)(*args, **kwargs)

    def model(self) -> None:
        """Optional second implementation of the same IO contract: cycle-accurate to ``elaborate()`` but built from
        coarse nodes (``y <<= a * b`` beside a Booth array). ``build()`` runs it instead of ``elaborate()``
        under ``build_context(variant="model")``; with a design DB it is the slot's golden. Never called otherwise."""
        ...

    @classmethod
    def has_model(cls) -> bool:
        return cls.model is not VerifiedComponent.model

    def lean_proof(self) -> Any:
        """Optional, Lean-gated design DB only: path or text of the ``D<hash>_Proof.lean`` showing that this class's
        ``elaborate()`` implements its ``model()``. Defining it selects the Lean tier for a fresh slot; returning
        None (or a missing path) makes ``build()`` under ``verify=True`` write the proof workspace and stop."""
        return None

    @classmethod
    def has_lean_proof(cls) -> bool:
        return cls.lean_proof is not VerifiedComponent.lean_proof

    def build(self) -> None:
        """Construct this component's graph: ``elaborate()``, or ``model()`` under ``build_context(variant="model")``
        when the class defines one. Then, if the active policy names a design DB and the class has a ``model()``,
        pass it through the DB. Call from ``__init__`` in place of ``self.elaborate()``."""
        policy = _POLICY.get()
        self._variant = "model" if policy is not None and policy.variant == "model" and self.has_model() else "impl"
        (self.model if self._variant == "model" else self.elaborate)()
        self._built = True
        if policy is not None and policy.uses_db and self.has_model():
            from spire.design_db.build import NO_PROOF, admit          # the DB registers, chooses the oracle, gates
            self.design_db = admit(
                self._ir("model"), self._ir("impl"), name=self.slot_name, name_prefix=self.name,
                proof=self.lean_proof() if self.has_lean_proof() else NO_PROOF, tier=policy.tier,
                verify=policy.verify, source=policy.source, budget_s=policy.budget_s, workspace=policy.workspace,
                provenance={"component": f"{type(self).__module__}.{type(self).__qualname__}"}, db=policy.db)

    def _ir(self, variant: str) -> SpireIR:
        """Lower the requested variant, cloning under a DB-free context to avoid recursive admission."""
        from spire.design_db import CANONICAL_TOP, DesignDBError
        comp = self
        if comp._variant != variant:
            with build_context(variant):
                comp = self.clone()
            if comp is self or not isinstance(comp, VerifiedComponent) or comp._variant != variant:
                raise DesignDBError(f"{self.name}: clone() must build a fresh instance of the {variant!r} variant")
        try:
            return comp.to_ir(CANONICAL_TOP)
        except AttributeError as exc:
            raise DesignDBError(f"{self.name}: build() with a design DB needs self.io before self.build() ({exc})")

    def _finalize(self) -> None:
        if self.has_model() and not self._built:
            raise TypeError(f"{self.name} defines model(): __init__ must call self.build(), not self.elaborate()")
        super()._finalize()

    def to_ir(self, name: Optional[str] = None, with_clock: Optional[bool] = None,
              with_reset: Optional[bool] = None) -> SpireIR:
        ir = super().to_ir(name, with_clock, with_reset)
        ir.variant = self._variant   # "impl" or "model": which implementation this IR represents
        return ir
