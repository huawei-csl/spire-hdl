"""Trace one wiring block and specialize its local graph at each array coordinate."""
from contextlib import contextmanager
from copy import deepcopy

from spire.construction import Wire
from spire.control_structures import fresh_condition_scope
from spire.expr import Signal
from spire.sharing import expression_scope, shared_cache
from spire.visitor import expr_children
from .combinators import _Pos, _term
from .generate import Family, validate_indices
from .symbolic import evaluate


def position(terms, coord):
    env = {f"r{k}": n for k, n in enumerate(coord)}
    return tuple(evaluate(t, env) for t in terms)


def active_block():
    scope = shared_cache().scope
    return scope if isinstance(scope, _Block) else None


class _Block:
    def __init__(self, shape):
        self.domain = Family(shape)
        self.axes = tuple(_Pos(f"r{k}") for k in range(len(shape)))
        self.refs = {}

    def select(self, array, keys):
        terms = tuple(_term(k) for k in keys)
        if len(keys) > array.ndim:
            raise IndexError("Too many GenerateFor indices")
        validate_indices(terms, len(self.axes), self.axes)
        first = array[position(terms, (0,) * len(self.axes))]
        proxy = Wire(first.typ)
        # Conditional assignment to a register holds its old value on the inactive branch.
        for p, sample in zip(proxy.to_list(), first.to_list(), strict=True):
            if isinstance(sample, Signal) and sample.kind == "reg":
                p.kind = "reg"
        self.refs[id(proxy)] = array, terms, proxy
        return proxy

    def writeback(self, array, value):
        # Python writes the original selection back after <<=, even if the RHS
        # evaluated further array reads. Replacing elements would mutate the template.
        source, _, _ = self.refs.get(id(value), (None, (), None))
        if source is not array or not all(p._driver is not None for p in value.to_list()):
            raise TypeError("Use <<= for GenerateFor connections")

    def template(self, roots):
        """Find shared definitions and external signals before copying local logic."""
        refs = {id(p): terms for _, terms, proxy in self.refs.values() for p in proxy.to_list()}
        shared = {id(self): shared_cache().scope}
        families = {}
        seen, stack = set(), roots.copy()
        while stack:
            e = stack.pop()
            if id(e) in seen or id(e) in refs:
                continue
            seen.add(id(e))
            if not isinstance(e, Signal):
                stack.extend(expr_children(e))
            elif e._scope is not self:
                shared[id(e)] = e
            elif inst := e._source_instance:
                if inst not in families:
                    shared[id(inst.target)] = inst.target
                    routes = {k: refs[id(p._driver)] for k, p in enumerate(inst.inputs) if id(p._driver) in refs}
                    families[inst] = Family(self.domain.shape, routes)
                    stack.extend(inst.inputs)
            elif e._driver is not None:
                stack.append(e._driver)

        return shared, families

    def expand(self):
        roots = [p._driver for _, _, proxy in self.refs.values() for p in proxy.to_list() if p._driver is not None]
        if not roots:
            raise ValueError("GenerateFor must drive an indexed array")
        shared, families = self.template(roots)
        pending = {}
        for offset, coord in enumerate(self.domain.indices()):
            memo, dests = shared.copy(), []
            for array, terms, proxy in self.refs.values():
                key = position(terms, coord)
                if any(i < 0 or i >= n for i, n in zip(key, array.shape)):
                    raise IndexError(f"GenerateFor index {key} outside {array.shape} at {coord}")
                for p, signal in zip(proxy.to_list(), array[key].to_list(), strict=True):
                    memo[id(p)] = signal
                    if p._driver is not None:
                        if (p.kind == "reg") != (getattr(signal, "kind", None) == "reg"):
                            raise TypeError("GenerateFor destinations must agree on register storage")
                        dests.append(signal)
            drivers = deepcopy(roots, memo)
            for inst, family in families.items():
                memo[id(inst)].generated = family, offset
            for dst, driver in zip(dests, drivers, strict=True):
                if not isinstance(dst, Signal) or dst._source_instance is not None or dst.kind == "input":
                    raise TypeError("GenerateFor needs writable destinations")
                if id(dst) in pending or dst._driver is not None:
                    raise ValueError(f"Multiple drivers for {dst.name} in GenerateFor")
                pending[id(dst)] = dst, driver
        for dst, driver in pending.values():
            dst._drive(driver)


@contextmanager
def GenerateFor(*shape):
    """Run the body once. Symbolic Array subscripts specify its connections to the parent."""
    if active_block():
        raise ValueError("Use one multidimensional GenerateFor instead of nested blocks")
    block = _Block(shape)
    with fresh_condition_scope(), expression_scope() as cache:
        cache.scope = block
        yield block.axes[0] if len(shape) == 1 else block.axes
    block.expand()
