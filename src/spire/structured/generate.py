"""Indexed occurrences of one shared component definition."""
from dataclasses import dataclass, field
from itertools import product
from math import prod

from spire.component import Definition
from .symbolic import Term


@dataclass(frozen=True, eq=False)
class Family:
    """Identity shared by a family. No references back to potentially pruned members."""
    shape: tuple[int, ...]
    routes: dict[int, tuple[Term, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("Generate needs positive integer dimensions")

        for terms in self.routes.values():
            validate_indices(terms, len(self.shape))

    def indices(self):
        return product(*map(range, self.shape))


def validate_indices(terms, rank, axes=None):
    """Only natural-number coordinate operations can cross the proof boundary."""
    def valid(t):
        if not isinstance(t, Term):
            return False
        match t.op, t.args:
            case "var", (name,):
                if axes is not None:
                    return any(t is axis.term for axis in axes)
                return name in {f"r{k}" for k in range(rank)}
            case "lit", (n,):
                return type(n) is int and n >= 0
            case ("add" | "mul" | "div" | "mod"), (x, y):
                return valid(x) and valid(y)
        return False

    if not terms or not all(map(valid, terms)):
        raise ValueError("Invalid GenerateFor index expression")


class Generate:
    """Generate((rows, cols), Block.define(...))[r, c] is an ordinary instance."""

    def __init__(self, shape, definition: Definition):
        if not isinstance(definition, Definition):
            raise TypeError("Generate expects a definition from Component.define()")
        self._family = Family(shape if isinstance(shape, tuple) else (shape,))
        self._members = {}
        for offset, coord in enumerate(self.indices()):
            child = definition()
            child._instance.generated = self._family, offset
            self._members[coord] = child

    def indices(self):
        return self._family.indices()

    def __getitem__(self, coord):
        key = coord if isinstance(coord, tuple) else (coord,)
        if any(type(i) is not int for i in key):
            raise TypeError("Generate indices must be integers")
        if key not in self._members:
            raise IndexError(coord)
        return self._members[key]


def complete_families(instances):
    """Recover row-major order independently of output traversal and scheduling."""
    groups = {}
    for inst in instances:
        if inst.generated:
            family, offset = inst.generated
            groups.setdefault(family, {})[offset] = inst
    return {f: [group[i] for i in range(len(group))] for f, group in groups.items() if len(group) == prod(f.shape)}
