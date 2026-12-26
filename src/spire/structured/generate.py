"""Indexed occurrences of one shared component definition."""
from dataclasses import dataclass
from itertools import product
from math import prod

from spire.component import Definition


@dataclass(frozen=True, eq=False)
class Family:
    """Identity shared by a family. No references back to potentially pruned members."""
    shape: tuple[int, ...]

    def __post_init__(self):
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("Generate needs positive integer dimensions")

    def indices(self):
        return product(*map(range, self.shape))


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
