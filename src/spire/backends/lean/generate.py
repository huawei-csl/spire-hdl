"""Lift independent calls over a finite index domain. A scalar call has no indices."""
from spire.hierarchy import instance_sources
from spire.structured.generate import complete_families


def calls_in_order(order):
    groups = {f: group for f, group in complete_families(order).items()
              if not any(src for inst in group for src in instance_sources(inst))}
    emitted = set()
    for inst in order:
        family = inst.generated and inst.generated[0]
        if family not in groups:
            yield Domain(None), [inst]
        elif family not in emitted:
            emitted.add(family)
            yield Domain(family), groups[family]


class Domain:
    def __init__(self, family):
        shape = family.shape if family else ()
        self.coords = list(family.indices()) if family else [()]
        self.axes = [f"j{k}" for k in range(len(shape))]
        self.arrow = "".join(f"Fin {n} → " for n in shape)
        self.lam = "fun " + " ".join(self.axes) + " => " if shape else ""

    def at(self, value, coord=None):
        args = self.axes if coord is None else map(str, coord)
        return f"({value} {' '.join(args)})" if self.axes else value

    def table(self, values):
        if len(values) == 1:
            return values[0]
        args = ", ".join(f"{j}.val" for j in self.axes)
        cases = [f"    | {', '.join(map(str, ix))} => {v}" for ix, v in zip(self.coords, values[:-1])]
        return "\n".join([f"match {args} with", *cases, f"    | {', '.join('_' for _ in self.axes)} => {values[-1]}"])
