"""Lift independent calls over a finite index domain. A scalar call has no indices."""
from spire.hierarchy import instance_sources
from spire.structured.generate import complete_families
from spire.structured.generate_for import position
from .structured import lean


def calls_in_order(order, observed):
    groups = {f: group for f, group in complete_families(order).items()
              if not any(src for inst in group for src in instance_sources(inst, observed))}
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
        self.routes = family.routes if family else {}
        self.axes = [f"j{k}" for k in range(len(shape))]
        self.arrow = "".join(f"Fin {n} → " for n in shape)
        self.lam = "fun " + " ".join(self.axes) + " => " if shape else ""

    def at(self, value, coord=None):
        args = self.axes if coord is None else map(str, coord)
        return f"({value} {' '.join(args)})" if self.axes else value

    def inputs(self, group, visit):
        rows = [[visit(pin) for pin in inst.inputs] for inst in group]
        if not self.routes:
            return self.table(["⟨" + ", ".join(row) + "⟩" if row else "{}" for row in rows])

        lets = "".join(f"    let r{k} := {axis}.val\n" for k, axis in enumerate(self.axes))
        args = [self.table(values, self.routes.get(k)) for k, values in enumerate(zip(*rows))]
        return "\n" + lets + "    ⟨" + ",\n     ".join(args) + "⟩"

    def table(self, values, terms=None):
        if len(set(values)) == 1:
            return values[0]
        keys, args = self.coords, [f"{j}.val" for j in self.axes]
        if terms:
            # Derive the source table from the real pin drivers. A later rewire may
            # split a broadcast. In that case use the per-occurrence table instead.
            sources = {}
            for coord, value in zip(keys, values):
                key = position(terms, coord)
                if sources.setdefault(key, value) != value:
                    break
            else:
                keys, values = zip(*sorted(sources.items()))
                args = list(map(lean, terms))
        cases = [f"      | {', '.join(map(str, ix))} => {v}" for ix, v in zip(keys, values[:-1])]
        default = f"      | {', '.join('_' for _ in args)} => {values[-1]})"
        return "\n".join([f"(match {', '.join(args)} with", *cases, default])
