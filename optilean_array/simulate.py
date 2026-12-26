"""Cycle test of the Spire mesh against independent signed integer matrix products."""
import argparse
from itertools import product
import random

from spire import Simulator
from mesh import Mesh, N


def words(matrix, bits):
    """Each tile has 16 addresses, each selecting four consecutive elements of one row."""
    mask = (1 << bits) - 1
    return [sum((row[j + i] & mask) << (bits * i) for i in range(4)) for row in matrix for j in (0, 4)]


def simulate(seed, rtl):
    rng = random.Random(seed)
    ir = Mesh().to_ir()
    sim = Simulator(ir)
    samples = []
    sim.reset().deassert_reset()
    coords = list(product(range(N), repeat=2))
    x, w, y, want = {}, {}, {}, {}
    for p in coords:
        a, b = [[[rng.randrange(-8, 8) for _ in range(8)] for _ in range(8)] for _ in range(2)]
        ab = [[sum(a[i][k] * b[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
        x[p], w[p], y[p], want[p] = words(a, 4), words(b, 4), [None] * 16, words(ab, 11)

    done, last = {}, {}
    for t in range(917):
        o = sim.peek_outputs()
        for p in coords:
            if o[f"done_{p[0]}_{p[1]}"]:
                done.setdefault(p, t)
            assert p not in done or o[f"done_{p[0]}_{p[1]}"], (p, "done dropped", t)
            if t == 888:
                assert p in done, (p, "late")
            if t >= done.get(p, 888) + 28:
                assert y[p] == want[p], (t, p, y[p], want[p])
        for k in range(N):
            sim.set(f"xr_data_{k}", x[k, o[f"xq_hop_{k}"]][o[f"xq_addr_{k}"]])
            sim.set(f"wr_data_{k}", w[o[f"wq_hop_{k}"], k][o[f"wq_addr_{k}"]])
            if t < 916 and o[f"yw_valid_{k}"]:
                p = k, 3 - o[f"yw_hop_{k}"]
                y[p][o[f"yw_addr_{k}"]] = o[f"yw_data_{k}"]
                last[p] = t + 1
        if rtl:
            samples.append((sim.peek_inputs(), o))
        if t < 916:
            sim.step()
    print(f"PASS seed={seed}, 16 products, 256 words, latest done={max(done.values())}, "
          f"last Y delivery={max(last.values())}, checked through cycle 916")

    if rtl:
        from rtl_test import compare
        compare(ir, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", action="store_true", help="also run Icarus Verilog")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    simulate(args.seed, args.rtl)
