# Simulation benchmark: implementation graph vs `model()` under `build_context`

`tools/bench_model_sim.py` times the matmul-accumulate cores built two ways: as their implementation `elaborate()` graph and,
under `build_context(variant="model")`, as their `model()` — one `*` and one `+` per term. Both cores (per-product
and fused compressor tree) carry the same model, so it is also the differential reference between the two
implementations. Every run is checked against the numpy reference; the emitted Verilog is asserted byte-identical
with and without a `model()` on the class.

Setup: branch `feat/build-context` at `9490682` (Lean tier + `origin/main` v0.4.0) with the uncommitted
`VerifiedComponent` work; Python 3.12.12, one core of an AMD EPYC 7543; 8-bit two's complement, SInt carriers.

```bash
PYTHONPATH=src python tools/bench_model_sim.py --dim 4 --vectors 20
PYTHONPATH=src python tools/bench_model_sim.py --dim 8 --vectors 5
```

Columns: `construct` = Python graph construction (`Cls(cfg)` inside the context), `lower` = `Simulator()` incl.
`to_netlist()`, `run` = all vectors, `speedup` = impl run / model run, `incl. build` = the same ratio over
construct + lower + run.

## 4x4x4, 20 vectors

| core | graph | signals | construct [s] | lower [s] | run [s] | per vector [ms] | speedup | incl. build |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain | impl  | 43056 | 0.310 | 0.586 | 5.128 | 256.40 | 1.0x | 1.0x |
| plain | model | 144 | 0.002 | 0.002 | 0.011 | 0.57 | 449.7x | 408.0x |
| fused | impl  | 38530 | 0.375 | 0.511 | 3.733 | 186.63 | 1.0x | 1.0x |
| fused | model | 144 | 0.001 | 0.002 | 0.011 | 0.55 | 337.5x | 326.1x |

## 8x8x8, 5 vectors

| core | graph | signals | construct [s] | lower [s] | run [s] | per vector [ms] | speedup | incl. build |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain | impl  | 344768 | 2.929 | 13.109 | 16.416 | 3283.23 | 1.0x | 1.0x |
| plain | model | 832 | 0.008 | 0.016 | 0.021 | 4.14 | 793.4x | 729.0x |
| fused | impl  | 302402 | 3.846 | 9.610 | 14.295 | 2859.09 | 1.0x | 1.0x |
| fused | model | 832 | 0.008 | 0.016 | 0.021 | 4.17 | 685.9x | 624.7x |

The model runs total 11 ms and 21 ms, so run speedups vary by tens of percent between runs (e.g. 450x vs 540x for
plain 4x4 across repeats). The whole-run column is the stable statement: under `variant="model"` the implementation graph
is never constructed or lowered, so the 0.3–3 s of construction and 0.5–13 s of lowering disappear.

## Comparison with the `feat/model-sim` report (dual-driver `model()`)

`inputs/model-sim-feature/spire_model_sim_report.html`, same cores, same vector counts, different machine. That
implementation kept both graphs on one instance and selected with `Simulator(comp, model=True)`, so the implementation graph
was still built and lowered in model mode — the report lists that as a follow-up.

| core, size | metric | report | this branch |
|---|---|---:|---:|
| plain 4x4 | impl per vector  | 364.11 ms | 256.40 ms |
| plain 4x4 | model per vector | 0.77 ms | 0.57 ms |
| plain 4x4 | run speedup | 470.3x | 449.7x |
| plain 4x4 | incl. build | 17.2x | 408.0x |
| fused 4x4 | impl per vector  | 240.74 ms | 186.63 ms |
| fused 4x4 | model per vector | 1.01 ms | 0.55 ms |
| fused 4x4 | run speedup | 237.2x | 337.5x |
| fused 4x4 | incl. build | 17.7x | 326.1x |
| plain 8x8 | impl per vector  | 2901.10 ms | 3283.23 ms |
| plain 8x8 | model per vector | 5.12 ms | 4.14 ms |
| plain 8x8 | run speedup | 566.8x | 793.4x |
| plain 8x8 | incl. build | 3.7x | 729.0x |
| fused 8x8 | impl per vector  | 3357.10 ms | 2859.09 ms |
| fused 8x8 | model per vector | 5.40 ms | 4.17 ms |
| fused 8x8 | run speedup | 622.0x | 685.9x |
| fused 8x8 | incl. build | 10.8x | 624.7x |

Report build times (construction + lowering, both modes built the implementation graph): plain 4x4 0.706 s impl / 0.449 s
model; fused 4x4 0.651 / 0.289; plain 8x8 14.288 / 7.857; fused 8x8 11.163 / 2.564.

## Why per-vector speed is the same: three graphs side by side

Measured before this branch existed, on the `feat/model-sim` submodule state: the dual-driver model (`Simulator(comp,
model=True)`) against a class whose `elaborate()` *is* the model body — i.e. the single graph `build()` constructs
under `variant="model"`. Same simulator, same 144 / 832 signals, same vectors, all checked against numpy.

| core, size | graph | signals | construct + lower [s] | per vector [ms] | run speedup | total speedup |
|---|---|---:|---:|---:|---:|---:|
| plain 4x4 | impl  | 28704 | 0.86 | 432.94 | 1x | 1.0x |
| plain 4x4 | dual-driver | 144 | 0.64 | 0.55 | 785x | 14.6x |
| plain 4x4 | single-graph | 144 | 0.003 | 0.70 | 619x | 561.6x |
| fused 4x4 | impl  | 25504 | 1.03 | 156.37 | 1x | 1.0x |
| fused 4x4 | dual-driver | 144 | 0.68 | 0.56 | 277x | 6.0x |
| fused 4x4 | single-graph | 144 | 0.003 | 0.56 | 281x | 299.9x |
| plain 8x8 | impl  | 229760 | 12.96 | 2101.79 | 1x | 1.0x |
| plain 8x8 | dual-driver | 832 | 9.92 | 4.20 | 500x | 2.4x |
| plain 8x8 | single-graph | 832 | 0.075 | 4.14 | 508x | 247.1x |
| fused 8x8 | impl  | 200768 | 12.16 | 1823.10 | 1x | 1.0x |
| fused 8x8 | dual-driver | 832 | 8.53 | 4.21 | 433x | 2.5x |
| fused 8x8 | single-graph | 832 | 0.073 | 4.12 | 442x | 227.1x |

(The exact signal counts differ from the tables above because that Spire state predates the `origin/main` merge.)
Dual-driver and single-graph are within timer noise per vector; only construction differs.
