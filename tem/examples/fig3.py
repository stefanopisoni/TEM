"""The Fig. 3 pipeline, expressed entirely through the package.

Run:  python3 -m tem.examples.fig3 [--n 4] [--steps 2] [--chi 64]

Defaults are deliberately small.  Cost is dominated by building M^dag, which
grows steeply with chi and depth -- the paper's n=10, 5-step, chi=400 run takes
about half an hour, almost all of it in that one construction.

This is the shape ``reproduce_fig3_full.py`` should take once the monolith is
retired: no module-level configuration, no import-time work, every choice a
value that is passed in and recorded alongside the result.
"""
import argparse

import numpy as np

from tem import channels, circuit, observable, povm, reference, sweep
from tem.basis import PTM
from tem.compress import legacy_core, paper_appendix_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--chi", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--b3-runs", type=int, default=50)
    ap.add_argument("--tune-frame", action="store_true")
    ap.add_argument("--paper-compression", action="store_true",
                    help="rsvd with cutoff 0, exact-bond layer MPOs (App. P)")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    even = channels.appendix_o_generators(a.n, rng)
    odd = channels.appendix_o_generators(a.n, rng)
    circ = circuit.tfim_trotter(a.n, a.steps, 1.0, 0.5236, 0.5, even, odd)
    obs = observable.global_z(a.n)
    plan = (paper_appendix_p(a.chi) if a.paper_compression
            else legacy_core(a.chi, cutoff=0.0))

    print(f"circuit: {circ}   observable: {obs.label}")
    print(f"noise:   even {even}\n         odd  {odd}")
    print(f"compression plan:\n{plan.summary()}\n")

    cfg = sweep.SweepConfig(circuit=circ, observable=obs, plan=plan, rep=PTM,
                            frame=povm.paper_frame(), tune_frame=a.tune_frame,
                            b3_runs=a.b3_runs, seed=a.seed)
    points = sweep.trotter_sweep(cfg)

    # Independent check of the ideal arm: a dense, approximation-free simulation.
    print("\nideal arm vs dense statevector (no tensor-network approximation):")
    snaps = reference.exact_statevector(
        circ, measure_at={p.t * cfg.sublayers_per_step for p in points})
    for p in points:
        li = p.t * cfg.sublayers_per_step
        if li in snaps:
            d = abs(p.ideal - reference.exact_parity(snaps[li]))
            print(f"  t={p.t}: |MPS - dense| = {d:.2e}")

    print("\nthe two error protocols:")
    print(f"  {'t':>3} {'overhead (B.3)':>16} {'overhead (exact)':>18} "
          f"{'under-report':>14}")
    for p in points[1:]:
        ratio = p.overhead_exact / p.overhead_b3 if p.overhead_b3 else np.nan
        print(f"  {p.t:>3} {p.overhead_b3:>16.3f} {p.overhead_exact:>18.4e} "
              f"{ratio:>14.2e}")

    bad = [p.t for p in points if not p.trustworthy]
    print(f"\nuntrustworthy steps: {bad if bad else 'none'}")
    if a.save:
        print("saved:", sweep.save(points, a.save))


if __name__ == "__main__":
    main()
