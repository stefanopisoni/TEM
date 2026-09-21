"""Reproduce Fig. 3 of arXiv:2307.11740, entirely through the package.

    python3 -m tem.examples.reproduce_fig3 --validate
    python3 -m tem.examples.reproduce_fig3 --run
    python3 -m tem.examples.reproduce_fig3 --replot cached.npz

Every experiment-level choice is the paper's, taken from :mod:`tem.paper`:
the published 111-rate tables, 20 Trotter steps of the Fig. 3(a) circuit,
the fixed (0.001, 0.001, 0.998) frame, Q = 300 x M = 10^4 shots scored by
Eq. (B.3), and Appendix-P compression at chi <= 400.

Importing this module does nothing; the run is expensive and explicit.  What
cannot be matched is the Monte-Carlo seed, which the paper does not publish.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

np.seterr(all="ignore")   # Accelerate emits spurious matmul warnings here

from tem import diagnostics as diag
from tem import plot, reference, sweep
from tem.basis import BLAS_NAME, PTM
from tem.paper import PAPER
from tem.povm import PauliFrame


def validate(steps=2, small_n=4, small_chi=256):
    """Cheap checks that the paper configuration is wired up correctly.

    Each check is run at a size where it can actually be decided:

      * the published tables and the Fig. 3 configuration, at n = 10 -- these
        are arithmetic on the rates and cost nothing;
      * the analytic one-step value, at n = 10, against a dense state vector;
      * that the TN pipeline recovers the ideal value, at n = 4 with chi = 256.

    The last one is deliberately *not* run at n = 10.  There the mitigation
    map's exact bond is 16^5, so any affordable chi truncates it and "TEM
    recovers the ideal value" is false for reasons that have nothing to do
    with whether the code is wired up correctly.  Testing it at a size where
    the map is exact is the only way to make it mean something.
    """
    print("validating the paper configuration\n", flush=True)
    ok = True

    def chk(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print(f"  {'ok  ' if good else 'FAIL'}  {name:<46} "
              f"{got:.6g}  (want {want:.6g})", flush=True)

    print("  published rate tables (n = 10)")
    even, odd = PAPER.channels()
    # gamma_PEC depends on all 111 rates, so this cannot pass by accident.
    # The paper quotes three decimals and truncates: we get 1.1837 / 1.1621.
    chk("gamma_PEC, even-link noise", even.gamma_pec(), 1.183, 1e-3)
    chk("gamma_PEC, odd-link noise", odd.gamma_pec(), 1.162, 1e-3)
    chk("generators per layer", len(even), 111, 0)
    chk("weight-1 generators (3n)",
        sum(1 for g in even if g.weight == 1), 30, 0)
    chk("weight-2 generators (9(n-1))",
        sum(1 for g in even if g.weight == 2), 81, 0)

    print("\n  Fig. 3 configuration")
    chk("circuit depth per Trotter step",
        PAPER.circuit(n_trotter=1).depth, 4, 0)
    chk("total shots", PAPER.total_shots, 3_000_000, 0)
    chk("observable weight", PAPER.observable().max_weight(), 10, 0)

    print("\n  analytic value, dense reference (n = 10)")
    snap = reference.exact_statevector(PAPER.circuit(n_trotter=1),
                                       measure_at={4})[4]
    chk("<Z^10> after one step vs cos(2 h dt)^10",
        reference.exact_parity(snap),
        np.cos(2 * PAPER.h * PAPER.dt) ** PAPER.n_qubits, 1e-12)

    print(f"\n  TN pipeline, n = {small_n}, chi = {small_chi} "
          f"(map untruncated) ...", flush=True)
    from tem import channels, circuit as ci, observable as obs_mod
    from tem.compress import legacy_core
    rng = np.random.default_rng(0)
    circ = ci.tfim_trotter(small_n, steps, PAPER.h, PAPER.J, PAPER.dt,
                           channels.appendix_o_generators(small_n, rng),
                           channels.appendix_o_generators(small_n, rng))
    cfg = sweep.SweepConfig(circuit=circ, observable=obs_mod.global_z(small_n),
                            plan=legacy_core(small_chi, cutoff=0.0), rep=PTM,
                            frame=PAPER.povm_frame(), b3_runs=10,
                            weight_readout=False)
    pts = sweep.trotter_sweep(cfg, verbose=False)
    dense = reference.exact_statevector(circ, measure_at={p.t * 4 for p in pts})
    for p in pts[1:]:
        chk(f"MPS ideal vs dense state vector, t={p.t}", p.ideal,
            reference.exact_parity(dense[p.t * 4]), 1e-10)
        chk(f"TEM recovers the ideal value, t={p.t}", p.tem, p.ideal, 1e-9)
        chk(f"Tr[rho] == 1, t={p.t}", p.trace, 1.0, 1e-10)
    flagged = [p.t for p in pts if not p.trustworthy]
    print(f"  {'ok  ' if not flagged else 'FAIL'}  "
          f"{'no step flagged as truncation-limited':<46} "
          f"{flagged if flagged else 'none'}", flush=True)
    ok = ok and not flagged

    print("\n" + ("ALL PASS" if ok else "FAILURES"), flush=True)
    return 0 if ok else 1


def parse_steps(spec):
    """``"4,8,12"`` or ``"1:20"`` or ``"every"`` -> a tuple of step indices."""
    if spec in (None, "", "paper"):
        return None                      # PaperConfig.measure_steps
    if spec == "every":
        return "every"
    if ":" in spec:
        lo, hi = (int(x) for x in spec.split(":"))
        return tuple(range(lo, hi + 1))
    return tuple(int(x) for x in spec.split(","))


def run(steps=None, stem="fig3_paper", tune_frame=False, b3_runs=200,
        protocol="conditional", measure_steps=None, q_configs=None,
        shots_per_config=None, frame=None, chi=None, seed=100):
    if not np.issubdtype(PTM.dtype, np.floating):
        raise RuntimeError(
            "The full randomized-SVD run requires real float64 PTMs. "
            f"This NumPy uses {BLAS_NAME!r}; Apple Accelerate's float64 "
            "path is known to fail at depth. Use a macOS OpenBLAS environment "
            "or run on Linux/OpenBLAS."
        )
    steps = steps or PAPER.n_trotter
    chi = chi or PAPER.tem_max_bond
    q_configs = q_configs or PAPER.q_configs
    shots_per_config = shots_per_config or PAPER.shots_per_config
    povm = (PAPER.povm_frame() if frame is None
            else PauliFrame(tuple(float(x) for x in frame)))

    # The paper measures six of twenty steps.  "every" is the exhaustive
    # sweep, which costs ~3.3x more for points the figure does not show.
    if measure_steps == "every":
        ms = None
    elif measure_steps is None:
        ms = tuple(t for t in PAPER.measure_steps if t <= steps)
    else:
        ms = tuple(measure_steps)

    circ = PAPER.circuit(n_trotter=steps)
    plan = PAPER.compression(chi=chi)
    print(f"PTM dtype: {PTM.dtype.name}; BLAS: {BLAS_NAME}")
    print(f"circuit: {circ}\ncompression (Appendix P):\n{plan.summary()}")
    print(f"frame: {povm}   shots: {q_configs * shots_per_config:,} "
          f"= {q_configs} x {shots_per_config}")
    print(f"protocol: {protocol}   measured steps: "
          f"{list(ms) if ms else 'every'}\n")

    cfg = sweep.SweepConfig(
        circuit=circ, observable=PAPER.observable(), plan=plan, rep=PTM,
        frame=povm, tune_frame=tune_frame, measure_steps=ms,
        paper_shots=q_configs * shots_per_config, b3_q=q_configs,
        b3_m=shots_per_config, b3_runs=b3_runs, b3_mode=protocol, seed=seed)

    # Checkpoint after every step: a 20-step run at chi = 400 is too long to
    # lose to a crash, and each step is independently useful.
    done = []

    def checkpoint(p):
        done.append(p)
        sweep.save(done, stem + ".partial.npz", cfg)

    t0 = time.perf_counter()
    pts = sweep.trotter_sweep(cfg, on_point=checkpoint)
    print(f"\ntotal {time.perf_counter() - t0:.0f}s")
    print("\n" + plot.table(pts))
    sweep.save(pts, stem + ".npz", cfg)
    plot.save(pts, stem + ".pdf",
              gamma_pec_per_step=PAPER.gamma_pec_per_step(),
              title=(f"TFIM Trotter, n = {PAPER.n_qubits}, "
                     f"h = {PAPER.h}, J = {PAPER.J}, "
                     rf"$\delta t$ = {PAPER.dt}, $\chi \leq$ "
                     f"{PAPER.tem_max_bond}"))
    print(f"\nsaved {stem}.npz and {stem}.pdf")
    bad = [p.t for p in pts if not p.trustworthy]
    if bad:
        print(f"steps flagged as truncation-limited: {bad}")
    return 0


def replot(path, stem=None):
    data = sweep.load(path)
    print(plot.table(data))
    out = (stem or path.rsplit(".", 1)[0]) + ".pdf"
    plot.save(data, out, gamma_pec_per_step=PAPER.gamma_pec_per_step())
    print("\nsaved", out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--replot", metavar="NPZ")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--stem", default="fig3_paper")
    ap.add_argument("--tune-frame", action="store_true")
    ap.add_argument("--b3-runs", type=int, default=200)
    ap.add_argument("--protocol", default="conditional",
                    choices=("conditional", "fixed-basis", "per-shot"),
                    help="conditional: contract each drawn configuration "
                         "exactly. fixed-basis / per-shot: execute Q x M real "
                         "shots, differing in what is held fixed within a "
                         "configuration")
    ap.add_argument("--measure-steps", default=None,
                    help="'4,8,12', '1:20', 'every', or omit for the paper's")
    ap.add_argument("--q", type=int, default=None,
                    help="basis configurations (paper: 300)")
    ap.add_argument("--shots-per-config", type=int, default=None,
                    help="shots inside each configuration (paper: 10000)")
    ap.add_argument("--frame", default=None,
                    help="'px,py,pz'; omit for the paper's biased frame")
    ap.add_argument("--chi", type=int, default=None)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--validate-chi", type=int, default=256,
                    help="chi for --validate's small-n sweep")
    a = ap.parse_args()
    if a.validate:
        return validate(small_chi=a.validate_chi)
    if a.replot:
        return replot(a.replot, a.stem if a.stem != "fig3_paper" else None)
    frame = ([float(x) for x in a.frame.split(",")] if a.frame else None)
    return run(a.steps, a.stem, a.tune_frame, a.b3_runs,
               protocol=a.protocol, measure_steps=parse_steps(a.measure_steps),
               q_configs=a.q, shots_per_config=a.shots_per_config,
               frame=frame, chi=a.chi, seed=a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
