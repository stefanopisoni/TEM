"""Run the paper's Eq. (B.3) estimator against the exact variance, per step.

Rebuilds the noisy state by forward evolution (seconds) and loads vec(B) from
the sweep's cache (build_M_dag_mpo is minutes), so this is cheap to iterate on.
"""

import os, sys
import numpy as np

os.environ["TEM_IMPORT_ONLY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quimb.tensor as qtn                 # noqa: E402
import test_tem_mpo_SPL_TN as tem          # noqa: E402
import b3_protocol as b3                   # noqa: E402

N = tem.NQUBITS
CHI = tem.COMPRESS_BOND
FRAME = tem.PAPER_FRAME
S = tem.PAPER_SHOTS
Q, M = tem.PAPER_Q, 10_000
N_RUNS = int(os.environ.get("B3_RUNS", 300))
STEPS = [int(s) for s in os.environ.get("B3_STEPS", "1,2,3").split(",")]

tem.PI, tem.DUAL = tem.build_povm_frame("pauli", FRAME)
tem.N_OUTCOMES = len(tem.PI)

print(f"Eq. (B.3) study: N={N}, chi={CHI}, frame={FRAME}, "
      f"Q={Q}, M={M:,}, {N_RUNS} simulated runs\n")

state = tem.vec_zero_state_mps(N)
rows = []
for t in range(1, max(STEPS) + 1):
    for L in tem.LAYERS[(t - 1) * tem.SUBLAYERS_PER_STEP: t * tem.SUBLAYERS_PER_STEP]:
        tem.apply_ops_forward(state, L["ops"], CHI)
        state = tem.apply_noise_sweep(state, L["gens"], N, CHI)
    if t not in STEPS:
        continue
    path = f"cache/vecB_N{N}_chi{CHI}_{tem.REPRESENTATION}_t{t}.npz"
    if not os.path.exists(path):
        print(f"  step {t}: no cached vec(B) at {path} -- skipped")
        continue
    f = np.load(path)
    vB = qtn.MatrixProductState([f[f"s{q}"] for q in range(N)], shape="lrp")

    A_pi, _ = tem.build_povm_sampler(state, N)
    BT_raw = tem.build_xi_kernel(tem.vec_A, N)
    BT_tem = tem.build_xi_kernel(vB, N)

    # exact reference: Eq. (B.1) with the variance contracted, not sampled
    m1r, m2r = tem.exact_xi_moments(A_pi, BT_raw, N)
    m1t, m2t = tem.exact_xi_moments(A_pi, BT_tem, N)
    sd_raw = np.sqrt(max(m2r.real - m1r.real ** 2, 0.0))
    sd_tem = np.sqrt(max(m2t.real - m1t.real ** 2, 0.0))
    true_raw, true_tem = sd_raw / np.sqrt(S), sd_tem / np.sqrt(S)

    # consistency: the rebuilt state must reproduce the sweep's TEM value
    print(f"step {t}:  Tr[B rho] = {m1t.real:+.6f}   |B| = {vB.max_bond()}   "
          f"Tr[rho] = {tem.expect_B_rho_tn(tem.vec_I_mps, state, N).real:.6f}")

    r = b3.study_overhead(A_pi, BT_raw, BT_tem, N, FRAME,
                          Q=Q, M=M, n_runs=N_RUNS, seed=100 + t)
    o = r["overhead"]
    pct = np.percentile(o, [5, 50, 95])
    print(f"   Eq.(B.1) exact : err_raw {true_raw:.3e}  err_tem {true_tem:.3e}"
          f"  overhead {sd_tem / sd_raw:.4e}")
    print(f"   Eq.(B.3) sim   : err_tem median {np.median(r['err_tem']):.3e}"
          f"  overhead median {pct[1]:.3f}  [5-95%: {pct[0]:.3f}-{pct[2]:.3f}]"
          f"  max {o.max():.3f}")
    print(f"   under-report   : x{(sd_tem / sd_raw) / pct[1]:.3e}"
          f"   ({r['n_contractions']} contractions, "
          f"max x/y letters seen in a run: {r['xy_max'].max()})")
    frac = np.bincount(r["xy_max"], minlength=4)[:4] / len(r["xy_max"])
    print(f"   runs by max x/y letters drawn: "
          + "  ".join(f"{k}:{v:.3f}" for k, v in enumerate(frac) if v > 0))
    rows.append({"t": t, "true_overhead": sd_tem / sd_raw,
                 "b3_overhead_med": pct[1], "b3_overhead_lo": pct[0],
                 "b3_overhead_hi": pct[2], "true_err_tem": true_tem,
                 "b3_err_tem_med": float(np.median(r["err_tem"])),
                 "true_err_raw": true_raw,
                 "b3_err_raw_med": float(np.median(r["err_raw"]))})
    print()

if rows:
    # Merge with any steps computed by an earlier invocation: each step costs
    # tens of conditional contractions at bond 400, so results accumulate
    # across runs rather than being recomputed.
    out = f"B3_study_N{N}_chi{CHI}.npz"
    merged = {r["t"]: r for r in rows}
    if os.path.exists(out):
        prev = np.load(out)
        for i, ti in enumerate(prev["t"]):
            merged.setdefault(float(ti),
                              {k: float(prev[k][i]) for k in prev.files})
    keys = list(rows[0])
    ts = sorted(merged)
    np.savez(out, **{k: np.array([merged[ti][k] for ti in ts], dtype=float)
                     for k in keys})
    print(f"Saved {out}  (steps {[int(x) for x in ts]})")
