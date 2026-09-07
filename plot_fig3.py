"""Fig. 3b / 3c of arXiv:2307.11740, with the overhead panel split into what
the paper's estimator reports and what the variance actually is.

Reads the cached outputs rather than re-running anything:
    TEM_fig3_*_mpo.npz         the sweep (dynamics, tuned-frame error bars)
    TEM_fig3_*_mpo_pauli.npz   the Pauli-weight readout, per step
    B3_study_N*_chi*.npz       the exact nested Eq. (B.3) simulation

Panel c carries four curves.  sqrt(gamma_PEC^t) is the paper's prediction and
gamma_PEC^t is the PEC reference it is beating.  The Eq. (B.3) band is what a
Q = 300 protocol reports -- it lands on the prediction, reproducing Fig. 3c.
The exact curve is the same quantity computed without sampling the basis, and
it leaves the plot: with p_x = p_y = 0.001 the estimator never draws the
configurations that carry the variance.  The tuned-frame points are our
per-step re-optimised frame, which moves B's weight out of the amplified
region instead of failing to sample it.
"""

import os, sys
import numpy as np
import matplotlib.pyplot as plt

os.environ["TEM_IMPORT_ONLY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tem_mpo_SPL_TN as tem          # noqa: E402

STEM = f"TEM_fig3_obs2_N{tem.NQUBITS}_T{tem.N_TROTTER}_chi{tem.COMPRESS_BOND}_mpo"
sw = np.load(STEM + ".npz")
# The sweep now records both estimators itself, so the figure is driven by a
# single file: err_*_b3 / overhead_b3* are the paper's Eq. (B.3), err_*_ex /
# overhead_ex are the exact contracted variance.
m = sw["t"] > 0
b3 = {"t": sw["t"][m],
      "b3_overhead_med": sw["overhead_b3"][m],
      "b3_overhead_lo": sw["overhead_b3_lo"][m],
      "b3_overhead_hi": sw["overhead_b3_hi"][m],
      "true_overhead": sw["overhead_ex"][m]}
pwd = np.load(STEM + "_pauli.npz") if os.path.exists(STEM + "_pauli.npz") else None

g_step = (tem.gamma_pec(tem.gens_even) * tem.gamma_pec(tem.gens_odd)) ** 2
t = sw["t"]

fig, (axb, axc, axd) = plt.subplots(
    3, 1, figsize=(8.4, 9.6), sharex=True,
    gridspec_kw={"height_ratios": [1.75, 1.15, 0.85]})

# --- Fig. 3b: the dynamics -------------------------------------------------
axb.plot(t, sw["ideal"], "o-", color="#111827", ms=5, lw=1.4, label="exact")
axb.plot(t, sw["noisy"], "s--", color="#dc2626", ms=5, lw=1.4,
         label="unmitigated")
axb.errorbar(t, sw["obs"], yerr=sw["err_tem_b3"], fmt="^-", color="#2563eb",
             ms=5, lw=1.4, capsize=3, label="TEM, Eq. (B.3) error bars")
axb.axhline(0.0, color="#9ca3af", lw=0.7)
axb.set_ylabel(rf"$\langle {tem.OBSERVABLE_LABEL.strip('$')} \rangle$")
axb.set_title(f"TFIM Trotter, $n={tem.NQUBITS}$, $\\chi={tem.COMPRESS_BOND}$, "
              f"$S=3\\times10^6$, frame $(10^{{-3}},10^{{-3}},0.998)$ fixed",
              fontsize=11)
axb.grid(alpha=0.25)
axb.legend(fontsize=9)
axb.text(0.0, 1.015, "(b)", transform=axb.transAxes, fontsize=11,
         fontweight="bold", va="bottom")

# --- Fig. 3c: the overhead as the paper's protocol reports it ---------------
# This panel reproduces Fig. 3c.  The Eq. (B.3) band and the theory line agree
# because the part of the variance a Q=300 draw can see is exactly the part
# that scales as sqrt(gamma_PEC).
tt = np.linspace(max(t.min(), 0.5), t.max(), 200)
tb = b3["t"]
axc.plot(tt, g_step ** (tt / 2.0), "-", color="#16a34a", lw=1.4,
         label=r"$\sqrt{\gamma_{\rm PEC}^t}$  (paper prediction)")
axc.plot(tt, g_step ** tt, "-", color="#93c5fd", lw=1.4,
         label=r"$\gamma_{\rm PEC}^t$  (PEC reference)")
axc.fill_between(tb, b3["b3_overhead_lo"], b3["b3_overhead_hi"],
                 color="#f59e0b", alpha=0.35, lw=0)
axc.plot(tb, b3["b3_overhead_med"], "o-", color="#b45309", ms=5, lw=1.6,
         label=r"Eq. (B.3), $Q{=}300$  (median, 5–95%)")
axc.set_yscale("log")
axc.set_ylabel("overhead as reported")
axc.grid(alpha=0.25, which="both")
axc.legend(fontsize=8.5, loc="upper left", framealpha=0.92)
axc.text(0.0, 1.015, "(c)", transform=axc.transAxes, fontsize=11,
         fontweight="bold", va="bottom")

# --- The gap: what the variance actually is under the paper's own frame ----
axd.plot(tb, b3["true_overhead"], "D-", color="#dc2626", ms=5, lw=1.6,
         label=r"exact $\sqrt{{\rm Var}[\xi]}$ ratio, frame $(10^{-3},10^{-3},0.998)$")
axd.plot(tb, b3["true_overhead"] / b3["b3_overhead_med"], "v:",
         color="#7c3aed", ms=5, lw=1.4, label="under-report factor")
axd.axhline(1.0, color="#9ca3af", lw=0.8)
axd.set_yscale("log")
axd.set_xlabel("Trotter step")
axd.set_ylabel("overhead / factor")
axd.grid(alpha=0.25, which="both")
axd.legend(fontsize=8.5, loc="upper left", framealpha=0.92)
axd.text(0.0, 1.015, "(d)", transform=axd.transAxes, fontsize=11,
         fontweight="bold", va="bottom")

plt.tight_layout()
out = STEM + "_b3.pdf"
plt.savefig(out, dpi=300)
print(f"Saved {out}")
print(f"\n  step   B.3 median   5-95%              exact(paper frame)   tuned")
for i, ti in enumerate(tb):
    j = int(np.where(t == ti)[0][0])
    print(f"  {int(ti):>4}   {b3['b3_overhead_med'][i]:10.3f}   "
          f"{b3['b3_overhead_lo'][i]:.3f}-{b3['b3_overhead_hi'][i]:<10.3f} "
          f"{b3['true_overhead'][i]:18.4e}   {sw['overhead'][j]:6.2f}")
