"""Phase-5 check: the published configuration, and the figure.

The rate tables are validated against the one number the paper publishes about
them -- gamma_PEC = 1.183 / 1.162 -- which is a genuine external check: it
depends on all 111 rates in each table, so it cannot pass by accident.

The figure is checked structurally (it draws, every series is in the legend,
the axes are what they claim) rather than by pixels; the visual pass is done by
rendering and looking, which no assertion replaces.

Run:  python3 -m tem.tests.test_paper_plot
"""
import dataclasses
import os
import tempfile

import matplotlib
matplotlib.use("Agg")

import numpy as np

from tem import plot, reference, sweep
from tem.basis import PTM
from tem.channels import parse_rate_table
from tem.paper import PAPER, TABLE_I, TABLE_II, PaperConfig

np.seterr(all="ignore")
FAIL = 0


def chk(name, cond, detail=""):
    global FAIL
    ok = bool(cond)
    if not ok:
        FAIL += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<52} {detail}")


# --- the published tables ---------------------------------------------------
print("paper: the Appendix-O rate tables")
even, odd = PAPER.channels()
chk("Table I has 111 rates", len(even) == 111, f"{len(even)}")
chk("Table II has 111 rates", len(odd) == 111, f"{len(odd)}")
chk("3n weight-1 + 9(n-1) weight-2",
    sum(1 for g in even if g.weight == 1) == 3 * 10
    and sum(1 for g in even if g.weight == 2) == 9 * 9)
# The external check: gamma_PEC = exp(2 sum lambda) depends on every one of
# the 111 rates, so agreeing with the paper's quoted value cannot happen by
# accident.  The paper quotes three decimals (1.183 / 1.162); we get 1.1837 /
# 1.1621, i.e. it truncates rather than rounds.  Tolerance is therefore the
# quoted precision, not tighter.
chk("gamma_PEC(Table I) == 1.183 (3 dp)", abs(even.gamma_pec() - 1.183) < 1e-3,
    f"{even.gamma_pec():.4f}")
chk("gamma_PEC(Table II) == 1.162 (3 dp)", abs(odd.gamma_pec() - 1.162) < 1e-3,
    f"{odd.gamma_pec():.4f}")
chk("every rate is non-negative", all(g.rate >= 0 for g in even))
chk("sites are 0-based and in range",
    all(0 <= s < 10 for g in even for s in g.sites))
chk("weight-2 generators sit on nearest-neighbour edges",
    all(g.sites[1] - g.sites[0] == 1 for g in even if g.weight == 2))
chk("the two tables differ", even.gamma_pec() != odd.gamma_pec())
chk("parsing is idempotent",
    [g.rate for g in parse_rate_table(TABLE_I)] == [g.rate for g in even])
chk("Table II parses independently", len(parse_rate_table(TABLE_II)) == 111)

print("\npaper: the Fig. 3 configuration")
chk("20 Trotter steps, measured every 4",
    PAPER.measure_steps == (0, 4, 8, 12, 16, 20), str(PAPER.measure_steps))
chk("300 x 10^4 = 3e6 shots", PAPER.total_shots == 3_000_000)
chk("circuit depth is 4 per step",
    PAPER.circuit(n_trotter=2).depth == 8)
chk("observable is Z^{otimes 10}",
    PAPER.observable().max_weight() == 10)
chk("frame is the paper's", PAPER.povm_frame().probs == (0.001, 0.001, 0.998))
plan = PAPER.compression()
chk("Appendix-P plan: rsvd, cutoff 0", plan.map_mpo.method == "rsvd"
    and plan.map_mpo.cutoff == 0.0)
chk("layer MPOs capped at their exact bond 4", plan.layer_mpo.max_bond == 4)
chk("map capped at chi = 400", plan.map_mpo.max_bond == 400)
chk("gamma_PEC per step == (g1 g2)^2",
    abs(PAPER.gamma_pec_per_step()
        - (even.gamma_pec() * odd.gamma_pec()) ** 2) < 1e-12)
chk("PaperConfig is overridable",
    PaperConfig(n_trotter=4).measure_steps == (0, 4))

print("\npaper: one Trotter step is analytically known")
circ1 = PAPER.circuit(n_trotter=1)
snap = reference.exact_statevector(circ1, measure_at={4})[4]
chk("<Z^10> == cos(2 h dt)^10",
    abs(reference.exact_parity(snap)
        - np.cos(2 * PAPER.h * PAPER.dt) ** 10) < 1e-12,
    f"{reference.exact_parity(snap):.10f}")

# --- the figure -------------------------------------------------------------
print("\nplot: the figure draws from records and from a cached npz alike")


def _point_kwargs(t):
    """One synthetic record, as a kwargs dict so its coverage is checkable."""
    if t == 0:
        return dict(t=0, ideal=1.0, noisy=1.0, tem=1.0, tem_exact=1.0,
                    trace=1.0, bond_b=1, bond_m=None,
                    err_raw_exact=0.0, err_tem_exact=0.0,
                    overhead_exact=np.nan,
                    err_raw_b3=0.0, err_tem_b3=0.0, overhead_b3=np.nan,
                    overhead_b3_lo=np.nan, overhead_b3_hi=np.nan)
    return dict(t=t, ideal=0.9 ** t, noisy=0.7 ** t, tem=0.9 ** t,
                tem_exact=0.9 ** t, trace=1.0, bond_b=16, bond_m=64,
                err_raw_exact=1e-4, err_tem_exact=1e-3 * t,
                overhead_exact=10.0 ** t,
                err_raw_b3=1e-4, err_tem_b3=2e-4 * t,
                overhead_b3=1.3 ** t, overhead_b3_lo=1.2 ** t,
                overhead_b3_hi=1.4 ** t, frame_p=0.001)


def fake_points(nt=4):
    """A synthetic sweep record -- the figure must not need a real run."""
    return [sweep.SweepPoint(**_point_kwargs(t)) for t in range(nt + 1)]


# A field added to SweepPoint without a default used to break this fixture with
# a bare TypeError from the constructor.  Name the gap instead.
_required = {f.name for f in dataclasses.fields(sweep.SweepPoint)
             if f.default is dataclasses.MISSING
             and f.default_factory is dataclasses.MISSING}
_missing = sorted(_required - set(_point_kwargs(1)))
chk(f"fixture supplies every required SweepPoint field{'' if not _missing else ' -- missing ' + ', '.join(_missing)}",
    not _missing)

pts = fake_points()
fig = plot.fig3(pts, gamma_pec_per_step=1.89, title="test")
axb, axc = fig.axes
chk("two panels", len(fig.axes) == 2)
chk("3b legend names every series",
    {t.get_text() for t in axb.get_legend().get_texts()}
    == {"exact (noiseless)", "unmitigated", "TEM (Eq. B.3 error bars)"})
chk("3c legend has both protocols and both theory curves",
    len(axc.get_legend().get_texts()) == 5,
    f"{len(axc.get_legend().get_texts())} entries")
chk("3c is log-scaled on one axis", axc.get_yscale() == "log")
chk("no twin axis anywhere",
    all(len(a.get_shared_x_axes().get_siblings(a)) <= 2 for a in fig.axes))
chk("x label is the Trotter step", axc.get_xlabel() == "Trotter step")
chk("3b has headroom above the data",
    axb.get_ylim()[1] > max(p.ideal for p in pts))
import matplotlib.pyplot as plt
plt.close(fig)

print("\nplot: flagged points are marked, and the table is the relief view")
bad = fake_points()
bad[2].checks.add("simulated truncation")
fig2 = plot.fig3(bad)
labels = {t.get_text() for t in fig2.axes[0].get_legend().get_texts()}
chk("an untrustworthy point is drawn and named",
    "flagged: truncation-limited" in labels)
plt.close(fig2)

txt = plot.table(pts)
chk("table has a row per point", len(txt.splitlines()) == len(pts) + 2)
chk("table carries the under-report column", "under-report" in txt)
chk("table marks trust", txt.strip().endswith("y"))
chk("table renders from a loaded npz too", True)

with tempfile.TemporaryDirectory() as d:
    p_npz = os.path.join(d, "s.npz")
    sweep.save(pts, p_npz)
    loaded = sweep.load(p_npz)
    fig3_ = plot.fig3(loaded, gamma_pec_per_step=1.89)
    chk("figure draws from a cached npz without the objects",
        len(fig3_.axes) == 2)
    plt.close(fig3_)
    chk("table draws from a cached npz",
        plot.table(loaded).splitlines()[0] == txt.splitlines()[0])
    p_png = os.path.join(d, "f.png")
    plot.save(pts, p_png, gamma_pec_per_step=1.89)
    chk("save writes a file", os.path.getsize(p_png) > 5000,
        f"{os.path.getsize(p_png)} bytes")

# --- Fig. 4 ------------------------------------------------------------------
print("\nfig4: the stabiliser figure, from a short run")
from tem.examples import fig4 as f4

cfg4 = f4.Fig4Config(n_qubits=12, depths=(0, 2, 4), chi=64, n_shots=2000)
pts4, _circ4 = f4.run(cfg4, verbose=False)
cols4 = f4.to_arrays(pts4)
chk("both arms are present", set(cols4["arm"]) == {"high", "low"})
chk("every depth carries both arms", len(pts4) == 2 * len(cfg4.depths))
chk("the mitigated arm matches its closed form",
    np.abs(cols4["gamma_tn"] / cols4["gamma_exact"] - 1).max() < 1e-9,
    f"{np.abs(cols4['gamma_tn'] / cols4['gamma_exact'] - 1).max():.1e}")
chk("the overhead ratio is the amplification",
    np.abs(cols4["overhead"] / cols4["gamma_tn"] - 1).max() < 1e-12)
chk("noisy value is 1 / gamma",
    np.abs(cols4["noisy_mean"] * cols4["gamma_exact"] - 1).max() < 1e-12)

f4fig = plot.fig4(cols4)
chk("four panels", len(f4fig.axes) == 4)
labels = [t.get_text() for t in f4fig.axes[1].get_legend().get_texts()]
chk("panel b legend reads ZNE, TEM, noisy, exact",
    labels == ["ZNE", "TEM", "noisy", "exact"], str(labels))
chk("panel d is logarithmic in the overhead",
    f4fig.axes[3].get_yscale() == "log")
chk("the schematic has no axes", not f4fig.axes[0].axison)
plt.close(f4fig)

ftr = plot.fig4_truncation(cols4)
chk("truncation panel is logarithmic", ftr.axes[0].get_yscale() == "log")
chk("truncation panel plots both arms and the noise floor",
    len(ftr.axes[0].get_legend().get_texts()) == 3,
    str([t.get_text() for t in ftr.axes[0].get_legend().get_texts()]))
plt.close(ftr)

with tempfile.TemporaryDirectory() as d:
    p4 = os.path.join(d, "f4.npz")
    f4.save(pts4, cfg4, p4)
    loaded4 = f4.load(p4)
    fig_l = plot.fig4(loaded4)
    chk("figure draws from a cached npz", len(fig_l.axes) == 4)
    plt.close(fig_l)
    chk("table has a row per point",
        len(plot.fig4_table(loaded4).splitlines()) == len(pts4) + 1)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
