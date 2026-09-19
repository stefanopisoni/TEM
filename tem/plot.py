"""Fig. 3b / 3c, drawn from a sweep record.

Takes either a list of :class:`tem.sweep.SweepPoint` or the column dict from
``sweep.load`` -- so a cached ``.npz`` can be restyled without re-running the
physics, which at chi = 400 is half an hour.

Encoding, fixed once so the two panels read as one system:

    ink     the ground truth -- the exact curve in 3b, the true overhead in 3c
    blue    what the measurement protocol reports (TEM, and Eq. B.3's overhead)
    orange  the unmitigated arm
    muted   theory reference lines, dashed and directly labelled

Colour therefore follows the *entity*, not the panel: ink is always truth and
blue is always "what the protocol says", which is what makes the central result
legible -- in 3c the blue curve tracks sqrt(gamma_PEC) smoothly while the ink
curve, the same quantity computed exactly, runs away from it.

The two categorical hues are the validated default slots 1 and 2; the pair
passes CVD separation, the normal-vision floor and 3:1 contrast in both light
and dark. They are additionally separated by marker shape and dash, so identity
never rests on colour alone, and every series is in the legend.
"""

from __future__ import annotations

import numpy as np

# Light-mode slots.  Swap for the dark steps (#3987e5 / #d95926) against a dark
# surface; both pairs are validated.
INK = "#3a3a36"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
MUTED = "#8a8980"
GRID = "#d8d7cf"


def _columns(data):
    """Accept either a list of SweepPoint or a loaded column dict."""
    if isinstance(data, dict):
        return data
    from .sweep import to_arrays
    return to_arrays(data)


def fig3(data, config=None, gamma_pec_per_step=None, title=None, figsize=(8.4, 8.0)):
    """Draw Fig. 3b/3c and return the matplotlib figure.

    ``gamma_pec_per_step`` overlays the paper's two theory curves; pass
    ``PaperConfig.gamma_pec_per_step()`` or leave ``None`` to omit them.
    """
    import matplotlib.pyplot as plt

    c = _columns(data)
    t = c["t"]

    fig, (axb, axc) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]})

    # -- 3b: the observable ------------------------------------------------
    axb.axhline(0.0, color=GRID, lw=1.0, zorder=0)
    # TEM lands on top of exact -- that coincidence *is* the result -- so the
    # exact curve is drawn as a wide ink halo underneath rather than a line of
    # equal weight, which would be invisible beneath TEM.
    axb.plot(t, c["ideal"], "-", color=INK, lw=5.0, alpha=0.30,
             solid_capstyle="round", label="exact (noiseless)", zorder=2)
    axb.plot(t, c["ideal"], "o", color=INK, ms=5, zorder=2)
    # The unmitigated arm is read straight off the computational basis, so its
    # bar is binomial -- much smaller than the IC-shadow raw arm's, and the
    # honest thing to draw beside the mitigated one.
    noisy_err = c.get("err_noisy_z")
    if noisy_err is not None and np.any(np.isfinite(noisy_err)):
        axb.errorbar(t, c["noisy"], yerr=noisy_err, fmt="s--", color=ORANGE,
                     lw=2.0, ms=6, mec="white", mew=1.0, capsize=3,
                     label="unmitigated (Z-basis shots)", zorder=3)
    else:
        axb.plot(t, c["noisy"], "--", color=ORANGE, lw=2.0, marker="s", ms=6,
                 mec="white", mew=1.0, label="unmitigated", zorder=3)
    axb.errorbar(t, c["tem"], yerr=c["err_tem_b3"], fmt="^-", color=BLUE,
                 lw=1.8, ms=8, mec="white", mew=1.0, capsize=3,
                 label="TEM (Eq. B.3 error bars)", zorder=4)

    # Mark any point the diagnostics flagged, so a truncated run cannot be
    # mistaken for a physical one when the figure is read later.
    if "trustworthy" in c:
        bad = ~np.asarray(c["trustworthy"], dtype=bool)
        if bad.any():
            axb.plot(t[bad], np.asarray(c["tem"])[bad], "x", color="#b3261e",
                     ms=14, mew=2.5, label="flagged: truncation-limited",
                     zorder=5)

    axb.set_ylabel(r"$\langle Z^{\otimes n}\rangle$")
    # Headroom so the legend never sits on the revival peak.
    _lo, _hi = np.nanmin(c["ideal"]), np.nanmax(c["ideal"])
    _pad = 0.12 * max(_hi - _lo, 1e-3)
    axb.set_ylim(min(_lo - _pad, -0.05), _hi + 3.2 * _pad)
    axb.legend(fontsize=9, frameon=False, loc="upper center", ncol=3)
    axb.grid(color=GRID, lw=0.6, alpha=0.7)
    axb.set_axisbelow(True)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    if title:
        axb.set_title(title, fontsize=11)

    # -- 3c: the measurement overhead --------------------------------------
    # One axis, log scale: the two series differ by orders of magnitude, which
    # is the point -- never a second y-axis.
    m = t > 0
    axc.plot(t[m], np.asarray(c["overhead_b3"])[m], "-", color=BLUE, lw=1.8,
             marker="^", ms=8, mec="white", mew=1.0,
             label=r"reported by Eq. (B.3)", zorder=3)
    axc.plot(t[m], np.asarray(c["overhead_exact"])[m], "-", color=INK, lw=2.0,
             marker="o", ms=6, mec="white", mew=1.0,
             label="exact (contracted)", zorder=4)
    if "overhead_b3_lo" in c:
        axc.fill_between(t[m], np.asarray(c["overhead_b3_lo"])[m],
                         np.asarray(c["overhead_b3_hi"])[m],
                         color=BLUE, alpha=0.15, lw=0,
                         label="Eq. (B.3), 5-95% over draws", zorder=1)

    if gamma_pec_per_step:
        tt = np.linspace(0, float(t.max()), 100)
        axc.plot(tt, gamma_pec_per_step ** (tt / 2.0), ":", color=MUTED,
                 lw=1.6, zorder=2,
                 label=r"$\sqrt{\gamma_{\rm PEC}}$  (TEM, theory)")
        axc.plot(tt, gamma_pec_per_step ** tt, "--", color=MUTED, lw=1.6,
                 zorder=2, label=r"$\gamma_{\rm PEC}$  (PEC, not simulated)")

    axc.set_yscale("log")
    axc.set_xlabel("Trotter step")
    axc.set_ylabel("measurement overhead")
    axc.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    axc.grid(color=GRID, lw=0.6, alpha=0.7, which="major")
    axc.grid(color=GRID, lw=0.4, alpha=0.3, which="minor")
    axc.set_axisbelow(True)
    for sp in ("top", "right"):
        axc.spines[sp].set_visible(False)
    # Trotter step is an integer; fractional ticks are meaningless.
    from matplotlib.ticker import MaxNLocator
    axc.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Headroom above the largest curve so the legend clears it.
    _top = np.nanmax(np.concatenate([
        np.asarray(c["overhead_exact"])[m], np.asarray(c["overhead_b3"])[m]]))
    axc.set_ylim(0.85, _top * 12.0)

    fig.tight_layout()
    return fig


def table(data) -> str:
    """The figure's numbers as text.

    Required relief for the low-contrast case, and the thing you actually want
    when comparing two runs -- a figure cannot be diffed.
    """
    c = _columns(data)
    head = (f"{'t':>3} {'exact':>12} {'unmitigated':>13} {'TEM':>12} "
            f"{'gamma(B.3)':>12} {'gamma(exact)':>14} {'under-report':>13} "
            f"{'Tr':>9}  ok")
    rows = [head, "-" * len(head)]
    trust = c.get("trustworthy", np.ones_like(c["t"], dtype=bool))
    for i in range(len(c["t"])):
        ob3, oex = c["overhead_b3"][i], c["overhead_exact"][i]
        ur = oex / ob3 if ob3 and np.isfinite(ob3) and ob3 > 0 else np.nan
        rows.append(
            f"{int(c['t'][i]):>3} {c['ideal'][i]:>12.6f} {c['noisy'][i]:>13.6f} "
            f"{c['tem'][i]:>12.6f} {ob3:>12.3f} {oex:>14.4e} {ur:>13.3e} "
            f"{c['trace'][i]:>9.5f}  {'y' if trust[i] else 'N'}")
    return "\n".join(rows)


def save(data, path, **kw):
    """Draw and write the figure; returns the path."""
    fig = fig3(data, **kw)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


# --- Fig. 4: the stabiliser circuit -----------------------------------------
# The paper's own encoding, kept because this figure is meant to be read
# side-by-side with it: green = TEM, orange = ZNE, pink = unmitigated, black
# dashed = exact, blue = gamma_PEC.  Marker shape and dash carry the same
# distinctions, so identity never rests on hue alone, and the two curves that
# must be told apart in panel (d) -- the two TEM arms -- differ by shape
# (circle / triangle) rather than colour.
GREEN = "#2e8b57"
PINK = "#e8828f"
ZNE_ORANGE = "#e88a2a"
PEC_BLUE = "#2a4fd6"


def _brickwork_schematic(ax, n_show=10, layers=2):
    """Panel (a): two layers of the circuit, drawn the way Fig. 4a draws them."""
    import matplotlib.patches as mp

    width = 4.6 * layers
    for q in range(n_show):
        ax.plot([0, width], [q, q], color=GRID, lw=1.0, zorder=0)
    for l in range(layers):
        x0 = 4.6 * l
        for q in range(n_show):                      # random 1q Cliffords
            ax.add_patch(mp.Rectangle((x0 + 0.6, q - 0.3), 0.7, 0.6,
                                      fc="#bfe3c6", ec=INK, lw=0.8, zorder=2))
        start = 0 if l % 2 == 0 else 1               # the brick offset
        for q in range(start, n_show - 1, 2):
            ax.plot([x0 + 2.2, x0 + 2.2], [q, q + 1], color=INK, lw=1.2, zorder=1)
            ax.plot([x0 + 2.2], [q], "o", color=INK, ms=5, zorder=2)
            ax.add_patch(mp.Circle((x0 + 2.2, q + 1), 0.22, fc="white",
                                   ec=INK, lw=1.2, zorder=2))
            ax.plot([x0 + 1.98, x0 + 2.42], [q + 1, q + 1], color=INK,
                    lw=1.0, zorder=3)
            ax.plot([x0 + 2.2, x0 + 2.2], [q + 0.78, q + 1.22], color=INK,
                    lw=1.0, zorder=3)
        ax.add_patch(mp.Rectangle((x0 + 2.9, -0.55), 1.2, n_show - 0.9,
                                  fc="#e9e8e2", ec="none", zorder=1))
        for q in range(n_show):                      # the SPL noise layer
            ax.add_patch(mp.Rectangle((x0 + 3.15, q - 0.3), 0.7, 0.6,
                                      fc="#f4c79a", ec=INK, lw=0.8, zorder=2))
        # The y axis is inverted (qubit 0 on top), so "above the register" is
        # the *smaller* coordinate.
        ax.text(x0 + 3.5, -1.15, f"noise layer {l + 1}", ha="center",
                va="center", fontsize=7.5, color=INK)
    ax.set_xlim(-0.2, width + 0.2)
    ax.set_ylim(n_show + 0.3, -1.9)
    ax.axis("off")


def _depth_ticks(depths, target=5):
    """Round depth ticks -- the paper labels every 20 layers, not every 25."""
    span = float(np.max(depths))
    step = max(1, int(round(span / target / 5.0)) * 5)
    return np.arange(0, span + step / 2, step)


def fig4(cols, title=None, figsize=(15.5, 3.6), n_show=10):
    """Draw Fig. 4a-d from a :mod:`tem.examples.fig4` record.

    ``cols`` is the column dict of a run (or its cached ``.npz``); it carries
    both arms, selected here by the ``arm`` column.
    """
    import matplotlib.pyplot as plt
    from .examples.fig4 import select

    fig, axes = plt.subplots(1, 4, figsize=figsize,
                             gridspec_kw={"width_ratios": [1.15, 1, 1, 1],
                                          "wspace": 0.28})
    _brickwork_schematic(axes[0], n_show=n_show)
    axes[0].set_title("a", loc="left", fontweight="bold")

    arms = {a: select(cols, a) for a in ("high", "low")}
    for ax, (arm, letter, ylabel) in zip(
            axes[1:3],
            [("high", "b", r"$\langle O_L\rangle$"),
             ("low", "c", r"$\langle O\rangle$")]):
        c = arms[arm]
        order = np.argsort(c["depth"])
        L = np.asarray(c["depth"])[order]
        # A run may skip the ZNE arm entirely (it is the comparison method,
        # not the result); then its column is all-NaN and the series is simply
        # absent rather than drawn as a gap.
        has_zne = bool(np.isfinite(np.asarray(c["zne"], float)).any())
        h_zne = None
        if has_zne:
            zerr = np.vstack([np.abs(c["zne"] - c["zne_lo"]),
                              np.abs(c["zne_hi"] - c["zne"])])[:, order]
            h_zne = ax.errorbar(L, np.asarray(c["zne"])[order], yerr=zerr,
                                fmt="-", color=ZNE_ORANGE, lw=1.6, marker="s",
                                ms=4, capsize=2, label="ZNE", zorder=3)
        h_tem = ax.errorbar(L, np.asarray(c["tem"])[order],
                            yerr=np.asarray(c["tem_sd"])[order], fmt="-",
                            color=GREEN, lw=1.8, marker="o", ms=4, capsize=2,
                            label="TEM", zorder=4)
        # The unmitigated arm's shot noise is sqrt(1 - <O>^2 / S) ~ 0.002 and
        # sits inside its own marker; it is drawn anyway so that no series in
        # the panel is silently presented as exact.
        h_noisy = ax.errorbar(L, np.asarray(c["noisy"])[order],
                              yerr=np.asarray(c["noisy_sd"])[order], fmt="-",
                              color=PINK, lw=1.8, marker="^", ms=4, capsize=2,
                              label="noisy", zorder=2)
        h_exact, = ax.plot(L, np.asarray(c["exact"])[order], "--",
                           color="black", lw=1.4, label="exact", zorder=5)
        ax.set_ylim(0.0, 2.0)
        ax.set_xlim(L.min() - 2, L.max() + 2)
        ax.set_xticks(_depth_ticks(L))
        ax.set_xlabel("Circuit depth")
        ax.set_ylabel(ylabel)
        ax.set_title(letter, loc="left", fontweight="bold")
        ax.grid(color=GRID, lw=0.6, alpha=0.7)
        # Explicit handles: matplotlib would otherwise list the two errorbar
        # containers after the plain lines, which is not the reading order.
        handles = ([h_zne] if has_zne else []) + [h_tem, h_noisy, h_exact]
        labels = (["ZNE"] if has_zne else []) + ["TEM", "noisy", "exact"]
        ax.legend(handles, labels, fontsize=8, frameon=False,
                  loc="upper left", ncol=2 if has_zne else 3)

    # -- d: the measurement overhead ---------------------------------------
    axd = axes[3]
    c = arms["high"]
    g = np.asarray(c["gamma_pec"], float)
    order = np.argsort(c["depth"])
    axd.plot(np.asarray(c["depth"])[order], g[order], "-", color=PEC_BLUE,
             lw=1.8, label=r"$\gamma_{\rm PEC}$", zorder=2)
    axd.plot(np.asarray(c["depth"])[order], np.sqrt(g)[order], "-",
             color=GREEN, lw=1.8, label=r"$\sqrt{\gamma_{\rm PEC}}$", zorder=2)
    axd.plot(c["depth"], c["overhead"], "o", color=GREEN, ms=5, mfc="none",
             mew=1.4, label="TEM (b)", zorder=3)
    axd.plot(arms["low"]["depth"], arms["low"]["overhead"], "^", color=GREEN,
             ms=5, mfc="none", mew=1.4, label="TEM (c)", zorder=3)
    axd.set_yscale("log")
    axd.set_xticks(_depth_ticks(np.asarray(c["depth"], float)))
    axd.set_xlabel("Circuit depth")
    axd.set_ylabel(r"$\Delta \bar O_{\rm n.m.} / \Delta \bar O_{\rm noisy}$")
    axd.set_title("d", loc="left", fontweight="bold")
    axd.grid(color=GRID, lw=0.6, alpha=0.7, which="both")
    axd.legend(fontsize=8, frameon=False, loc="upper left")

    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    return fig


def fig4_table(cols) -> str:
    """One row per depth per arm -- the numbers behind the figure."""
    from .examples.fig4 import select

    out = [f"{'arm':>5} {'L':>4} {'w':>4} {'noisy':>9} {'TEM':>9} "
           f"{'+-':>8} {'ZNE':>9} {'gamma_TN':>10} {'gamma_ex':>10} "
           f"{'rel':>9} {'overhead':>9} {'sqrt(gPEC)':>11} {'bond':>5}"]
    for arm in ("high", "low"):
        c = select(cols, arm)
        for i in np.argsort(c["depth"]):
            rel = abs(c["gamma_tn"][i] / c["gamma_exact"][i] - 1.0)
            out.append(
                f"{arm:>5} {int(c['depth'][i]):>4} {int(c['weight'][i]):>4} "
                f"{c['noisy'][i]:>9.4f} {c['tem'][i]:>9.4f} "
                f"{c['tem_sd'][i]:>8.4f} {c['zne'][i]:>9.4f} "
                f"{c['gamma_tn'][i]:>10.4f} {c['gamma_exact'][i]:>10.4f} "
                f"{rel:>9.1e} {c['overhead'][i]:>9.4f} "
                f"{np.sqrt(c['gamma_pec'][i]):>11.4f} "
                f"{int(c['max_bond'][i]):>5}")
    return "\n".join(out)


def fig4_truncation(cols, title=None, figsize=(6.6, 4.4)):
    """The standalone map's truncation error against the shot noise it must beat.

    Only the ``--route map`` runs have anything to show here: the observable
    route keeps vec(B) at bond 1, so its error is round-off at every depth.
    For the map route the quantity is measurable rather than inferred, because
    a Clifford circuit under Pauli noise has a closed form for gamma -- which
    is what makes this the convergence study of Appendix N with the answer
    known.

    Plotted against it is one standard error on the mitigated value, since
    that is what decides whether the truncation matters: a bias below the
    shot noise cannot be seen in Fig. 4b or 4c.
    """
    import matplotlib.pyplot as plt
    from .examples.fig4 import select

    fig, ax = plt.subplots(figsize=figsize)
    style = {"high": ("o-", GREEN, "high Pauli weight"),
             "low": ("^--", PEC_BLUE, "low Pauli weight")}
    for arm, (fmt, colour, label) in style.items():
        c = select(cols, arm)
        o = np.argsort(c["depth"])
        L = np.asarray(c["depth"], float)[o]
        rel = np.abs(np.asarray(c["gamma_tn"], float)[o]
                     / np.asarray(c["gamma_exact"], float)[o] - 1.0)
        ax.plot(L[rel > 0], rel[rel > 0], fmt, color=colour, lw=1.8, ms=5,
                mec="white", mew=0.8, label=f"map truncation, {label}",
                zorder=3)

    c = select(cols, "high")
    o = np.argsort(c["depth"])
    sd = np.asarray(c["tem_sd"], float)[o]
    L = np.asarray(c["depth"], float)[o]
    ax.fill_between(L[sd > 0], 1e-18, sd[sd > 0], color=ORANGE, alpha=0.16,
                    zorder=1, label=r"below one shot-noise $\sigma$")
    ax.plot(L[sd > 0], sd[sd > 0], "-", color=ORANGE, lw=1.4, zorder=2)

    ax.set_yscale("log")
    # Round-off sits near 1e-13 and the shot noise near 1e-2, so those two
    # decades either side are all the range the data needs; letting the axis
    # run to 1e-16 would spend half the panel on empty space.
    lo = min(1e-13, float(np.nanmin(sd[sd > 0])) * 1e-11)
    ax.set_ylim(lo, float(np.nanmax(sd[sd > 0])) * 6.0)
    ax.set_xlabel("Circuit depth")
    ax.set_ylabel(r"$|\gamma_{\rm TN}/\gamma_{\rm exact} - 1|$")
    ax.set_xticks(_depth_ticks(L))
    ax.grid(color=GRID, lw=0.6, alpha=0.7, which="both")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig
