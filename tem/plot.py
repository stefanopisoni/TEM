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
