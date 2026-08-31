"""Generate a PDF doc explaining the TEM pipelines (currently implemented vs.
proposed for shadows at DEPTH > 1) using matplotlib.  No LaTeX needed.

Run:  python make_tem_pipeline_doc.py
Output:  tem_pipeline_doc.pdf
"""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
#  Page 1 — title + setup + master equation
# ---------------------------------------------------------------------------
def page_setup(pdf):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle(
        "TEM pipelines: currently implemented vs.\n"
        "proposed for shadow estimation at DEPTH > 1",
        fontsize=14, fontweight="bold", y=0.97,
    )
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.85])
    ax.axis("off")

    txt = (
        "Setup\n"
        "─────\n\n"
        "The noisy circuit produces a state\n\n"
        r"   $\rho_{\rm noisy} = \Lambda_L \circ V_L \circ \Lambda_{L-1} \circ V_{L-1}"
        r"\circ \dots \circ \Lambda_1 \circ V_1\,(\rho_0),$"
        "\n\n"
        r"   $V_l(\rho) = U_l \rho U_l^\dagger,$  $\rho_0 = |0\rangle\!\langle 0|^{\otimes n},$ "
        "ideal $V_l$, SPL noise $\\Lambda_l$.\n\n"
        "The ideal state is $\\rho_{\\rm ideal} = V_L \\circ \\dots \\circ V_1(\\rho_0)$, "
        "and they are related by\n\n"
        r"   $\rho_{\rm noisy} = N(\rho_{\rm ideal})$,    "
        r"$N = \rho_{\rm noisy} \circ \rho_{\rm ideal}^{-1}$."
        "\n\n"
        "TEM constructs the inverse map $M = N^{-1}$ so that "
        "$M(\\rho_{\\rm noisy}) = \\rho_{\\rm ideal}$.  The expectation "
        "value of an observable $A$ on the ideal state can be written "
        "in two algebraically equivalent ways:\n\n"
        r"   $\langle A \rangle_{\rm ideal} \,=\, {\rm Tr}[A\,\rho_{\rm ideal}]"
        r"\,=\, {\rm Tr}[A\,M(\rho_{\rm noisy})]"
        r"\,=\, {\rm Tr}[M^\dagger(A)\,\rho_{\rm noisy}].$"
        "\n\n"
        "These two right-hand sides give the same scalar but suggest "
        "very different pipelines:\n\n"
        "  •  Apply $M$ to the noisy state and evaluate $A$ on the result.\n"
        "       —  state-side mitigation.   Currently implemented.\n\n"
        "  •  Apply $M^\\dagger$ to the observable, sample shots from "
        "$\\rho_{\\rm noisy}$, and estimate ${\\rm Tr}[B\\,\\rho_{\\rm noisy}]$ "
        "with $B = M^\\dagger(A)$.\n"
        "       —  observable-side mitigation.   Proposed for DEPTH > 1.\n\n"
        "The next two pages show each pipeline as a data-flow diagram, then\n"
        "we discuss why the support of $B$ grows with depth (light-cone\n"
        "spreading) and the sampling-overhead cost that follows.\n"
    )
    ax.text(0.0, 0.99, txt, ha="left", va="top", fontsize=10.5,
            family="serif", linespacing=1.35)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  helper: draw a box + label, return its bbox
# ---------------------------------------------------------------------------
def box(ax, xy, w, h, label, color, fontsize=9):
    x, y = xy
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.0, edgecolor="black", facecolor=color,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, family="serif")
    return x, y, w, h


def arrow(ax, p_from, p_to, **kw):
    a = FancyArrowPatch(
        p_from, p_to,
        arrowstyle="->", mutation_scale=14,
        linewidth=1.4, color="black", **kw,
    )
    ax.add_patch(a)


# ---------------------------------------------------------------------------
#  Page 2 — currently implemented pipeline (state-side)
# ---------------------------------------------------------------------------
def page_current(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Currently implemented pipeline  —  state-side mitigation",
                 fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.86])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # --- forward circuit chain (top row) ---
    y_top = 7.0
    h = 0.8
    boxes = []
    boxes.append(box(ax, (0.3, y_top), 1.6, h, r"$\rho_0=|0\rangle\!\langle 0|^{\otimes n}$",
                     "#dbe9ff"))
    boxes.append(box(ax, (2.3, y_top), 0.9, h, r"$V_1$", "#ffffff"))
    boxes.append(box(ax, (3.5, y_top), 0.9, h, r"$\Lambda_1$", "#ffe0e0"))
    ax.text(5.0, y_top + h / 2, r"$\cdots$", ha="center", va="center",
            fontsize=12, family="serif")
    boxes.append(box(ax, (5.6, y_top), 0.9, h, r"$V_L$", "#ffffff"))
    boxes.append(box(ax, (6.8, y_top), 0.9, h, r"$\Lambda_L$", "#ffe0e0"))
    boxes.append(box(ax, (8.1, y_top), 1.7, h, r"$\rho_{\rm noisy}$ (vec-MPS)",
                     "#ffcccc"))

    # arrows in chain
    arrows_x = [(1.9, 2.3), (3.2, 3.5), (4.4, 4.7), (5.3, 5.6),
                (6.5, 6.8), (7.7, 8.1)]
    for x0, x1 in arrows_x:
        arrow(ax, (x0, y_top + h / 2), (x1, y_top + h / 2))

    # label the forward
    ax.text(0.3, y_top + h + 0.25, "Forward (vec-space, MPS):",
            ha="left", fontsize=10, fontweight="bold", family="serif")

    # --- mitigation column on the right ---
    x_col = 8.5
    boxes.append(box(ax, (x_col, 5.2), 2.5, h,
                     r"$M = N^{-1}$  (MPO sweep, compressed)",
                     "#ddf5dd"))
    boxes.append(box(ax, (x_col, 3.7), 2.5, h,
                     r"$\rho_{\rm mitig}$ (quasi-state, vec-MPS)",
                     "#bff0bf"))
    boxes.append(box(ax, (x_col, 2.2), 2.5, h,
                     r"reduced $\rho_{\rm mitig,obs} = {\rm tr}_{\bar S}\,\rho_{\rm mitig}$",
                     "#bff0bf"))
    boxes.append(box(ax, (x_col, 0.7), 2.5, h,
                     r"$\langle A \rangle_{\rm ideal} \approx {\rm Tr}[A\,\rho_{\rm mitig,obs}]$",
                     "#9ce69c"))

    # arrows down
    arrow(ax, (x_col + 1.25, y_top), (x_col + 1.25, 5.2 + h))
    arrow(ax, (x_col + 1.25, 5.2), (x_col + 1.25, 3.7 + h))
    arrow(ax, (x_col + 1.25, 3.7), (x_col + 1.25, 2.2 + h))
    arrow(ax, (x_col + 1.25, 2.2), (x_col + 1.25, 0.7 + h))

    # caption
    cap = (
        "Notes on the implementation in the script\n"
        "• $\\mathrm{run\\_per\\_layer\\_pipeline}$: builds $\\mathtt{vec\\_noisy}$ as a phys-4 MPS holding "
        "$\\mathrm{vec}(\\rho_{\\rm noisy})$.\n"
        "• $\\mathrm{mitigate\\_state}$: applies $M$ as an iterative MPO sweep with $\\mathtt{COMPRESS\\_BOND}$ "
        "truncation, giving $\\mathtt{vec\\_mitig}$.\n"
        "• $\\mathrm{reduced\\_rho}(\\mathtt{vec\\_mitig},\\,\\mathtt{OBS\\_SUPPORT},\\,n)$: partial-trace TN "
        "contraction with $\\mathrm{vec}(I)$ on traced sites.\n"
        "• Cross-checked: $|\\langle H \\rangle_{\\rm mitig} - \\langle H \\rangle_{\\rm ideal}|"
        " < 10^{-13}$ at depth 1 and 2  (numerical zero, modulo MPO truncation).\n\n"
        "What this pipeline cannot do\n"
        "• It is purely classical.  $\\rho_{\\rm mitig}$ is a quasi-state (negative eigenvalues), "
        "not a physical density matrix that a quantum device could produce.\n"
        "• It does not consume any shots.  There is no shot-noise contribution to the result, "
        "and therefore no realistic estimator behaviour."
    )
    ax.text(0.3, 1.7, cap, ha="left", va="top", fontsize=9,
            family="serif", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Page 3 — proposed pipeline (observable-side, with shadows)
# ---------------------------------------------------------------------------
def page_proposed(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Proposed pipeline  —  observable-side mitigation with shadow sampling",
                 fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.86])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # --- forward circuit chain (top) ---
    y_top = 7.0
    h = 0.8
    box(ax, (0.3, y_top), 1.6, h, r"$\rho_0$", "#dbe9ff")
    box(ax, (2.3, y_top), 0.9, h, r"$V_1$", "#ffffff")
    box(ax, (3.5, y_top), 0.9, h, r"$\Lambda_1$", "#ffe0e0")
    ax.text(5.0, y_top + h / 2, r"$\cdots$", ha="center", va="center",
            fontsize=12, family="serif")
    box(ax, (5.6, y_top), 0.9, h, r"$V_L$", "#ffffff")
    box(ax, (6.8, y_top), 0.9, h, r"$\Lambda_L$", "#ffe0e0")
    box(ax, (8.1, y_top), 2.6, h, r"$\rho_{\rm noisy}$ (physical state)",
        "#ffcccc")
    for x0, x1 in [(1.9, 2.3), (3.2, 3.5), (4.4, 4.7), (5.3, 5.6),
                   (6.5, 6.8), (7.7, 8.1)]:
        arrow(ax, (x0, y_top + h / 2), (x1, y_top + h / 2))
    ax.text(0.3, y_top + h + 0.25, "Forward (on hardware, or simulated):",
            ha="left", fontsize=10, fontweight="bold", family="serif")

    # --- shadow sampling column (right) ---
    x_r = 8.6
    box(ax, (x_r, 5.4), 2.7, h,
        r"SIC-POVM measurement" "\n" r"on light-cone qubits",
        "#fff0d0", fontsize=8.5)
    box(ax, (x_r, 4.0), 2.7, h,
        r"shadow outcomes  $\{k^{(1)},\dots,k^{(S)}\}$",
        "#fff0d0", fontsize=8.5)
    box(ax, (x_r, 2.6), 2.7, h,
        r"shadow estimator $\widehat{{\rm Tr}[B\,\rho_{\rm noisy}]}$",
        "#ffd98c", fontsize=8.5)

    # --- observable side (left, parallel/classical) ---
    x_l = 0.3
    box(ax, (x_l, 5.4), 2.6, h, r"observable $A$ on $S$", "#dbe9ff")
    box(ax, (x_l, 4.0), 2.6, h,
        r"$M^\dagger$  (TN, classical)", "#ddf5dd")
    box(ax, (x_l, 2.6), 2.6, h,
        r"$B = M^\dagger(A) = \sum_P c_P P$", "#bff0bf",
        fontsize=8.5)

    # arrows down both columns
    arrow(ax, (x_r + 1.35, y_top), (x_r + 1.35, 5.4 + h))
    arrow(ax, (x_r + 1.35, 5.4), (x_r + 1.35, 4.0 + h))
    arrow(ax, (x_r + 1.35, 4.0), (x_r + 1.35, 2.6 + h))

    arrow(ax, (x_l + 1.3, 5.4), (x_l + 1.3, 4.0 + h))
    arrow(ax, (x_l + 1.3, 4.0), (x_l + 1.3, 2.6 + h))

    # join into output
    box(ax, (4.0, 0.9), 5.0, h,
        r"$\widehat{\langle A\rangle}_{\rm ideal} = "
        r"\widehat{{\rm Tr}[B\,\rho_{\rm noisy}]} = "
        r"\frac{1}{S}\sum_{s,P} c_P \,{\rm Tr}[P\,D_{k^{(s)}}]$",
        "#9ce69c", fontsize=9)

    arrow(ax, (x_l + 1.3, 2.6), (5.0, 0.9 + h))
    arrow(ax, (x_r + 1.35, 2.6), (8.0, 0.9 + h))

    # legend / what to add
    cap = (
        "What needs to be added (over the current implementation)\n"
        "1.  Build $M^\\dagger$ as a tensor-network object.  We already have $M$ as an iterative MPO sweep; "
        "the adjoint is structurally identical (just transpose super-op factors).\n"
        "2.  Apply $M^\\dagger$ to $\\mathrm{vec}(A)$ — represent $A$ as a phys-4 MPS (bond 1, since $A$ is a "
        "two-Pauli observable).  Read off the resulting Pauli decomposition $\\{c_P, P\\}$ on the light cone.\n"
        "3.  Extend the SIC-POVM measurement to all qubits in $\\mathrm{supp}(B)$, not just to "
        "$\\mathtt{OBS\\_SUPPORT}$.  See next page for how this support grows."
    )
    ax.text(0.3, 0.6, cap, ha="left", va="top", fontsize=8.6,
            family="serif", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Page 4 — light cone of B
# ---------------------------------------------------------------------------
def page_lightcone(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Why $\\mathrm{supp}(B)$ grows with depth  —  the back-propagation light cone",
                 fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.07, 0.36, 0.86, 0.50])

    n_show = 10
    depths = [1, 2, 3, 4, 5]

    # grid
    for q in range(n_show):
        ax.text(q + 0.5, len(depths) + 0.5, f"q{q}",
                ha="center", va="center", fontsize=10, family="serif",
                fontweight="bold")
    for i, L in enumerate(depths):
        y = len(depths) - 1 - i
        ax.text(-0.6, y + 0.5, f"DEPTH = {L}",
                ha="right", va="center", fontsize=10, family="serif",
                fontweight="bold")
        for q in range(n_show):
            color = "#a0e0a0" if q <= L else "#f4f4f4"
            rect = Rectangle((q, y), 1.0, 1.0,
                             linewidth=0.8, edgecolor="black",
                             facecolor=color)
            ax.add_patch(rect)
            if q <= L:
                ax.text(q + 0.5, y + 0.5,
                        "X" if q == 0 else ("X" if q == 1 else "+"),
                        ha="center", va="center",
                        fontsize=8, family="serif",
                        color="#1c5f1c", alpha=0.7)

    ax.set_xlim(-2.6, n_show + 0.5)
    ax.set_ylim(-0.5, len(depths) + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # legend
    ax.text(-2.6, -0.3,
            "Green: qubits in $\\mathrm{supp}(B)$.   "
            "Each CZ$_{q,q+1}$ pulls qubit $q+1$ into the support of $B$\n"
            "as the observable is back-propagated through the layer.",
            ha="left", va="top", fontsize=9, family="serif")

    # explanation below
    ax2 = fig.add_axes([0.07, 0.05, 0.86, 0.28])
    ax2.axis("off")
    txt = (
        "At depth 1, $B = \\Lambda_1^{-\\dagger}(A) = X X / e_{XX} + Z Z / e_{ZZ}$ on the same support as $A$.  "
        "At depth $L > 1$, the algorithm for $M^\\dagger(A)$ alternates noise inverses with conjugation by the "
        "circuit unitaries (see $\\mathrm{mitigate\\_state}$).  Each conjugation by a CZ chain spreads the "
        "support outward by one qubit per layer:  for our circuit and $A$ initially on $\\{0,1\\}$,\n\n"
        "                                $\\mathrm{supp}(B)_{\\rm DEPTH=L} \\subseteq \\{0,1,\\ldots,L\\}.$\n\n"
        "Practical consequence.  A 2-qubit SIC on $(0,1)$ is sufficient at DEPTH=1.  At DEPTH=2 the SIC must "
        "cover $(0,1,2)$ — its outcome space is $4^3=64$.  At DEPTH=$L$ it grows like $4^{L+1}$.\n\n"
        "Key point.  The classical part of TEM (computing $B$) is a tensor-network contraction with bond "
        "compression — polynomial in $L$.  The quantum part (sampling) carries the sampling-overhead cost: "
        "the variance of the shadow estimator scales like $\\sum_P |c_P|^2 \\, 3^{|\\mathrm{supp}(P)|}$, "
        "and each $|c_P|$ contains factors $1/\\mathrm{eig}(\\Lambda_l, P) > 1$ that compound across layers."
    )
    ax2.text(0.0, 1.0, txt, ha="left", va="top", fontsize=9.5,
             family="serif", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Page 5 — summary table
# ---------------------------------------------------------------------------
def page_summary(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Side-by-side summary",
                 fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.07, 0.07, 0.86, 0.83])
    ax.axis("off")

    rows = [
        ("",                          "Currently implemented",       "Proposed (shadow + TEM)"),
        ("Mitigation acts on",        "state $\\rho_{\\rm noisy}$",  "observable $A$"),
        ("Output",                    "$\\rho_{\\rm mitig}$ as vec-MPS",
                                       "$B=M^\\dagger(A)$ as Pauli sum"),
        ("Sampling needed",           "no",                          "yes, on light-cone qubits"),
        ("Hardware-compatible",       "no",                          "yes"),
        ("Compute cost in $L$",       "polynomial (bond grows)",     "exp.\\ in shot count (sampling)"),
        ("Statistical noise",         "none",                        "shot noise (estimator variance)"),
        ("Bias source",               "MPO truncation",              "MPO truncation in computing $B$"),
        ("In the script",             "$\\mathtt{exp\\_mitig}$",     "to be added"),
        ("Cross-check at DEPTH 1, 2", "$|\\delta| < 10^{-13}$ ✓",    "matches at DEPTH=1 (existing $\\mathtt{mit\\_mean}$)"),
    ]

    n_rows = len(rows)
    n_cols = 3
    col_w = [3.4, 4.5, 4.5]
    col_x = [0.0]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + w)
    total_w = sum(col_w)
    row_h = 0.55
    y0 = 9.0

    for i, row in enumerate(rows):
        y = y0 - i * row_h
        for c, txt in enumerate(row):
            x = col_x[c]
            face = "#dde6f5" if i == 0 else ("#f5f5f5" if i % 2 == 0 else "#ffffff")
            ax.add_patch(Rectangle((x, y - row_h), col_w[c], row_h,
                                   facecolor=face, edgecolor="black",
                                   linewidth=0.6))
            weight = "bold" if (i == 0 or c == 0) else "normal"
            ax.text(x + 0.12, y - row_h / 2, txt,
                    ha="left", va="center", fontsize=10,
                    family="serif", fontweight=weight)

    ax.set_xlim(-0.2, total_w + 0.2)
    ax.set_ylim(y0 - n_rows * row_h - 1.5, y0 + 0.3)

    closing = (
        "Reading.\n"
        "• At DEPTH=1, both pipelines reduce to the same algebra:  "
        "$M^\\dagger(A) = \\Lambda_1^{-\\dagger}(A) = (1/e_{XX})XX + (1/e_{ZZ})ZZ$, on the same support as $A$.  "
        "The current $\\mathtt{mit\\_mean}$ in the script is exactly the shadow estimator for this $B$.\n"
        "• At DEPTH>1, only the proposed pipeline is hardware-compatible.  The currently implemented one "
        "remains useful as a TN-exact reference for cross-checking the proposed estimator's statistical mean."
    )
    ax.text(0.0, y0 - n_rows * row_h - 0.5, closing,
            ha="left", va="top", fontsize=9.5,
            family="serif", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    out = "tem_pipeline_doc.pdf"
    with PdfPages(out) as pdf:
        page_setup(pdf)
        page_current(pdf)
        page_proposed(pdf)
        page_lightcone(pdf)
        page_summary(pdf)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
