"""Figures and tables for ssp_protocol.pdf, from results/protocol.json.

Writes figures/protocol_*.pdf and results/table_protocol_*.tex.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
RES = os.path.join(HERE, 'results')
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 7,
                     'figure.dpi': 150, 'axes.spines.top': False,
                     'axes.spines.right': False})
N_COL = {10: '#fdae6b', 20: '#f16913', 50: '#d94801', 100: '#7f2704'}
OBS_LABEL = {'z8': r'$Z^{\otimes 8}$', 'z10': r'$Z^{\otimes 10}$', 'z': r'$\langle Z\rangle$',
             'zz': r'$\langle ZZ\rangle$', 'x': r'$\langle X\rangle$'}
OBS_COL = {'z8': '#1b9e77', 'z10': '#1b9e77', 'z': '#d95f02', 'zz': '#7570b3', 'x': '#e7298a'}


def load(path=None):
    with open(path or os.path.join(RES, 'protocol.json')) as f:
        return [r for r in json.load(f) if 'error' not in r]


def truth_label(t, short=False):
    if t['family'] == 'device':
        return f"{'' if short else 'SSP Lindblad, '}device-like, scale {t['scale']:g}"
    return f"hidden-Markov, $\\varepsilon={t['eps']}$"


def sci(x, digits=1):
    if x is None or not np.isfinite(x):
        return '--'
    if x == 0:
        return '0'
    m, e = f'{x:.{digits}e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def shots_of(runs):
    return sorted({r['shots'] for r in runs if r['shots'] is not None})


# --- learning at scale -----------------------------------------------------------
def fig_learning(recs):
    rs = [r for r in recs if r['group'] == 'scale']
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for n in sorted({r['n'] for r in rs}):
        sub = [r for r in rs if r['n'] == n]
        K = shots_of(sub[0]['runs'])
        eta = [np.median([x['eta'] for r in sub for x in r['runs'] if x['shots'] == k]) for k in K]
        tot = [sub[0]['runs'][[x['shots'] for x in sub[0]['runs']].index(k)]['total_shots'] for k in K]
        axes[0].plot(tot, eta, marker='o', ms=3, lw=1, color=N_COL.get(n), label=f'$N={n}$')
        t = [np.median([x['fit_seconds'] for r in sub for x in r['runs'] if x['shots'] == k]) for k in K]
        axes[1].plot(K, t, marker='o', ms=3, lw=1, color=N_COL.get(n), label=f'$N={n}$')
    k = np.array([1e6, 1e9])
    axes[0].plot(k, 0.3 * np.sqrt(1e6 / k), color='#999999', lw=0.8, ls=':',
                 label=r'$\propto K^{-1/2}$')
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('total shots (nearest-neighbour pairs, two rounds)')
    axes[0].set_ylabel(r'residual noise $\eta$')
    axes[0].legend(frameon=False)
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('shots per setting $K$')
    axes[1].set_ylabel('fit time (s, one core)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'protocol_learning.pdf'))
    plt.close(fig)


def table_learning(recs):
    rs = [r for r in recs if r['group'] == 'scale']
    rows = []
    for n in sorted({r['n'] for r in rs}):
        sub = [r for r in rs if r['n'] == n]
        for k in shots_of(sub[0]['runs']):
            xs = [x for r in sub for x in r['runs'] if x['shots'] == k]
            rows.append(f"{n} & {xs[0]['n_params']} & $10^{{{int(np.log10(k))}}}$ & "
                        f"{sci(xs[0]['total_shots'])} & {sci(np.median([x['e'] for x in xs]))} & "
                        f"{sci(np.median([x['eta'] for x in xs]))} & "
                        f"{np.median([x['chi2_dof'] for x in xs]):.2f} & "
                        f"{np.median([x['fit_seconds'] for x in xs]):.0f}\\\\")
    with open(os.path.join(RES, 'table_protocol_learning.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


# --- TEM at n = 8 ------------------------------------------------------------------
def bias_ratio(rec, run, o):
    """The fraction of the noise-induced bias left after TEM, for observable
    o: sum over Trotter steps of |TEM - ideal| over sum of |noisy - ideal|.
    Summed over steps because at a single step an observable can sit near
    zero, where the ratio is ill-conditioned."""
    num = sum(abs(t[o] - i[o]) for t, i in zip(run['tem'], rec['ideal']))
    den = sum(abs(n[o] - i[o]) for n, i in zip(rec['noisy'], rec['ideal']))
    return num / den


def fig_tem(recs):
    rs = [r for r in recs if r['group'] == 'tem']
    if not rs:
        return
    truths = []
    for r in rs:
        if r['truth'] not in truths:
            truths.append(r['truth'])
    fig, axes = plt.subplots(1, len(truths), figsize=(7.4, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, truths):
        sub = [r for r in rs if r['truth'] == t]
        K = shots_of(sub[0]['runs'])
        for o, name in enumerate(sub[0]['observables']):
            vals = [np.median([bias_ratio(r, x, o) for r in sub for x in r['runs']
                               if x['shots'] == k]) for k in K]
            ax.plot(K, vals, marker='o', ms=3, lw=1, color=OBS_COL.get(name),
                    label=OBS_LABEL.get(name, name))
        eta = [np.median([x['eta'] for r in sub for x in r['runs'] if x['shots'] == k]) for k in K]
        ax.plot(K, eta, color='k', lw=1, ls='--', label=r'$\eta$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(truth_label(t, short=True), fontsize=7)
        ax.set_xlabel('shots per setting $K$')
    axes[0].set_ylabel('remaining fraction of the bias')
    axes[0].legend(frameon=False, fontsize=6, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'protocol_tem.pdf'))
    plt.close(fig)


def table_tem(recs):
    """Per truth and K: eta and the remaining fraction of the bias of each
    observable over Trotter steps 1-5 (up to 20 layers), medians."""
    rs = [r for r in recs if r['group'] == 'tem']
    rows = []
    truths = []
    for r in rs:
        if r['truth'] not in truths:
            truths.append(r['truth'])
    for t in truths:
        sub = [r for r in rs if r['truth'] == t]
        noisy_bias = [np.median([max(abs(n[o] - i[o]) for n, i in zip(r['noisy'], r['ideal']))
                                 for r in sub]) for o in range(len(sub[0]['observables']))]
        for k in shots_of(sub[0]['runs']) + [None]:
            xs = [(r, x) for r in sub for x in r['runs'] if x['shots'] == k]
            cells = [truth_label(t, short=True) if k == shots_of(sub[0]['runs'])[0] else '',
                     '$\\infty$' if k is None else f'$10^{{{int(np.log10(k))}}}$',
                     sci(np.median([x['eta'] for _, x in xs]))]
            for o in range(len(sub[0]['observables'])):
                cells.append(sci(np.median([bias_ratio(r, x, o) for r, x in xs])))
            rows.append(' & '.join(cells) + '\\\\')
        rows.append('\\addlinespace')
        rows.insert(len(rows) - 1, '% largest noisy bias: ' + ', '.join(f'{b:.3g}' for b in noisy_bias))
    with open(os.path.join(RES, 'table_protocol_tem.tex'), 'w') as f:
        f.write('\n'.join(rows[:-1]) + '\n')


# --- the paper's circuits ----------------------------------------------------------
def fig_fig3(recs):
    rs = [r for r in recs if r['group'] == 'fig3']
    if not rs:
        return
    r = rs[0]
    steps = np.arange(1, r['steps'] + 1)
    names = r['observables']
    fig, axes = plt.subplots(1, len(names), figsize=(7.4, 2.4))
    cols = {10 ** 4: '#fdae6b', 10 ** 5: '#f16913', 10 ** 6: '#d94801', 10 ** 7: '#7f2704'}
    for o, ax in enumerate(axes):
        ax.plot(steps, [v[o] for v in r['ideal']], color='k', lw=1.2, label='ideal')
        ax.plot(steps, [v[o] for v in r['noisy']], color='#999999', lw=1, ls='--', label='noisy')
        ax.plot(steps, [v[o] for v in r['tem_true']], color='#1F4E79', lw=0, marker='s', ms=5,
                mfc='none', label='TEM, true noise')
        for x in r['runs']:
            if x['shots'] is None:
                continue
            ax.plot(steps, [v[o] for v in x['tem']], lw=0, marker='o', ms=2.5,
                    color=cols.get(x['shots']), label=f"TEM, $K=10^{{{int(np.log10(x['shots']))}}}$")
        ax.set_title(OBS_LABEL.get(names[o], names[o]))
        ax.set_xlabel('Trotter step')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=7, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, 'protocol_fig3.pdf'))
    plt.close(fig)


def table_fig3(recs):
    """Remaining fraction of the bias per observable (summed over the five
    Trotter steps) with the true inverse and with the learned ones, and the
    largest difference between TEM with the learned and the true inverse."""
    rs = [r for r in recs if r['group'] == 'fig3']
    if not rs:
        return
    r = rs[0]
    m = len(r['observables'])

    def frac(vals, o):
        return (sum(abs(t[o] - i[o]) for t, i in zip(vals, r['ideal']))
                / sum(abs(n[o] - i[o]) for n, i in zip(r['noisy'], r['ideal'])))

    rows = ['true noise & -- & ' + ' & '.join(f'{frac(r["tem_true"], o):.3f}' for o in range(m))
            + ' & --\\\\']
    for x in r['runs']:
        K = '$K=\\infty$' if x['shots'] is None else f"$K=10^{{{int(np.log10(x['shots']))}}}$"
        dev = max(abs(a - b) for t, u in zip(x['tem'], r['tem_true']) for a, b in zip(t, u))
        rows.append(f"learned, {K} & {sci(x['eta'])} & "
                    + ' & '.join(f'{frac(x["tem"], o):.3f}' for o in range(m))
                    + f' & {sci(dev)}\\\\')
    with open(os.path.join(RES, 'table_protocol_fig3.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


def table_fig4(recs):
    """Per depth: the noisy value of O_L (ideal 1), TEM with the true noise and
    with the noise learned from K shots per setting; the remaining fraction
    |TEM - 1| / |noisy - 1| and the bond dimension of B = M^dag(O_L)."""
    rs = [r for r in recs if r['group'] == 'fig4']
    if not rs:
        return
    rows = []
    for depth in sorted({r['depth'] for r in rs}):
        sub = [r for r in rs if r['depth'] == depth]
        true = [r for r in sub if r['part'] == 'true']
        bias = abs(true[0]['noisy'] - 1) if true else None
        if true:
            t = true[0]
            rows.append(f"{depth} & noisy & -- & {t['noisy']:.6f} & 1 & --\\\\")
            rows.append(f"{depth} & TEM, true noise & -- & {t['tem_true']:.6f} & "
                        f"{sci(abs(t['tem_true'] - 1) / bias)} & {t['bond_true']}\\\\")
        for x in sorted((x for r in sub for x in r['runs']), key=lambda x: x['shots'] or np.inf):
            K = '\\infty' if x['shots'] is None else f"10^{{{int(np.log10(x['shots']))}}}"
            frac = sci(abs(x['tem'] - 1) / bias) if bias else '--'
            rows.append(f"{depth} & TEM, learned, $K={K}$ & {sci(x['eta'])} & {x['tem']:.6f} & "
                        f"{frac} & {x['bond']}\\\\")
        rows.append('\\addlinespace')
    with open(os.path.join(RES, 'table_protocol_fig4.tex'), 'w') as f:
        f.write('\n'.join(rows[:-1]) + '\n')


def table_bond(recs):
    """TEM's bond growth with the true noise, SSP against its Pauli twirl."""
    rs = sorted((r for r in recs if r['group'] == 'bond'),
                key=lambda r: (r['depth'], r['part'] != 'ssp'))
    if not rs:
        return
    rows = [f"{r['depth']} & {'SSP' if r['part'] == 'ssp' else 'Pauli twirl'} & {r['noisy']:.4f} & "
            f"{r['tem_true']:.6f} & {sci(abs(r['tem_true'] - 1))} & {r['bond_true']} & "
            f"{r['tem_seconds']:.0f}\\\\" for r in rs]
    with open(os.path.join(RES, 'table_protocol_bond.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


def main(path=None):
    recs = load(path)
    fig_learning(recs)
    table_learning(recs)
    fig_tem(recs)
    table_tem(recs)
    fig_fig3(recs)
    table_fig3(recs)
    table_fig4(recs)
    table_bond(recs)


if __name__ == '__main__':
    main()
