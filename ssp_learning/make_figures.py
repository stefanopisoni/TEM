"""Figures and LaTeX tables for ssp_results.pdf, from results/step0.json,
results/step12.json and (if present) results/step3.json.  Writes
figures/*.pdf and results/table_*.tex."""

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
RES = os.path.join(HERE, 'results')
os.makedirs(FIG, exist_ok=True)

C_ALS, C_CP, C_MODEL = '#8c8c8c', '#1F4E79', '#D55E00'
C_A, C_FLOOR = '#7B3294', 'black'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
                     'figure.dpi': 150, 'axes.spines.top': False,
                     'axes.spines.right': False})


def load():
    with open(os.path.join(RES, 'step12.json')) as f:
        recs = json.load(f)
    with open(os.path.join(RES, 'step0.json')) as f:
        s0 = json.load(f)
    return recs, s0


def fam_label(r):
    if r['family'] == 'markov':
        return f"Markov $\\chi={r['kw']['chi']}$"
    return {'product': 'product', 'burst': 'burst', 'spl': 'Pauli–Lindblad',
            'lindblad': 'general Lindblad'}[r['family']]


def setting(r):
    kw = r['kw']
    if r['family'] == 'burst':
        return (fam_label(r), f"$a={kw['a']}$, $b={kw['b']}$")
    return (fam_label(r), kw.get('eps'))


def errs(rs, which):
    """Per-fit channel errors for a list of records."""
    out = []
    for r in rs:
        if which == 'als':
            out += [f['error'] for f in r['fits']]
        elif which == 'cp':
            out += [f['cp_fit']['error'] for f in r['fits'] if 'cp_fit' in f]
        elif which == 'model' and 'model' in r:
            out.append(r['model']['error'])
    return np.array(out)


def etas(rs, which, cf):
    out = []
    for r in rs:
        key = str(r['chi'] + cf)
        if which == 'floor':
            out.append(r['eta_floor'][key])
        elif which == 'A':
            out += [v['eta'] for v in r['route_a'][key]]
        elif which == 'B_als':
            out += [f['eta_B'][key] for f in r['fits']]
        elif which == 'B_cp':
            out += [f['cp_fit']['eta_B'][key] for f in r['fits'] if 'cp_fit' in f]
        elif which == 'B_model' and 'model' in r:
            out.append(r['model']['eta_B'][key])
    a = np.array(out, dtype=float)
    return a[np.isfinite(a)]


def clip(a, lo=1e-16):
    return np.maximum(a, lo)


# --- figure 1: Step 1 errors by family ---------------------------------------
def fig_step1_families(recs):
    main = [r for r in recs if r['group'] == 'main']
    fams = ['product', 'Markov $\\chi=2$', 'Markov $\\chi=3$', 'burst', 'Pauli–Lindblad']
    by = defaultdict(list)
    for r in main:
        by[fam_label(r)].append(r)
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    rng = np.random.default_rng(0)
    for i, fam in enumerate(fams):
        for k, (which, col, lab, mk) in enumerate([('als', C_ALS, 'ALS (unconstrained)', 'o'),
                                                   ('cp', C_CP, 'ALS + CP repair', 's'),
                                                   ('model', C_MODEL, 'hidden-Markov model', '^')]):
            e = clip(errs(by[fam], which))
            if len(e) == 0:
                continue
            x = i + (k - 1) * 0.25 + rng.uniform(-0.06, 0.06, len(e))
            ax.scatter(x, e, s=9, color=col, marker=mk, alpha=0.75,
                       label=lab if i == 1 else None, linewidths=0)
    ax.axhline(1, color='k', lw=0.6, ls=':')
    ax.text(-0.35, 1.4, r'$e=1$', fontsize=7, ha='left', va='bottom')
    ax.set_yscale('log')
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams)
    ax.set_ylabel(r'channel error $\|\hat E-E\|_F/\|E-I\|_F$')
    ax.set_ylim(1e-16, 1e2)
    ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.40), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'step1_families.pdf'))
    plt.close(fig)


# --- figure 2: Step 1 errors against noise strength --------------------------
def fig_step1_eps(recs):
    main = [r for r in recs if r['group'] == 'main' and r['family'] in ('markov', 'spl')]
    panels = ['Markov $\\chi=2$', 'Markov $\\chi=3$', 'Pauli–Lindblad']
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
    for ax, fam in zip(axes, panels):
        rs = [r for r in main if fam_label(r) == fam]
        eps = sorted({r['kw']['eps'] for r in rs})
        for which, col, lab, mk in [('als', C_ALS, 'ALS', 'o'), ('cp', C_CP, 'ALS + CP', 's'),
                                    ('model', C_MODEL, 'model', '^')]:
            med, lo, hi, xs = [], [], [], []
            for e in eps:
                v = clip(errs([r for r in rs if r['kw']['eps'] == e], which))
                if len(v) == 0:
                    continue
                xs.append(e)
                med.append(np.median(v))
                lo.append(v.min())
                hi.append(v.max())
            if xs:
                ax.plot(xs, med, marker=mk, color=col, ms=4, lw=1, label=lab)
                ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(fam)
        ax.set_xlabel(r'noise strength $\varepsilon$')
        ax.axhline(1, color='k', lw=0.6, ls=':')
    axes[0].set_ylabel('channel error')
    axes[0].legend(frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.42))
    axes[0].set_ylim(1e-16, 1e2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'step1_eps.pdf'))
    plt.close(fig)


# --- figure 3: where the error sits, by Pauli weight -------------------------
def fig_sectors(recs):
    sel = [r for r in recs if r['group'] == 'main' and r['family'] in ('markov', 'spl')
           and r['kw'].get('eps') == 0.05]
    panels = ['Markov $\\chi=2$', 'Markov $\\chi=3$', 'Pauli–Lindblad']
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
    for ax, fam in zip(axes, panels):
        rs = [r for r in sel if fam_label(r) == fam]
        a = np.array([f['sectors'] for r in rs for f in r['fits']])
        c = np.array([f['cp_fit']['sectors'] for r in rs for f in r['fits']])
        w = np.arange(a.shape[1])
        ax.bar(w - 0.2, clip(np.median(a, 0)), 0.4, color=C_ALS, label='ALS')
        ax.bar(w + 0.2, clip(np.median(c, 0)), 0.4, color=C_CP, label='ALS + CP')
        ax.set_yscale('log')
        ax.set_xticks(w)
        ax.set_xlabel('Pauli weight $w$ of the sector')
        ax.set_title(fam + r', $\varepsilon=0.05$')
        ax.set_ylim(1e-17, 1e1)
    axes[0].set_ylabel('error in sector / $\\|E-I\\|_F$')
    axes[0].legend(frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'step1_sectors.pdf'))
    plt.close(fig)


# --- figure 4: Step 2 residual noise against noise strength ------------------
def fig_step2(recs):
    main = [r for r in recs if r['group'] == 'main' and r['family'] in ('markov', 'spl')]
    panels = ['Markov $\\chi=2$', 'Markov $\\chi=3$', 'Pauli–Lindblad']
    curves = [('floor', 0, C_FLOOR, '--', '', r'exact $E^{-1}$, bond $\chi$'),
              ('floor', 2, C_FLOOR, '-', '', r'exact $E^{-1}$, bond $\chi+2$'),
              ('A', 0, C_A, '--', 'v', r'route A, bond $\chi$'),
              ('A', 2, C_A, '-', 'v', r'route A, bond $\chi+2$'),
              ('B_als', 2, C_ALS, '-', 'o', r'route B from ALS'),
              ('B_cp', 2, C_CP, '-', 's', r'route B from ALS + CP'),
              ('B_model', 2, C_MODEL, '-', '^', r'route B from model')]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    for ax, fam in zip(axes, panels):
        rs = [r for r in main if fam_label(r) == fam]
        eps = sorted({r['kw']['eps'] for r in rs})
        for which, cf, col, ls, mk, lab in curves:
            xs, med = [], []
            for e in eps:
                v = etas([r for r in rs if r['kw']['eps'] == e], which, cf)
                if len(v):
                    xs.append(e)
                    med.append(np.median(v))
            if xs:
                ax.plot(xs, clip(np.array(med)), ls=ls, marker=mk or None, ms=3.5,
                        color=col, lw=1, label=lab)
        ax.axhline(1, color='k', lw=0.6, ls=':')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(fam)
        ax.set_xlabel(r'noise strength $\varepsilon$')
    axes[0].set_ylabel(r'residual noise $\eta$')
    axes[0].set_ylim(1e-16, 1e2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(FIG, 'step2_eta.pdf'))
    plt.close(fig)


# --- figure 5: scaling of the model with N -----------------------------------
def fig_scaling(recs):
    sc = [r for r in recs if r['group'] == 'scaling']
    fams = sorted({fam_label(r) for r in sc})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    cols = {'Markov $\\chi=2$': '#1b9e77', 'Markov $\\chi=3$': '#d95f02', 'burst': '#7570b3'}
    for fam in fams:
        rs = [r for r in sc if fam_label(r) == fam]
        ns = sorted({r['n'] for r in rs})
        em = [np.median(clip(np.array([r['model']['error'] for r in rs if r['n'] == n]))) for n in ns]
        ea = [np.median(clip(errs([r for r in rs if r['n'] == n], 'als'))) for n in ns]
        ts = [np.median([r['model']['seconds'] for r in rs if r['n'] == n]) for n in ns]
        axes[0].plot(ns, em, marker='^', color=cols.get(fam), lw=1, ms=4, label=f'{fam}, model')
        axes[0].plot(ns, ea, marker='o', color=cols.get(fam), lw=1, ms=4, ls='--', label=f'{fam}, ALS')
        axes[1].plot(ns, ts, marker='^', color=cols.get(fam), lw=1, ms=4, label=fam)
    axes[0].set_yscale('log')
    axes[0].axhline(1, color='k', lw=0.6, ls=':')
    axes[0].set_xlabel('number of qubits $N$')
    axes[0].set_ylabel('channel error')
    axes[0].set_ylim(1e-16, 1e2)
    axes[0].legend(frameon=False, fontsize=6, ncol=2, loc='center left')
    axes[1].set_xlabel('number of qubits $N$')
    axes[1].set_ylabel('model fit time (s, 1 core)')
    axes[1].set_yscale('log')
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'scaling.pdf'))
    plt.close(fig)


# --- figure 6: the SSP Lindblad model ----------------------------------------
def fig_generator(recs):
    gen = [r for r in recs if r['group'] == 'generator']
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    marks = {0.01: 'o', 0.02: 's', 0.05: '^', 0.1: 'D'}
    for ax, fam in zip(axes, ('spl', 'lindblad')):
        rs = [r for r in gen if r['family'] == fam]
        for e in sorted(marks):
            sub = [r for r in rs if r['kw']['eps'] == e]
            ns = sorted({r['n'] for r in sub})
            em = [np.median(clip(np.array([r['model']['error'] for r in sub if r['n'] == n])))
                  for n in ns]
            eb = [np.median(clip(etas([r for r in sub if r['n'] == n], 'B_model', 2)))
                  for n in ns]
            ax.plot(ns, em, marker=marks[e], color=C_MODEL, lw=1, ms=4,
                    label=fr'$e$, $\varepsilon={e}$')
            ax.plot(ns, eb, marker=marks[e], color=C_CP, lw=1, ms=4, ls='--',
                    label=fr'$\eta$ (route B), $\varepsilon={e}$')
        als = [f['error'] for r in rs if r['n'] == 4 for f in r['fits']]
        if als:
            ax.scatter(np.full(len(als), 4.0), clip(np.array(als)), s=10, color=C_ALS,
                       zorder=3, label='ALS, $N=4$')
        ax.axhline(1, color='k', lw=0.6, ls=':')
        ax.set_yscale('log')
        ax.set_xticks([4, 6, 8, 10])
        ax.set_xlabel('number of qubits $N$')
        ax.set_title(fam_label(rs[0]) + ' noise')
    axes[0].set_ylabel(r'$e$ (solid), $\eta$ (dashed)')
    axes[0].set_ylim(1e-16, 1e2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(FIG, 'generator.pdf'))
    plt.close(fig)


# --- LaTeX tables -------------------------------------------------------------
def sci(x, digits=1):
    if x is None or not np.isfinite(x):
        return '--'
    if x < 0:
        return sci(-x, digits).replace('$', '$-', 1) if -x >= 1e-14 else r'$>-10^{-14}$'
    if x < 1e-14:
        return r'$<10^{-14}$'
    m, e = f'{x:.{digits}e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def tables(recs, s0):
    out = []
    # step 1 + step 2 summary per setting, N = 4
    main = [r for r in recs if r['group'] == 'main']
    order = ['product', 'Markov $\\chi=2$', 'Markov $\\chi=3$', 'burst', 'Pauli–Lindblad']
    keys = sorted({setting(r) for r in main},
                  key=lambda k: (order.index(k[0]), str(k[1])))
    rows1, rows2 = [], []
    for k in keys:
        rs = [r for r in main if setting(r) == k]
        chi = rs[0]['chi']
        par = k[1] if isinstance(k[1], str) else f'$\\varepsilon={k[1]}$'
        md = lambda a: float(np.median(a)) if len(a) else None   # noqa: E731
        cpv = [f['cp'] for r in rs for f in r['fits']]
        rows1.append(f"{k[0]} & {par} & {chi} & {sci(md(errs(rs, 'als')))} & "
                     f"{sci(min(cpv))} & {sci(md(errs(rs, 'cp')))} & "
                     f"{sci(md(errs(rs, 'model')))}\\\\")
        rows2.append(f"{k[0]} & {par} & {sci(md(etas(rs, 'floor', 0)))} & "
                     f"{sci(md(etas(rs, 'floor', 2)))} & {sci(md(etas(rs, 'A', 2)))} & "
                     f"{sci(md(etas(rs, 'B_als', 2)))} & {sci(md(etas(rs, 'B_cp', 2)))} & "
                     f"{sci(md(etas(rs, 'B_model', 2)))}\\\\")
    out.append('% table: step 1\n' + '\n'.join(rows1))
    out.append('% table: step 2\n' + '\n'.join(rows2))

    # N = 5 check
    n5 = [r for r in recs if r['group'] == 'n5']
    rows = []
    for e in sorted({r['kw']['eps'] for r in n5}):
        rs = [r for r in n5 if r['kw']['eps'] == e]
        rows.append(f"$\\varepsilon={e}$ & {len(errs(rs, 'als'))} & "
                    f"{sci(np.median(errs(rs, 'als')))} & {sci(np.median(errs(rs, 'cp')))} & "
                    f"{sci(np.max(errs(rs, 'cp')))} & {sci(np.median(etas(rs, 'B_cp', 2)))}\\\\")
    out.append('% table: n5\n' + '\n'.join(rows))

    # scaling
    sc = [r for r in recs if r['group'] == 'scaling']
    rows = []
    for fam in ['Markov $\\chi=2$', 'Markov $\\chi=3$', 'burst']:
        for n in sorted({r['n'] for r in sc}):
            rs = [r for r in sc if fam_label(r) == fam and r['n'] == n]
            if not rs:
                continue
            rows.append(f"{fam} & {n} & {rs[0]['model']['n_params']} & "
                        f"{sci(np.median([r['model']['residual'] for r in rs]))} & "
                        f"{sci(np.median([r['model']['error'] for r in rs]))} & "
                        f"{sci(np.median(etas(rs, 'B_model', 2)))} & "
                        f"{sci(np.median(etas(rs, 'floor', 2)))} & "
                        f"{sci(np.median(errs(rs, 'als')))} & "
                        f"{np.median([r['model']['seconds'] for r in rs]):.0f}\\\\")
    out.append('% table: scaling\n' + '\n'.join(rows))

    # SSP Lindblad model
    gen = [r for r in recs if r['group'] == 'generator']
    rows = []
    for fam in ('spl', 'lindblad'):
        for n in sorted({r['n'] for r in gen}):
            rs = [r for r in gen if r['family'] == fam and r['n'] == n]
            if not rs:
                continue
            rows.append(f"{fam_label(rs[0])} & {n} & {rs[0]['model']['n_params']} & "
                        f"{sci(np.max([r['model']['residual'] for r in rs]))} & "
                        f"{sci(np.median([r['model']['error'] for r in rs]))} & "
                        f"{sci(np.max([r['model']['error'] for r in rs]))} & "
                        f"{sci(np.median(etas(rs, 'B_model', 2)))} & "
                        f"{sci(np.median(etas(rs, 'floor', 2)))} & "
                        f"{np.median([r['model']['seconds'] for r in rs]):.1f}\\\\")
    out.append('% table: generator\n' + '\n'.join(rows))
    rows = [f"{fam_label({'family': d['family']})} & {d['n']} & {d['eps']} & {d['n_params']} & "
            f"{d['n_data']} & {sci(d['sv_min'])}\\\\" for d in s0.get('lindblad_model', [])]
    out.append('% table: lindblad model\n' + '\n'.join(rows))

    # step 0
    rows = [f"{d['family']} & {d['n']} & {d['n_eff']} & {d['deficiency']} & {d['formula']}\\\\"
            for d in s0['deficiency']]
    out.append('% table: deficiency\n' + '\n'.join(rows))
    rows = [f"{d['family']} & {d['ranks']} & {d['ranks_vacuum']} & {d['bonds']}\\\\"
            .replace('[', '(').replace(']', ')') for d in s0['hankel']]
    out.append('% table: hankel\n' + '\n'.join(rows))
    def cp_name(d):
        return d['family'] + (' $\\chi=%d$' % d['chi'] if 'chi' in d else '')

    rows = [f"{cp_name(d)} & {d['eps'] if d['eps'] else '--'} & "
            f"{sci(d['min'])} & {sci(d['max'])}\\\\" for d in s0['cp']]
    out.append('% table: cp\n' + '\n'.join(rows))
    rows = [f"{d['chi']} & {d['n']} & {d['eps']} & {d['n_params']} & {d['n_data']} & {sci(d['sv_min'])}\\\\"
            for d in s0['markov_model']]
    out.append('% table: markov model\n' + '\n'.join(rows))
    rows = [f"{d['n']} & {d['n_params']} & {d['n_data']} & {d['n_zero']}\\\\" for d in s0['edge_model']]
    out.append('% table: edge model\n' + '\n'.join(rows))

    with open(os.path.join(RES, 'tables.tex'), 'w') as f:
        f.write('\n\n'.join(out) + '\n')
    # one file per table, for \\input in ssp_results.tex
    for block in out:
        head, body = block.split('\n', 1)
        name = head.replace('% table: ', '').replace(' ', '_')
        with open(os.path.join(RES, f'table_{name}.tex'), 'w') as f:
            f.write(body + '\n')


# --- Step 3: shot noise ---------------------------------------------------------
STEP3_FAMS = (('spl', 'Pauli–Lindblad'), ('lindblad', 'general Lindblad'),
              ('markov', 'Markov $\\chi=2$'), ('burst', 'burst'))
N_COLORS = {4: '#fdae6b', 6: '#f16913', 8: '#d94801', 10: '#7f2704'}


def load_step3():
    path = os.path.join(RES, 'step3.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in json.load(f) if 'error' not in r]


def step3_series(rs, which, shots):
    """Median over channels and realisations of a per-run quantity, per K."""
    out = []
    for K in shots:
        vals = []
        for r in rs:
            for run in r['runs']:
                if run['shots'] != K:
                    continue
                if which == 'data':
                    vals.append(run['data_error'])
                elif which.startswith('eta_'):
                    src = which[4:]
                    if src in run:
                        vals.append(run[src]['eta_B'][str(r['chi'] + 2)])
                elif which in run:
                    vals.append(run[which]['error'])
        vals = np.array(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        out.append(np.median(vals) if len(vals) else np.nan)
    return np.array(out)


def _sqrt_guide(ax, shots, top):
    k = np.array([shots[0], shots[-1]], dtype=float)
    ax.plot(k, top * np.sqrt(k[0] / k), color='#999999', lw=0.8, ls=':')


def fig_step3_shots(rs3):
    shots = sorted({run['shots'] for r in rs3 for run in r['runs']})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.1), sharex=True, sharey='row')
    for col, (fam, title) in enumerate(STEP3_FAMS):
        rs = [r for r in rs3 if r['family'] == fam]
        for row, which in enumerate(('model', 'eta_model')):
            ax = axes[row, col]
            for n in sorted({r['n'] for r in rs}):
                for eps, ls in ((0.05, '-'), (0.01, '--'), (None, '-')):
                    sub = [r for r in rs if r['n'] == n and r['kw'].get('eps') == eps]
                    if not sub:
                        continue
                    ax.plot(shots, step3_series(sub, which, shots), color=N_COLORS[n], ls=ls,
                            marker='o', ms=2.5, lw=1, label=f'$N={n}$' if ls == '-' else None)
            _sqrt_guide(ax, shots, 1.0)
            ax.axhline(1, color='k', lw=0.5, ls='-', alpha=0.3)
            ax.set_xscale('log')
            ax.set_yscale('log')
            if row == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel('shots per setting $K$')
        axes[0, col].legend(frameon=False, fontsize=6, loc='lower left')
    axes[0, 0].set_ylabel('channel error $e$')
    axes[1, 0].set_ylabel(r'residual noise $\eta$ (route B)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'step3_shots.pdf'))
    plt.close(fig)


def fig_step3_n4(rs3):
    rs3 = [r for r in rs3 if r['als']]
    if not rs3:
        return
    shots = sorted({run['shots'] for r in rs3 for run in r['runs']})
    groups = [('Markov $\\chi=2$, $\\varepsilon=0.01$',
               lambda r: r['family'] == 'markov' and r['kw']['eps'] == 0.01),
              ('Markov $\\chi=2$, $\\varepsilon=0.05$',
               lambda r: r['family'] == 'markov' and r['kw']['eps'] == 0.05),
              ('burst', lambda r: r['family'] == 'burst')]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, (title, sel) in zip(axes, groups):
        rs = [r for r in rs3 if sel(r)]
        ax.plot(shots, step3_series(rs, 'data', shots), color='k', lw=1, ls='--', label='data error')
        ax.plot(shots, step3_series(rs, 'als', shots), color=C_ALS, marker='o', ms=3, lw=1, label='ALS')
        ax.plot(shots, step3_series(rs, 'cp', shots), color=C_CP, marker='s', ms=3, lw=1,
                label='ALS + CP repair')
        ax.plot(shots, step3_series(rs, 'model', shots), color=C_MODEL, marker='^', ms=3, lw=1,
                label='hidden-Markov model')
        _sqrt_guide(ax, shots, 1.0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(title)
        ax.set_xlabel('shots per setting $K$')
    axes[0].set_ylabel('channel error $e$ ($N=4$)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, 'step3_n4.pdf'))
    plt.close(fig)


def shots_to_reach(shots, med, target):
    """K at which the median curve `med` reaches `target`, by log-log
    interpolation between grid points; a LaTeX string."""
    shots = np.asarray(shots, dtype=float)
    if med[0] <= target:
        return f'$<10^{{{int(np.log10(shots[0]))}}}$'
    for i in range(len(shots) - 1):
        if med[i] > target >= med[i + 1]:
            t = np.log(med[i] / target) / np.log(med[i] / med[i + 1])
            return sci(np.exp(np.log(shots[i]) + t * np.log(shots[i + 1] / shots[i])))
    return f'$>10^{{{int(np.log10(shots[-1]))}}}$'


def tables_step3(rs3):
    """Per setting: data error and e at K = 10^4, their ratio, K needed for
    eta = 0.1 and 0.01, chi^2/dof and fit time (medians)."""
    rows = []
    for fam, title in STEP3_FAMS:
        rs = [r for r in rs3 if r['family'] == fam]
        for eps in sorted({r['kw'].get('eps', -1) for r in rs}):
            for n in sorted({r['n'] for r in rs}):
                sub = [r for r in rs if r['n'] == n and r['kw'].get('eps', -1) == eps]
                if not sub:
                    continue
                shots = sorted({run['shots'] for r in sub for run in r['runs']})
                i4 = shots.index(10 ** 4)
                d4 = step3_series(sub, 'data', shots)[i4]
                e4 = step3_series(sub, 'model', shots)[i4]
                eta = step3_series(sub, 'eta_model', shots)
                chi2 = np.median([run['model']['chi2_dof'] for r in sub for run in r['runs']])
                secs = np.median([run['model']['seconds'] for r in sub for run in r['runs']])
                rows.append(f"{title} & {'--' if eps < 0 else eps} & {n} & {sub[0]['n_params']} & "
                            f"{sci(d4)} & {sci(e4)} & {d4 / e4:.0f} & "
                            f"{shots_to_reach(shots, eta, 0.1)} & {shots_to_reach(shots, eta, 0.01)} & "
                            f"{chi2:.2f} & {secs:.0f}\\\\")
    with open(os.path.join(RES, 'table_step3.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')
    # N = 4 comparison at each K
    rows = []
    n4 = [r for r in rs3 if r['als']]
    for fam, title in STEP3_FAMS:
        for eps in sorted({r['kw'].get('eps', -1) for r in n4 if r['family'] == fam}):
            sub = [r for r in n4 if r['family'] == fam and r['kw'].get('eps', -1) == eps]
            shots = sorted({run['shots'] for r in sub for run in r['runs']})
            med = {w: step3_series(sub, w, shots) for w in ('data', 'als', 'cp', 'model')}
            for i, K in enumerate(shots):
                rows.append(f"{title} & {'--' if eps < 0 else eps} & $10^{{{int(np.log10(K))}}}$ & "
                            + ' & '.join(sci(med[w][i]) for w in ('data', 'als', 'cp', 'model'))
                            + '\\\\')
    with open(os.path.join(RES, 'table_step3_n4.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


def table_step3_positivity():
    path = os.path.join(RES, 'step3_positivity.json')
    if not os.path.exists(path):
        return
    with open(path) as f:
        recs = json.load(f)
    rows = []
    for eps in sorted({r['eps'] for r in recs}, reverse=True):
        for K in sorted({r['shots'] for r in recs}):
            sub = [r for r in recs if r['eps'] == eps and r['shots'] == K]
            eu = np.median([r['e_unconstrained'] for r in sub])
            ec = np.median([r['e_cptp'] for r in sub])
            neg = np.median([r['negative'] for r in sub])
            rows.append(f"{eps} & $10^{{{int(np.log10(K))}}}$ & {sci(eu)} & {sci(ec)} & "
                        f"{eu / ec:.2f} & {neg:.0f} of {sub[0]['n_constraints']}\\\\")
    with open(os.path.join(RES, 'table_step3_positivity.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


# --- model mismatch -------------------------------------------------------------
MM_MODELS = (('lindblad', 'Lindblad'), ('markov', 'hidden-Markov'))
MM_DOF = {'lindblad': lambda n: 9 * n + 81 * n * (n - 1) // 2 - (9 * n + 9 * (n - 1)),
          'markov': lambda n: 9 * n + 81 * n * (n - 1) // 2 - (1 + 2 * (n - 1) + 12 * n)}


def load_mismatch():
    path = os.path.join(RES, 'mismatch.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in json.load(f) if 'error' not in r]


def mm_label(t):
    base = {'markov': 'Markov', 'burst': 'burst', 'spl': 'Pauli–Lindblad',
            'lindblad': 'general Lindblad', 'corrot': 'corr. rotations'}[t['family']]
    if t['family'] == 'corrot':
        return f"{base}, $\\sigma={t['sigma']}$"
    if 'kind' in t:
        par = r'\gamma' if t['kind'] == 'ad' else r'\phi'
        kind = 'ampl. damping' if t['kind'] == 'ad' else 'ZZ'
        return f"{base} + {kind}, ${par}={t['strength']}$"
    return base


def mm_settings(rm):
    out = []
    for r in rm:
        key = json.dumps(r['truth'], sort_keys=True)
        if key not in [k for k, _ in out]:
            out.append((key, r['truth']))
    return out


def mm_p(run, name, n):
    from scipy.stats import chi2
    dof = MM_DOF[name](n)
    return float(chi2.sf(run[name]['chi2_dof'] * dof, dof))


def mm_selected(run):
    return min((m for m, _ in MM_MODELS), key=lambda m: run[m]['chi2_dof'])


def detect_k(rs, pfun, shots, alpha=0.01):
    """Smallest K at which at least half of the data sets give p < alpha."""
    for K in shots:
        ps = [pfun(run, r['n']) for r in rs for run in r['runs'] if run['shots'] == K]
        if np.mean(np.array(ps) < alpha) >= 0.5:
            return f'$10^{{{int(np.log10(K))}}}$'
    return f'$>10^{{{int(np.log10(shots[-1]))}}}$'


def tables_mismatch(rm):
    rows_a, rows_b = [], []
    shots = sorted({run['shots'] for r in rm for run in r['runs']})
    for key, t in mm_settings(rm):
        rs = [r for r in rm if json.dumps(r['truth'], sort_keys=True) == key]
        med = lambda f: float(np.median([f(r) for r in rs]))   # noqa: E731
        viol = med(lambda r: r['violation'])
        cells = [mm_label(t), sci(viol) if viol > 1e-14 else '0']
        for m, _ in MM_MODELS:
            cells.append(sci(med(lambda r: r['exact'][m]['residual'])))
        for m, _ in MM_MODELS:
            cells.append(sci(med(lambda r: r['exact'][m]['error'])))
        for m, _ in MM_MODELS:
            cells.append(sci(med(lambda r: r['exact'][m]['eta_B'])))
        rows_a.append(' & '.join(cells) + '\\\\')
        cells = [mm_label(t)]
        for m, _ in MM_MODELS:
            cells.append(detect_k(rs, lambda run, n, m=m: mm_p(run, m, n), shots))
        cells.append(detect_k(rs, lambda run, n: run['null']['p'], shots))
        for K in (10 ** 4, 10 ** 6):
            runs = [run for r in rs for run in r['runs'] if run['shots'] == K]
            sel = [mm_selected(run) for run in runs]
            cells.append(sci(float(np.median([run[s]['eta_B'] for run, s in zip(runs, sel)]))))
        names = dict(MM_MODELS)
        last = [mm_selected(run) for r in rs for run in r['runs'] if run['shots'] == shots[-1]]
        top = max(set(last), key=last.count)
        cells.append(f"{names[top]} ({last.count(top)}/{len(last)})")
        rows_b.append(' & '.join(cells) + '\\\\')
    with open(os.path.join(RES, 'table_mismatch_exact.tex'), 'w') as f:
        f.write('\n'.join(rows_a) + '\n')
    with open(os.path.join(RES, 'table_mismatch_shots.tex'), 'w') as f:
        f.write('\n'.join(rows_b) + '\n')


def fig_mismatch(rm):
    """Top: residual noise eta of route B against K.  Bottom: the statistic
    that detects the mismatch (model chi^2/dof, or the SSP null test)."""
    shots = sorted({run['shots'] for r in rm for run in r['runs']})
    own = {'markov': 'markov', 'burst': 'markov', 'spl': 'lindblad', 'lindblad': 'lindblad'}
    other = {'markov': 'lindblad', 'lindblad': 'markov'}
    cols = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']

    def med(rs, f, K):
        return np.median([f(run) for r in rs for run in r['runs'] if run['shots'] == K])

    def group(sel):
        return [(t, [r for r in rm if json.dumps(r['truth'], sort_keys=True) == k])
                for k, t in mm_settings(rm) if sel(t)]

    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.2), sharex=True)
    # cross-family: own model solid, other model dashed
    for i, (t, rs) in enumerate(group(lambda t: t['family'] != 'corrot' and 'kind' not in t)):
        m_own = own[t['family']]
        for m, ls in ((m_own, '-'), (other[m_own], '--')):
            axes[0, 0].plot(shots, [med(rs, lambda run: run[m]['eta_B'], K) for K in shots],
                            color=cols[i], ls=ls, marker='o', ms=2.5, lw=1,
                            label=mm_label(t) if ls == '-' else None)
            axes[1, 0].plot(shots, [med(rs, lambda run: run[m]['chi2_dof'], K) for K in shots],
                            color=cols[i], ls=ls, marker='o', ms=2.5, lw=1)
    # correlated rotations: both models
    for i, (t, rs) in enumerate(group(lambda t: t['family'] == 'corrot')):
        for m, ls in (('lindblad', '-'), ('markov', '--')):
            axes[0, 1].plot(shots, [med(rs, lambda run: run[m]['eta_B'], K) for K in shots],
                            color=cols[i], ls=ls, marker='o', ms=2.5, lw=1,
                            label=f"$\\sigma={t['sigma']}$" if ls == '-' else None)
            axes[1, 1].plot(shots, [med(rs, lambda run: run[m]['chi2_dof'], K) for K in shots],
                            color=cols[i], ls=ls, marker='o', ms=2.5, lw=1)
    # non-SSP: the model of the base family; colour = strength, style = base
    for c, kind, par in ((2, 'ad', r'\gamma'), (3, 'zz', r'\phi')):
        sets = sorted(group(lambda t, kind=kind: t.get('kind') == kind),
                      key=lambda x: (x[0]['strength'], x[0]['family'] != 'spl'))
        strengths = sorted({t['strength'] for t, _ in sets})
        for t, rs in sets:
            col = cols[strengths.index(t['strength'])]
            ls = '-' if t['family'] == 'spl' else '--'
            m = own[t['family']]
            axes[0, c].plot(shots, [med(rs, lambda run: run[m]['eta_B'], K) for K in shots],
                            color=col, ls=ls, marker='o', ms=2.5, lw=1,
                            label=f"${par}={t['strength']}$" if ls == '-' else None)
            axes[0, c].axhline(np.median([r['violation'] for r in rs]), color=col, lw=0.6, ls=':')
            axes[1, c].plot(shots, [med(rs, lambda run: run['null']['chi2'] / run['null']['dof'], K)
                                    for K in shots], color=col, ls=ls, marker='o', ms=2.5, lw=1)
    titles = ('other family', 'correlated rotations', 'amplitude damping', 'ZZ crosstalk')
    for c in range(4):
        axes[0, c].set_title(titles[c])
        axes[0, c].set_yscale('log')
        axes[0, c].set_ylim(2e-3, 1)
        axes[0, c].legend(frameon=False, fontsize=5.5, loc='lower left')
        axes[1, c].set_yscale('log')
        axes[1, c].set_xscale('log')
        axes[1, c].axhline(1, color='k', lw=0.5, alpha=0.4)
        axes[1, c].set_xlabel('shots per setting $K$')
    axes[0, 0].set_ylabel(r'$\eta$ (route B)')
    axes[1, 0].set_ylabel(r'model $\chi^2/$dof')
    axes[1, 2].set_ylabel(r'null test $\chi^2/$dof')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'mismatch.pdf'))
    plt.close(fig)


def main():
    recs, s0 = load()
    fig_step1_families(recs)
    fig_step1_eps(recs)
    fig_sectors(recs)
    fig_step2(recs)
    if any(r['group'] == 'scaling' for r in recs):
        fig_scaling(recs)
    if any(r['group'] == 'generator' for r in recs):
        fig_generator(recs)
    tables(recs, s0)
    rs3 = load_step3()
    if rs3:
        fig_step3_shots(rs3)
        fig_step3_n4(rs3)
        tables_step3(rs3)
    table_step3_positivity()
    rm = load_mismatch()
    if rm:
        fig_mismatch(rm)
        tables_mismatch(rm)


if __name__ == '__main__':
    main()
