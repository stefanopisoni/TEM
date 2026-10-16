"""Step 0: what do two-qubit data determine, for physical (CPTP) noise?

Run before any fitting.  For every test family in `channels`:

  (a) complete positivity of the test channels themselves, against the
      E = I + eps R channels used in the first round of probes (probes_v1.py);
  (b) the bond dimension, read off the two-qubit Hankel matrices;
  (c) the number of MPO parameters the two-qubit data leave undetermined,
      against 9 (chi - 1)^2 (N - 2);
  (d) the same question for the hidden-Markov model, which is CPTP by
      construction (smallest singular value of the column-normalised data
      Jacobian; finite differences, floor ~1e-9);
  (e) the same for its edge-emission variant at chi = 4;
  (f) the same for the SSP Lindblad model (lindblad_ansatz.py), at
      Pauli-Lindblad and general-Lindblad test channels.

Writes results/step0.json.  About two minutes.
"""

import json
import os
import warnings

import numpy as np

import channels
import ssp
from identify import hankel_ranks, jacobian_rank
from lindblad_ansatz import LindbladAnsatz
from markov_ansatz import MarkovAnsatz
from positivity import cp_violation

warnings.filterwarnings('ignore', category=RuntimeWarning)   # Accelerate noise

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = [('product', {'eps': 0.05}),
            ('markov', {'chi': 2, 'eps': 0.05}),
            ('markov', {'chi': 3, 'eps': 0.05}),
            ('burst', {}),
            ('spl', {'eps': 0.05})]


def label(fam, kw):
    return fam + (f" chi={kw['chi']}" if 'chi' in kw else '')


def main():
    rng = np.random.default_rng(2026)
    out = {'cp': [], 'hankel': [], 'deficiency': [], 'markov_model': []}

    print('(a) lambda_min / lambda_max of the Choi matrix, N = 4, five channels')
    for eps in (0.02, 0.05, 0.15):
        for chi in (2, 3):
            v = [cp_violation(ssp.random_ssp_channel(4, chi, rng, eps=eps))[0]
                 for _ in range(5)]
            out['cp'].append({'family': 'I + eps R', 'chi': chi, 'eps': eps,
                              'min': min(v), 'max': max(v)})
            print(f'   I + eps R   chi={chi} eps={eps}: {min(v):+.1e} .. {max(v):+.1e}')
    for fam, kw in FAMILIES:
        for eps in ((0.02, 0.05, 0.15) if 'eps' in kw else (None,)):
            kw2 = dict(kw, **({'eps': eps} if eps else {}))
            v = [cp_violation(channels.make(fam, 4, rng, **kw2)[0])[0] for _ in range(5)]
            out['cp'].append({'family': label(fam, kw), 'eps': eps,
                              'min': min(v), 'max': max(v)})
            print(f'   {label(fam, kw):<12} eps={eps}: {min(v):+.1e} .. {max(v):+.1e}')

    print('(b) rank of the two-qubit Hankel matrix at every cut, N = 6')
    for fam, kw in FAMILIES:
        c, _, chi = channels.make(fam, 6, rng, **kw)
        ranks = [r['rank'] for r in hankel_ranks(c)]
        ranks_v = [r['rank'] for r in hankel_ranks(c, vacuum=True)]
        bonds = ssp.bond_dims(c)
        out['hankel'].append({'family': label(fam, kw), 'ranks': ranks,
                              'ranks_vacuum': ranks_v, 'bonds': bonds})
        print(f'   {label(fam, kw):<12} ranks {ranks}  with vacuum {ranks_v}  bonds {bonds}')

    print('(c) parameters left undetermined by two-qubit data (full MPO model)')
    for fam, kw in FAMILIES:
        for n in (4, 5, 6):
            c, _, chi = channels.make(fam, n, rng, **kw)
            info = jacobian_rank(c)
            pred = 9 * sum((a - 1) * (b - 1) for a, b in
                           zip([1] + ssp.bond_dims(c), ssp.bond_dims(c) + [1]))
            out['deficiency'].append({'family': label(fam, kw), 'n': n, 'chi': chi,
                                      'n_eff': info['n_eff'], 'rank': info['rank'],
                                      'deficiency': info['deficiency'], 'formula': pred})
            print(f'   {label(fam, kw):<12} N={n}: params {info["n_eff"]:4d} '
                  f'deficiency {info["deficiency"]:4d}  formula {pred:4d}')

    print('(d) hidden-Markov model: smallest normalised singular value of the Jacobian')
    for chi in (2, 3):
        for n in (4, 6, 8):
            for eps in (0.02, 0.05, 0.2):
                par = channels.markov_params(n, chi, rng, eps)
                an = MarkovAnsatz(n, chi)
                J = an.jacobian(an.theta_from_params(par), h=1e-5)
                s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
                out['markov_model'].append({'chi': chi, 'n': n, 'eps': eps,
                                            'n_params': an.n_params,
                                            'n_data': J.shape[0],
                                            'sv_min': float(s[-1]),
                                            'sv_max': float(s[0])})
                print(f'   chi={chi} N={n} eps={eps}: params {an.n_params:3d} '
                      f'data {J.shape[0]:4d}  smallest sv {s[-1]:.1e}')

    print('(e) edge-emission model, chi = 4: near-zero singular values')
    out['edge_model'] = []
    for n in (4, 5):
        an = MarkovAnsatz(n, 4, emission='edge')
        J = an.jacobian(an.random_theta(rng, eps=0.05), h=1e-5)
        s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
        nz = int((s < 1e-8).sum())
        out['edge_model'].append({'n': n, 'n_params': an.n_params,
                                  'n_data': J.shape[0], 'n_zero': nz})
        print(f'   N={n}: params {an.n_params} data {J.shape[0]} '
              f'singular values below 1e-8: {nz}')

    print('(f) SSP Lindblad model: smallest normalised singular value of the Jacobian,')
    print('    in channel coordinates (rotation, Kossakowski c, pair rates)')
    out['lindblad_model'] = []
    for fam in ('spl', 'lindblad'):
        for n in (4, 6, 8):
            for eps in (0.02, 0.05, 0.2):
                _, par, _ = channels.make(fam, n, rng, eps=eps)
                an = LindbladAnsatz(n)
                J = an.jacobian_x(an.x_from_params(par))
                s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
                out['lindblad_model'].append({'family': fam, 'n': n, 'eps': eps,
                                              'n_params': an.n_params,
                                              'n_data': J.shape[0],
                                              'sv_min': float(s[-1])})
                print(f'   {fam:<9} N={n} eps={eps}: params {an.n_params:3d} '
                      f'data {J.shape[0]:4d}  smallest sv {s[-1]:.1e}')

    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'step0.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
