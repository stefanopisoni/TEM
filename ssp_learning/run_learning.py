"""Steps 1 and 2 of the plan on physical (CPTP) noise.

Step 1, learn E from its exact two-qubit data, three ways:
  ALS     unconstrained bond-chi SSP MPO (ALS + Gauss-Newton polish), from
          three random starts;
  ALS+CP  the same fits moved along the blind directions until the Choi
          matrix is PSD (`positivity.cp_repair`; dense, N <= 5);
  model   the hidden-Markov model, CPTP by construction (`markov_ansatz`;
          Markov, burst and product families only).
Error: e = ||E_est - E||_F / ||E - I||_F.

Step 2, learn E^-1, with residual noise eta = ||F E - I||_F / ||E - I||_F:
  floor   exact E^-1 truncated to bond chi_F (best possible at that bond);
  route A invert the two-qubit data block by block, fit F of bond chi_F;
  route B invert the Step-1 estimate as an MPO (Newton-Schulz), truncate.
chi_F in {chi, chi + 2}.

Groups:
  main     N = 4, every family and noise strength, 4 channels each;
  n5       N = 5, Markov chi = 2, ALS and ALS+CP;
  scaling  N = 4 ... 10, model and ALS only (no dense Choi needed);
  generator  SSP Lindblad model (lindblad_ansatz) on Pauli-Lindblad and
           general-Lindblad noise, N = 4 ... 10, all noise strengths.

Writes results/step12.json (or $SSP_RESULTS), resuming from it; $SSP_WORKERS
processes (default 8).  `python run_learning.py <group> ...` runs only the
named groups.  The full set takes several hours: run it on the cluster
(submit_ssp_learning.slurm).
"""

import os
for _v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')       # parallelism is over processes

import json            # noqa: E402
import sys             # noqa: E402
import time            # noqa: E402
import warnings        # noqa: E402
from multiprocessing import Pool   # noqa: E402

import numpy as np     # noqa: E402

import channels        # noqa: E402
import ssp             # noqa: E402
from identify import (fit_full_mpo, invert_data, noise_rel_error,   # noqa: E402
                      residual_noise, sector_errors)
from lindblad_ansatz import LindbladAnsatz  # noqa: E402
from markov_ansatz import MarkovAnsatz     # noqa: E402
from positivity import cp_repair, cp_violation   # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # Accelerate noise

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = (0.01, 0.02, 0.05, 0.1)
CHANNELS = 4
INITS = 3


def jobs():
    out = []
    seed = 1000

    def add(group, fam, kw, n, k, **opts):
        nonlocal seed
        for _ in range(k):
            seed += 1
            out.append(dict(group=group, family=fam, kw=kw, n=n, seed=seed, **opts))

    add('main', 'product', {'eps': 0.05}, 4, CHANNELS, do_cp=True, fit_model=True)
    for chi in (2, 3):
        for e in EPS:
            add('main', 'markov', {'chi': chi, 'eps': e}, 4, CHANNELS, do_cp=True, fit_model=True)
    for a, b in ((0.02, 0.3), (0.05, 0.1)):
        add('main', 'burst', {'a': a, 'b': b}, 4, CHANNELS, do_cp=True, fit_model=True)
    for e in EPS:
        add('main', 'spl', {'eps': e}, 4, CHANNELS, do_cp=True, fit_model=False)
    for e in (0.02, 0.05):
        add('n5', 'markov', {'chi': 2, 'eps': e}, 5, 3, do_cp=True, fit_model=False)
    for n in (4, 6, 8, 10):
        add('scaling', 'markov', {'chi': 2, 'eps': 0.05}, n, 3, do_cp=False, fit_model=True)
        add('scaling', 'burst', {}, n, 3, do_cp=False, fit_model=True)
        if n <= 8:      # chi = 3 model fits take ~7 min per start at N = 8
            add('scaling', 'markov', {'chi': 3, 'eps': 0.05}, n, 3, do_cp=False, fit_model=True)
    # appended last, so the seeds of the jobs above are unchanged
    # SSP Lindblad model on Pauli-Lindblad and general-Lindblad noise
    for fam in ('spl', 'lindblad'):
        for n in (4, 6, 8, 10):
            for e in EPS:
                add('generator', fam, {'eps': e}, n, 3, do_cp=False, fit_model=True,
                    als_fits=1 if n == 4 else 0)
    return out


def inverse_eta(est, true, chis_f, exact=None):
    """eta of the inverse of `est`, truncated to each bond chi_F in chis_f.

    The inverse is Newton-Schulz (dense for N <= 6 if that diverges), or
    `exact`, a closed-form inverse, where neither is available.  NaN if no
    inverse is available."""
    X = ssp.inverse(est)
    if X is None:
        X = exact
    if X is None:
        return {str(cf): float('nan') for cf in chis_f}
    return {str(cf): residual_noise(ssp.compress(X, max_bond=cf), true) for cf in chis_f}


def run(job):
    t0 = time.time()
    rng = np.random.default_rng(job['seed'])
    n = job['n']
    E, par, chi = channels.make(job['family'], n, rng, **job['kw'])
    data = ssp.local_vector(E)
    idn = ssp.identity_cores(n)
    dense_ok = n <= 5
    chis_f = (chi, chi + 2)
    rec = dict(job, chi=chi, noise=ssp.distance(E, idn) / ssp.frobenius(idn))
    if dense_ok:
        rec['cp_true'] = cp_violation(E)[0]

    # --- Step 2 floor: the exact inverse at bond chi_F --------------------
    Einv = ssp.inverse(E)
    rec['closed_form_inverse'] = Einv is None and job['family'] in ('spl', 'lindblad')
    if rec['closed_form_inverse']:      # Newton-Schulz fails for strong noise at N >= 8
        Einv = channels.lindblad_inverse_cores(par['rot'], par['c'], par['pair'])
    if Einv is None:
        rec['eta_floor'] = {str(cf): float('nan') for cf in chis_f}
        rec['route_a_data_check'] = float('nan')
    else:
        rec['eta_floor'] = {str(cf): residual_noise(ssp.compress(Einv, max_bond=cf), E)
                            for cf in chis_f}
        rec['route_a_data_check'] = float(np.abs(invert_data(data, n)
                                                 - ssp.local_vector(Einv)).max())

    # --- Step 1: unconstrained fits, then CP repair -----------------------
    rec['fits'] = []
    n_als = job.get('als_fits', INITS if job['group'] != 'scaling' else 1)
    for i in range(n_als):
        f, res = fit_full_mpo(data, n, chi, rng)
        r = {'residual': res, 'error': noise_rel_error(f, E),
             'eta_B': inverse_eta(f, E, chis_f)}
        if dense_ok:
            r['cp'] = cp_violation(f)[0]
            r['sectors'] = sector_errors(f, E).tolist()
        if job['do_cp'] and dense_ok:
            g, hist = cp_repair(f)
            r['cp_fit'] = {
                'residual': float(np.linalg.norm(ssp.local_vector(g) - data)
                                  / np.linalg.norm(data)),
                'error': noise_rel_error(g, E), 'cp': cp_violation(g)[0],
                'neg_part': hist[-1], 'sweeps': len(hist) - 1,
                'sectors': sector_errors(g, E).tolist(),
                'eta_B': inverse_eta(g, E, chis_f)}
        rec['fits'].append(r)

    # --- Step 1: the CPTP-by-construction model ---------------------------
    if job['fit_model']:
        an = (LindbladAnsatz(n) if job['family'] in ('spl', 'lindblad')
              else MarkovAnsatz(n, chi))
        t = time.time()
        m, res, theta = an.fit(data, rng, starts=4)
        rec['model'] = {'residual': res, 'error': noise_rel_error(m, E),
                        'seconds': time.time() - t, 'n_params': an.n_params}
        exact = an.inverse_cores(theta) if hasattr(an, 'inverse_cores') else None
        rec['model']['eta_B'] = inverse_eta(m, E, chis_f, exact)

    # --- Step 2 route A: fit the inverse to inverted data -----------------
    if job['group'] not in ('scaling', 'generator'):
        dinv = invert_data(data, n)
        rec['route_a'] = {}
        for cf in chis_f:
            vals = []
            for i in range(2):
                F, res = fit_full_mpo(dinv, n, cf, rng)
                vals.append({'residual': res, 'eta': residual_noise(F, E)})
            rec['route_a'][str(cf)] = vals

    rec['seconds'] = time.time() - t0
    return rec


def key(job):
    return (job['group'], job['family'], json.dumps(job['kw'], sort_keys=True),
            job['n'], job['seed'])


def safe_run(job):
    """`run`, with any failure recorded instead of stopping the pool."""
    try:
        return run(job)
    except Exception as exc:     # noqa: BLE001
        return dict(job, error=repr(exc))


def main():
    todo = jobs()
    if len(sys.argv) > 1:
        todo = [j for j in todo if j['group'] in sys.argv[1:]]
    # longest first, so the pool drains evenly
    cost = {'spl': 5, 'lindblad': 5, 'markov': 2, 'burst': 1, 'product': 0}
    todo.sort(key=lambda j: -(cost[j['family']] + j['kw'].get('chi', 0) + 2 * j['n']))
    # resume: keep finished jobs from an earlier, interrupted run
    path = os.environ.get('SSP_RESULTS', os.path.join(HERE, 'results', 'step12.json'))
    results = []
    if os.path.exists(path):
        with open(path) as f:
            results = [r for r in json.load(f) if 'error' not in r]
    done = {key(r) for r in results}
    todo = [j for j in todo if key(j) not in done]
    print(f'{len(todo)} jobs to run, {len(results)} already done')
    with Pool(int(os.environ.get('SSP_WORKERS', 8))) as pool:
        for k, rec in enumerate(pool.imap_unordered(safe_run, todo)):
            results.append(rec)
            msg = f"[{len(results)}] {rec['group']} {rec['family']} {rec['kw']} N={rec['n']}"
            if 'error' in rec:
                print(msg + ' FAILED ' + rec['error'], flush=True)
                continue
            if rec['fits']:
                msg += f" ALS e={rec['fits'][0]['error']:.2e}"
            if rec['fits'] and 'cp_fit' in rec['fits'][0]:
                msg += f" CP e={rec['fits'][0]['cp_fit']['error']:.2e}"
            if isinstance(rec.get('model'), dict):
                msg += f" model e={rec['model']['error']:.2e}"
            print(msg + f" ({rec['seconds']:.0f}s)", flush=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
