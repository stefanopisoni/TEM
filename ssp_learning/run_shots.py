"""Step 3 of the plan: Steps 1 and 2 with two-qubit data estimated from a
finite number of shots (`shots.sample_data`: K shots for each of the 81
settings of every pair).

For each channel, noise realisation and K:
  model   the CPTP model of the family, fitted by weighted least squares
          (weights 1 / standard deviation, estimated first from the data,
          then from the fitted model, and the fit repeated from there):
          SSP Lindblad model for Pauli-Lindblad and general-Lindblad noise,
          hidden-Markov model for Markov and burst noise.  Starts are tried
          until chi^2 <= 2 dof (a correct model reaches about 1 dof);
          optimiser tolerances 1e-8.
  ALS, ALS+CP  (N = 4, Markov and burst only) the unconstrained bond-chi fit
          and its positivity repair, as in Step 1.
Recorded: data error ||d_est - d|| / ||d - d_Id||, channel error e, residual
noise eta of route B at bond chi and chi + 2, chi^2 / dof, fit time.  The
inverse of the SSP Lindblad model is its closed form; the others are
Newton-Schulz (dense for N <= 6 if that fails).

Groups:
  lindblad  Pauli-Lindblad and general-Lindblad noise, N = 4, 6, 8, 10;
  markov    Markov (chi = 2) and burst noise, N = 4, 6, 8, with ALS and
            ALS+CP at N = 4.
Each with eps in {0.01, 0.05} (bursts: default parameters), three channels,
K in {10^2 ... 10^6}, three noise realisations per K.

Writes results/step3.json (or $SSP_RESULTS), resuming from it; $SSP_WORKERS
processes (default 8).  `python run_shots.py <group> ...` runs only the named
groups.  Run on the cluster: submit_ssp_learning.slurm with
SSP_SCRIPT=run_shots.py.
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
from identify import fit_full_mpo, noise_rel_error, residual_noise   # noqa: E402
from lindblad_ansatz import LindbladAnsatz  # noqa: E402
from markov_ansatz import MarkovAnsatz     # noqa: E402
from positivity import cp_repair            # noqa: E402
from shots import sample_data, total_shots, weights   # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # Accelerate noise

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6)
REPS = 3
CHANNELS = 3
CHI2_ACCEPT = 2.0     # a start is accepted below this chi^2 / dof
FIT_TOL = 1e-8        # tighter adds nothing at the statistical precision and is slow


def jobs():
    out = []
    seed = 3000

    def add(group, fam, kw, n, **opts):
        nonlocal seed
        for _ in range(CHANNELS):
            seed += 1
            out.append(dict(group=group, family=fam, kw=kw, n=n, seed=seed, **opts))

    for fam in ('spl', 'lindblad'):
        for n in (4, 6, 8, 10):
            for e in (0.01, 0.05):
                add('lindblad', fam, {'eps': e}, n, als=False)
    for n in (4, 6, 8):
        for e in (0.01, 0.05):
            add('markov', 'markov', {'chi': 2, 'eps': e}, n, als=n == 4)
        add('markov', 'burst', {}, n, als=n == 4)
    return out


def etas(X, E, chis_f):
    if X is None:
        return {str(cf): float('nan') for cf in chis_f}
    return {str(cf): residual_noise(ssp.compress(X, max_bond=cf), E) for cf in chis_f}


def run(job):
    t0 = time.time()
    n = job['n']
    E, par, chi = channels.make(job['family'], n, np.random.default_rng(job['seed']), **job['kw'])
    d = ssp.local_vector(E)
    d_id = ssp.local_vector(ssp.identity_cores(n))
    chis_f = (chi, chi + 2)
    lind = job['family'] in ('spl', 'lindblad')
    an = LindbladAnsatz(n) if lind else MarkovAnsatz(n, chi)
    dof = len(d) - 1 - an.n_params
    rec = dict(job, chi=chi, n_params=an.n_params, dof=dof,
               noise=ssp.distance(E, ssp.identity_cores(n)) / ssp.frobenius(ssp.identity_cores(n)))
    Einv = (channels.lindblad_inverse_cores(par['rot'], par['c'], par['pair']) if lind
            else ssp.inverse(E))
    rec['eta_floor'] = etas(Einv, E, chis_f)
    rec['runs'] = []
    for K in SHOTS:
        for rep in range(REPS):
            rng = np.random.default_rng([job['seed'], K, rep])
            est, counts = sample_data(d, n, K, rng)
            w = weights(est, counts)
            r = {'shots': K, 'rep': rep, 'total_shots': total_shots(n, K),
                 'data_error': float(np.linalg.norm(est - d) / np.linalg.norm(d - d_id))}
            t = time.time()
            stop = np.sqrt(CHI2_ACCEPT * dof) / np.linalg.norm(w * est)
            m, _, theta = an.fit(est, rng, starts=4, stop_at=stop, weights=w, tol=FIT_TOL)
            # reweight with the model's prediction: weights estimated from the
            # data are too large for entries measured as exactly +-1
            w = weights(ssp.local_vector(m), counts)
            m, _, theta = an.fit(est, rng, weights=w, x0s=[theta], tol=FIT_TOL)
            mv = ssp.local_vector(m)
            X = an.inverse_cores(theta) if lind else ssp.inverse(m)
            r['model'] = {'error': noise_rel_error(m, E), 'eta_B': etas(X, E, chis_f),
                          'chi2_dof': float(np.sum((w * (mv - est)) ** 2) / dof),
                          'seconds': time.time() - t}
            if job['als']:
                t = time.time()
                f, res = fit_full_mpo(est, n, chi, rng)
                g, hist = cp_repair(f)
                r['als'] = {'error': noise_rel_error(f, E), 'residual': res,
                            'eta_B': etas(ssp.inverse(f), E, chis_f)}
                r['cp'] = {'error': noise_rel_error(g, E), 'neg_part': hist[-1],
                           'eta_B': etas(ssp.inverse(g), E, chis_f),
                           'seconds': time.time() - t}
            rec['runs'].append(r)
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
    cost = {'spl': 1, 'lindblad': 1, 'markov': 4, 'burst': 4}
    todo.sort(key=lambda j: -(cost[j['family']] * j['n'] + 20 * j['als']))
    path = os.environ.get('SSP_RESULTS', os.path.join(HERE, 'results', 'step3.json'))
    results = []
    if os.path.exists(path):
        with open(path) as f:
            results = [r for r in json.load(f) if 'error' not in r]
    done = {key(r) for r in results}
    todo = [j for j in todo if key(j) not in done]
    print(f'{len(todo)} jobs to run, {len(results)} already done')
    with Pool(int(os.environ.get('SSP_WORKERS', 8))) as pool:
        for rec in pool.imap_unordered(safe_run, todo):
            results.append(rec)
            msg = f"[{len(results)}] {rec['group']} {rec['family']} {rec['kw']} N={rec['n']}"
            if 'error' in rec:
                print(msg + ' FAILED ' + rec['error'], flush=True)
                continue
            last = [r for r in rec['runs'] if r['shots'] == SHOTS[-1]]
            msg += f" e(K=1e6)={np.median([r['model']['error'] for r in last]):.2e}"
            print(msg + f" ({rec['seconds']:.0f}s)", flush=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
