"""Model mismatch: both CPTP learning models on noise outside their family.

Every channel (N = 6) is fitted by both the SSP Lindblad model and the
hidden-Markov model (chi = 2), from exact data and from shot-noise data
(`shots.sample_data_general`, K shots per setting, which also gives a null
test of the SSP assumption from the same shots).

Groups (true channels):
  cross   Markov (chi = 2, eps = 0.05), burst, Pauli-Lindblad and general
          Lindblad (eps = 0.05): each in the family of one model only;
  corrot  local noise plus correlated rotations on nearest-neighbour pairs
          (sigma = 0.1, 0.2, 0.4): SSP, in neither family;
  nonssp  Pauli-Lindblad or Markov noise followed by amplitude damping
          (gamma = 0.005, 0.02, 0.08) or a ZZ rotation on every
          nearest-neighbour pair (phi = 0.01, 0.03, 0.1): not SSP.

Per channel: the SSP violation ||E - P_SSP(E)|| / ||E - I|| (the smallest
channel error any SSP estimate can have).  Per data set: data error, null
test (chi^2, dof, p).  Per data set and model: data residual (exact data) or
chi^2 / dof (shots), channel error e, residual noise eta of route B at bond
chi_model + 2, fit time.

Writes results/mismatch.json (or $SSP_RESULTS), resuming from it;
$SSP_WORKERS processes (default 8).  `python run_mismatch.py <group> ...`
runs only the named groups.  About 17 core-hours: run on the cluster
(submit_ssp_learning.slurm with SSP_SCRIPT=run_mismatch.py).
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
from identify import noise_rel_error, residual_noise   # noqa: E402
from lindblad_ansatz import LindbladAnsatz  # noqa: E402
from markov_ansatz import MarkovAnsatz     # noqa: E402
from shots import sample_data_general, weights   # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # Accelerate noise

HERE = os.path.dirname(os.path.abspath(__file__))
N = 6
SHOTS = (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6)
REPS = 3
CHI2_ACCEPT = 2.0
FIT_TOL = 1e-8
EXACT_TOL = 1e-10
MODELS = {'lindblad': dict(starts=2), 'markov': dict(starts=3, max_nfev=2000)}


def jobs():
    out = []
    seed = 5000

    def add(group, truth, k):
        nonlocal seed
        for _ in range(k):
            seed += 1
            out.append(dict(group=group, truth=truth, n=N, seed=seed))

    for fam in ('markov', 'burst', 'spl', 'lindblad'):
        add('cross', {'family': fam}, 3)
    for sigma in (0.1, 0.2, 0.4):
        add('corrot', {'family': 'corrot', 'sigma': sigma}, 3)
    for base in ('spl', 'markov'):
        for kind, strengths in (('ad', (0.005, 0.02, 0.08)), ('zz', (0.01, 0.03, 0.1))):
            for st in strengths:
                add('nonssp', {'family': base, 'kind': kind, 'strength': st}, 2)
    return out


def make_truth(truth, n, rng):
    fam = truth['family']
    if fam == 'corrot':
        return channels.correlated_rotation_channel(n, rng, eps=0.05, sigma=truth['sigma'])[0]
    kw = {'chi': 2, 'eps': 0.05} if fam == 'markov' else ({} if fam == 'burst' else {'eps': 0.05})
    E = channels.make(fam, n, rng, **kw)[0]
    if 'kind' in truth:
        E = channels.perturbed(E, truth['kind'], truth['strength'])
    return E


def model(name, n):
    return LindbladAnsatz(n) if name == 'lindblad' else MarkovAnsatz(n, 2)


def evaluate(an, m, theta, E):
    X = an.inverse_cores(theta) if hasattr(an, 'inverse_cores') else ssp.inverse(m)
    bond = max(ssp.bond_dims(m)) + 2
    eta = float('nan') if X is None else residual_noise(ssp.compress(X, max_bond=bond), E)
    return {'error': noise_rel_error(m, E), 'eta_B': eta}


def fit_exact(name, d, d_id, E, rng):
    an = model(name, len(E))
    t = time.time()
    m, _, theta = an.fit(d, rng, tol=EXACT_TOL, **MODELS[name])
    r = evaluate(an, m, theta, E)
    r['residual'] = float(np.linalg.norm(ssp.local_vector(m) - d) / np.linalg.norm(d - d_id))
    r['seconds'] = time.time() - t
    return r


def fit_noisy(name, est, counts, E, rng):
    an = model(name, len(E))
    dof = len(est) - 1 - an.n_params
    t = time.time()
    w = weights(est, counts)
    stop = np.sqrt(CHI2_ACCEPT * dof) / np.linalg.norm(w * est)
    m, _, theta = an.fit(est, rng, stop_at=stop, weights=w, tol=FIT_TOL, **MODELS[name])
    w = weights(ssp.local_vector(m), counts)
    m, _, theta = an.fit(est, rng, weights=w, x0s=[theta], tol=FIT_TOL)
    r = evaluate(an, m, theta, E)
    r['chi2_dof'] = float(np.sum((w * (ssp.local_vector(m) - est)) ** 2) / dof)
    r['seconds'] = time.time() - t
    return r


def run(job):
    t0 = time.time()
    n = job['n']
    E = make_truth(job['truth'], n, np.random.default_rng(job['seed']))
    idn = ssp.identity_cores(n)
    d, d_id = ssp.local_vector(E), ssp.local_vector(idn)
    rec = dict(job, bond=ssp.bond_dims(E), ssp=ssp.is_ssp(E),
               noise=ssp.distance(E, idn) / ssp.frobenius(idn),
               violation=ssp.distance(E, ssp.ssp_projection(E)) / ssp.distance(E, idn))
    rng = np.random.default_rng([job['seed'], 0])
    rec['exact'] = {name: fit_exact(name, d, d_id, E, rng) for name in MODELS}
    rec['runs'] = []
    for K in SHOTS:
        for rep in range(REPS):
            rng = np.random.default_rng([job['seed'], K, rep])
            est, counts, null = sample_data_general(E, K, rng)
            r = {'shots': K, 'rep': rep, 'null': null,
                 'data_error': float(np.linalg.norm(est - d) / np.linalg.norm(d - d_id))}
            for name in MODELS:
                r[name] = fit_noisy(name, est, counts, E, rng)
            rec['runs'].append(r)
    rec['seconds'] = time.time() - t0
    return rec


def key(job):
    return (job['group'], json.dumps(job['truth'], sort_keys=True), job['n'], job['seed'])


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
    path = os.environ.get('SSP_RESULTS', os.path.join(HERE, 'results', 'mismatch.json'))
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
            msg = f"[{len(results)}] {rec['group']} {rec['truth']}"
            if 'error' in rec:
                print(msg + ' FAILED ' + rec['error'], flush=True)
                continue
            ex = rec['exact']
            msg += (f" viol={rec['violation']:.3f} e(exact): lindblad "
                    f"{ex['lindblad']['error']:.2e}, markov {ex['markov']['error']:.2e}")
            print(msg + f" ({rec['seconds']:.0f}s)", flush=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
