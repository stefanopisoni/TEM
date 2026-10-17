"""Step 3 check: how much does complete positivity help under shot noise?

For Pauli-Lindblad noise at N = 6 (one channel per noise strength, three
noise realisations per K), the SSP Lindblad model is fitted twice to the same
noisy data: in the channel coordinates x without constraints (rates and
Kossakowski eigenvalues may be negative: not CP), and with the CPTP
constraints (`LindbladAnsatz.fit`, as in run_shots.py).  Records the channel
error of both and the number of the 3N + 9(N - 1) eigenvalues and rates that
the unconstrained estimate makes negative.  A few minutes on one core;
writes results/step3_positivity.json.
"""

import os
for _v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import json            # noqa: E402

import numpy as np     # noqa: E402
from scipy.optimize import least_squares   # noqa: E402

import channels        # noqa: E402
import ssp             # noqa: E402
from identify import noise_rel_error        # noqa: E402
from lindblad_ansatz import LindbladAnsatz  # noqa: E402
from run_shots import FIT_TOL, REPS, SHOTS  # noqa: E402
from shots import sample_data, weights      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N = 6


def main():
    an = LindbladAnsatz(N)
    n_constr = 3 * N + 9 * (N - 1)
    out = []
    for seed, eps in ((11, 0.05), (12, 0.01)):
        E, _, _ = channels.make('spl', N, np.random.default_rng(seed), eps=eps)
        d = ssp.local_vector(E)
        for K in SHOTS:
            for rep in range(REPS):
                rng = np.random.default_rng([seed, K, rep])
                est, counts = sample_data(d, N, K, rng)
                w = weights(est, counts)
                m, _, th = an.fit(est, rng, starts=1, weights=w, tol=FIT_TOL)
                w = weights(ssp.local_vector(m), counts)
                m, _, th = an.fit(est, rng, weights=w, x0s=[th], tol=FIT_TOL)
                res = least_squares(lambda x: w * (ssp.local_vector(an.cores_x(x)) - est),
                                    an.x_from_theta(an.initial_theta(est)), method='trf',
                                    jac='2-point', x_scale='jac', xtol=FIT_TOL, ftol=FIT_TOL,
                                    gtol=FIT_TOL)
                _, c, pair = an.unpack_x(res.x)
                neg = int((pair < 0).sum() + sum((np.linalg.eigvalsh(cq) < 0).sum() for cq in c))
                out.append({'eps': eps, 'seed': seed, 'shots': K, 'rep': rep,
                            'e_cptp': noise_rel_error(m, E),
                            'e_unconstrained': noise_rel_error(an.cores_x(res.x), E),
                            'negative': neg, 'n_constraints': n_constr})
            last = out[-REPS:]
            print(f"eps={eps} K={K:>7}: e unconstrained "
                  f"{np.median([r['e_unconstrained'] for r in last]):.2e}, CPTP "
                  f"{np.median([r['e_cptp'] for r in last]):.2e}, negative "
                  f"{np.median([r['negative'] for r in last]):.0f}/{n_constr}", flush=True)
    with open(os.path.join(HERE, 'results', 'step3_positivity.json'), 'w') as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == '__main__':
    main()
