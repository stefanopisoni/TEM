"""Check that `pipeline.bootstrap_eta` estimates the residual noise eta
without knowing the true channel: device-like noise at N = 10, scale 1 and
5, two channels each, K = 10^4, 10^5, 10^6, six bootstrap refits.  About ten
minutes on one core; the output of the run reported in ssp_protocol.pdf is
results/bootstrap.txt."""

import os
for _v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np     # noqa: E402

import channels        # noqa: E402
import pipeline as P   # noqa: E402

if __name__ == '__main__':
    for scale, n in ((1.0, 10), (5.0, 10)):
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            E, _, _ = channels.make('device', n, rng, scale=scale)
            for K in (10 ** 4, 10 ** 5, 10 ** 6):
                d, learned = P.characterise(E, K, rng)
                eb, _ = P.bootstrap_eta(learned, d, rng, n_boot=6)
                print(f'scale {scale} seed {seed} K={K:.0e}: true eta '
                      f'{P.assess(learned, E)["eta"]:.3e}  bootstrap {eb:.3e}', flush=True)
