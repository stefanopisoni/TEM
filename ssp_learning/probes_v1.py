"""First-round probes (September 2026), kept for reference: the results in
ssp_status.pdf.  They use the test channels E = I + eps R, which are SSP and
trace preserving but not completely positive, and unconstrained fits only.
The current pipeline is run_identifiability.py / run_learning.py.

Is a bond-chi SSP MPO determined by its two-body marginals?

Run this before writing any learning code.  It answers the question with
linear algebra on the *exact* generating model, so a negative answer cannot be
blamed on an optimiser or on shot noise.

Four probes.  The first says pair data does fix the bond dimension; the second
says it does not fix the cores, and by how much; the third confirms that
operationally; the fourth shows what does fix them.
"""

import warnings

import numpy as np

import ssp
from identify import (als_fit, bond_spectrum, hankel_ranks, inversion_error,
                      jacobian_rank, noise_rel_error)

# Accelerate emits spurious overflow/invalid warnings from small matmuls in
# this conda env; see the project notes.  The values are checked, not trusted.
warnings.filterwarnings('ignore', category=RuntimeWarning)


def n_data(n, order):
    from math import comb
    return 1 + sum(9 ** k * comb(n, k) for k in range(1, order + 1))


def banner(title):
    print(f"\n{'-' * 74}\n{title}\n{'-' * 74}")


def main():
    print("=" * 74)
    print("STEP 1  identifiability of a bond-chi SSP MPO from k-body marginals")
    print("=" * 74)
    ssp.selftest(n=5, chi=4, seed=0)

    banner("probe 0  naive counting: two-body numbers vs free parameters")
    print(f"{'n':>3} {'chi':>4} {'pair data':>10} {'params':>8}   naive verdict")
    for n in (6, 10, 20):
        for chi in (1, 2, 4, 8):
            _, _, eff = ssp.n_parameters(
                ssp.random_ssp_channel(n, chi, np.random.default_rng(0)))
            print(f"{n:>3} {chi:>4} {n_data(n, 2):>10} {eff:>8}   "
                  f"{'data >= params' if n_data(n, 2) >= eff else 'short'}")
    print("  -> counting says chi ~ sqrt(n) is affordable.  It is wrong: the")
    print("     pair data is hugely redundant, as probe 2 measures.")

    banner("probe 1  rank of the pair Hankel matrix at each bond cut")
    print("  rank(H_k) <= chi_k always; equality means pair data fixes the bond")
    rng = np.random.default_rng(1)
    for chi in (1, 2, 3, 4, 5):
        rs = hankel_ranks(ssp.random_ssp_channel(8, chi, rng, eps=0.25))
        got, want = [r['rank'] for r in rs], [r['chi_true'] for r in rs]
        print(f"  chi={chi}   rank(H_k) = {got}   "
              f"{'== chi_k' if got == want else 'MISMATCH ' + str(want)}")
    print("  -> the bond dimension IS identified.  Model selection is easy.")

    banner("probe 2  exact Jacobian rank of (cores -> two-body data)")
    print(f"{'n':>3} {'chi':>4} {'params':>7} {'J rank':>7} {'blind':>6}"
          f" {'per site':>9}   verdict")
    rng = np.random.default_rng(2)
    rows = []
    for chi in (1, 2, 3, 4, 5):
        for n in (5, 6, 7, 8):
            cores = ssp.random_ssp_channel(n, chi, rng, eps=0.25)
            r = jacobian_rank(cores)
            rows.append((n, chi, r))
            print(f"{n:>3} {chi:>4} {r['n_eff']:>7} {r['rank']:>7} "
                  f"{r['deficiency']:>6} {r['rank'] / n:>9.1f}   "
                  f"{'identifiable' if r['deficiency'] <= 0 else 'blind directions'}")
        print()

    print("  per-chi fit of  rank = a(chi) n + b(chi):")
    for chi in (1, 2, 3, 4, 5):
        sel = [(n, r['rank']) for n, c, r in rows if c == chi]
        A = np.array([[n, 1.0] for n, _ in sel])
        a, b = np.linalg.lstsq(A, np.array([v for _, v in sel], float),
                               rcond=None)[0]
        print(f"    chi={chi}   rank ~ {a:5.1f} n {b:+6.1f}"
              f"   |   18 chi - 9 = {18 * chi - 9:3d}"
              f"   |   free per core (9 chi^2) = {9 * chi * chi:4d}")
    print("  -> pair data constrains ~ (18 chi - 9) directions per site, while")
    print("     a core carries 9 chi^2.  Those are equal only at chi = 1.")
    print("     Blind subspace per site ~ 9 chi^2 - (18 chi - 9) = 9 (chi-1)^2.")

    banner("probe 3  ALS: a perfect fit to the data is not a correct channel")
    print(f"{'n':>3} {'chi':>4} {'fit resid':>10} {'||dE||/||noise||':>17}"
          f" {'residual noise':>15}")
    rng = np.random.default_rng(3)
    for chi in (1, 2, 3, 4):
        truth = ssp.random_ssp_channel(5, chi, rng, eps=0.25)
        data = ssp.local_vector(truth, 2)
        est, hist = als_fit(data, 5, chi, np.random.default_rng(10), sweeps=300)
        print(f"{5:>3} {chi:>4} {hist[-1]:>10.1e} "
              f"{noise_rel_error(est, truth):>17.3f} "
              f"{inversion_error(est, truth):>15.3f}")
    print("  'residual noise' = ||E_est^-1 E_true - Id|| / ||E_true - Id||:")
    print("  1.0 means mitigating with the learned inverse achieved nothing.")

    banner("probe 4  three-body marginals close the gap")
    print("  order-3 data puts one insertion on each side of every core, so it")
    print("  spans both bonds.  Parameter counts are scored against bonds capped")
    print("  at 10^min(k, n-k) -- without that cap an over-parametrised bond")
    print("  masquerades as a blind direction (it briefly did, at chi = 11).")
    print(f"{'n':>3} {'chi':>4} {'params':>7} "
          f"{'rank(2-body)':>13} {'rank(3-body)':>13}   verdict")
    rng = np.random.default_rng(4)
    for chi in (1, 2, 3, 4, 5, 10, 11):
        cores = ssp.random_ssp_channel(5, chi, rng, eps=0.25)
        r2 = jacobian_rank(cores, order=2)
        r3 = jacobian_rank(cores, order=3)
        print(f"{5:>3} {chi:>4} {r2['n_eff']:>7} {r2['rank']:>13} "
              f"{r3['rank']:>13}   "
              f"{'identifiable' if r3['deficiency'] <= 0 else 'still blind'}")
    print("  -> no ceiling: chi = 10 and 11 are identified too, once the bond")
    print("     cap is applied.  chi=11 at n=5 IS chi=(10,11,11,10).")

    banner("probe 4b  a diagonal virtual algebra nearly rescues pair data")
    print("  bulk cores diagonal: M_ijk = sum_a a_(i a) b_(j a) c_(k a), the")
    print("  CP / latent-variable model for a classical mixture of local noise")
    print(f"{'n':>3} {'chi':>4} {'params':>7} {'rank(2b)':>9} {'blind':>6}"
          f" {'chi(chi-1)/2':>13}")
    for chi in (2, 3, 4, 5):
        for n in (4, 5, 6):
            c = ssp.random_ssp_channel(n, chi, np.random.default_rng(4), eps=0.25)
            for q in range(1, n - 1):          # project onto the ansatz, and
                c[q] = c[q] * np.eye(c[q].shape[0], c[q].shape[3])[:, None, None, :]
                d = np.diag(c[q][:, 0, 0, :]).copy()   # keep it well conditioned:
                d[d == 0] = 1.0                        # decaying transfer diagonals
                c[q] = c[q] / d[:, None, None, None]   # fake rank deficiency
            c = ssp.normalise_tp(c)
            r = jacobian_rank(c, order=2, structure='diag')
            print(f"{n:>3} {chi:>4} {r['n_eff']:>7} {r['rank']:>9} "
                  f"{r['deficiency']:>6} {chi * (chi - 1) // 2:>13}")
    print("  -> blind subspace drops from 9(chi-1)^2 (n-2) to chi(chi-1)/2,")
    print("     INDEPENDENT of n -- but it is not zero, so pairwise faces still")
    print("     do not identify the latent factors outright.")

    banner("probe 5  the remaining gap is the solver, not the information")
    print("  same exact three-body data, three initialisations each")
    print(f"{'chi':>4} {'seed':>11} {'fit resid':>10} {'||dE||/||noise||':>17}"
          f" {'residual noise':>15}")
    rng = np.random.default_rng(3)
    for chi in (2, 3, 4):
        truth = ssp.random_ssp_channel(5, chi, rng, eps=0.25)
        data = ssp.local_vector(truth, 3)
        def jitter(f):
            return [A + f * np.abs(A).max()
                    * np.random.default_rng(5).normal(size=A.shape)
                    * ssp.SSP_MASK[None, :, :, None] for A in truth]
        for tag, seed in (('cold', None), ('truth+10%', jitter(0.1)),
                          ('truth+1%', jitter(0.01))):
            est, hist = als_fit(data, 5, chi, np.random.default_rng(10),
                                sweeps=400, seed_cores=seed, order=3)
            print(f"{chi:>4} {tag:>11} {hist[-1]:>10.1e} "
                  f"{noise_rel_error(est, truth):>17.4f} "
                  f"{inversion_error(est, truth):>15.4f}")
    print("  -> two things to read off.  (a) The residual is now a FAITHFUL")
    print("     proxy: it is small exactly when the channel is recovered, with")
    print("     no low-residual/wrong-channel row anywhere -- the opposite of")
    print("     probe 3, and exactly what identifiability buys.  So at order 3")
    print("     a stalled run is detectable without knowing the truth.")
    print("  (b) Proximity to the truth is NOT the lever: the worst failure in")
    print("     the table is a seed 1% from the truth.  One-site ALS is simply")
    print("     unreliable on an exactly-determined objective.  The fix is a")
    print("     better local update (two-site DMRG), not a better start.")

    banner("probe 6  does the inverse stay low-bond?  (TEM needs E^-1, not E)")
    print("  singular values across a middle cut, normalised")
    for chi in (2, 3):
        for eps in (0.05, 0.15, 0.30):
            cores = ssp.random_ssp_channel(5, chi, np.random.default_rng(11),
                                           eps=eps)
            E = ssp.dense(cores)
            sE = bond_spectrum(E, 5, 1)
            sI = bond_spectrum(np.linalg.inv(E), 5, 1)
            rk = lambda s, t: int((s > t).sum())
            print(f"  chi={chi} eps={eps:4.2f}   E: rank@1e-8 = {rk(sE, 1e-8)}"
                  f"    E^-1: rank@1e-4 = {rk(sI, 1e-4)}, "
                  f"@1e-8 = {rk(sI, 1e-8)}   tail ~ {sI[chi]:.0e}")
    print("  -> the inverse costs a couple of extra bonds, decaying like eps^2")
    print("     each.  Representing E^-1 is not the obstacle; identifying E is.")

    print("\n" + "=" * 74)


if __name__ == '__main__':
    main()
