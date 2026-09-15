"""The per-shot IC-POVM shadow estimator (paper App. D 3).

For each shot s an outcome k(s) = (k_0, ..., k_{n-1}) is drawn from the joint
P(k) = Tr[(x)_q Pi_{k_q} rho]; the dual snapshot is the bond-1 product
(x)_q D_{k_q}; the per-shot scalar is xi(s) = Tr[B D_{k(s)}], and the estimator
is (1/S) sum_s xi(s) -- the paper's Eq. (D.4).

Everything here is polynomial in n; nothing of size 4^n is ever formed.

  * Outcomes are drawn by *exact* sequential conditional sampling off the
    state MPS: sweeping left to right, the conditional P(k_q | k_0..k_{q-1})
    is a small evaluation of (left history) x (site tensor against the effect
    functionals) x (right environment marginalised with the trace functional).
    Cost per shot ~ n D_rho^2 K.  Note this is exact for entangled states --
    it is not a product-marginal approximation.
  * xi(s) is a chain product over sites of the vec(B) tensors contracted with
    the dual functionals.  Cost per shot ~ n D_B^2.

**Sampling and evaluation are deliberately separate.**  ``sample_outcomes``
produces a shot set; ``eval_xi`` post-processes an *existing* shot set against
any operator.  That is what lets the raw arm (A) and the mitigated arm
(B = M^dag(A)) share one shot set -- which is both what a hardware run does
and what makes their ratio a genuine paired comparison.

``exact_moments`` replaces sampling the variance altogether.  Under a strongly
biased frame xi is violently heavy-tailed -- a single shot in 200,000 has been
measured carrying 79% of sum(xi^2) -- so the sampled variance needs
impractically many shots to converge.  The moments factorise over sites and
can simply be contracted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


XI_IMAG_ATOL = 1e-8
XI_IMAG_RTOL = 1e-10


def _real_estimator_values(values):
    """Project numerical roundoff onto a real Hermitian estimator.

    The absolute-plus-relative guard permits scale-amplified roundoff from a
    biased POVM frame but rejects a genuinely non-Hermitian observable.
    """
    values = np.asarray(values)
    if not np.iscomplexobj(values):
        return values
    imag_max = float(np.max(np.abs(values.imag), initial=0.0))
    real_scale = max(1.0, float(np.max(np.abs(values.real), initial=0.0)))
    allowed = XI_IMAG_ATOL + XI_IMAG_RTOL * real_scale
    if imag_max > allowed:
        raise ValueError(
            "Hermitian estimator acquired a complex component: "
            f"max |Im|={imag_max:.3e}, real scale={real_scale:.3e}, "
            f"relative defect={imag_max / real_scale:.3e}, "
            f"allowed={allowed:.3e}"
        )
    return values.real

from .basis import PTM
from .povm import PauliFrame


# --- memory policy -----------------------------------------------------------
@dataclass(frozen=True)
class MemoryBudget:
    """Peak size allowed for the (shots x bond x bond) shot intermediates.

    At bond 400 a per-site gather is ~2.6 GB per 10^4 shots, so an unbatched
    10^6-shot run needs hundreds of GB.  Both the sampler and ``eval_xi``
    batch over shots to respect this.
    """

    n_bytes: int = 512 * 1024 ** 2

    def chunk(self, bond_sq: int) -> int:
        """Shots per batch keeping a (chunk, D, D) complex array in budget."""
        return max(1, int(self.n_bytes / (16.0 * max(bond_sq, 1))))


DEFAULT_BUDGET = MemoryBudget()


# --- MPS -> plain arrays -----------------------------------------------------
def mps_to_lrp_arrays(mps, n):
    """Per-site MPS tensors as (l, r, p) numpy arrays.

    Handles both boundary conventions in use: tensors carrying an explicit
    dim-1 edge bond, and tensors carrying only the open bond.  A trivial
    leftover dim-1 axis is folded into the l/r axis; a missing bond is
    inserted as a new dim-1 axis.
    """
    arrays = []
    for q in range(n):
        t = mps[q]
        phys = mps.site_ind(q)
        non_phys = [ix for ix in t.inds if ix != phys]
        right = left = None
        if q < n - 1:
            common = set(non_phys) & set(mps[q + 1].inds)
            if common:
                right = next(iter(common))
        if q > 0:
            common = set(non_phys) & set(mps[q - 1].inds)
            if common:
                left = next(iter(common))
        trivial = [ix for ix in non_phys if ix != right and ix != left]
        if left is None and q == 0 and trivial:
            left = trivial.pop(0)
        if right is None and q == n - 1 and trivial:
            right = trivial.pop(0)
        order = trivial + ([left] if left is not None else []) \
            + ([right] if right is not None else []) + [phys]
        data = t.transpose(*order).data
        for _ in trivial:
            data = data[0]
        if left is None:
            data = data[None, ...]
        if right is None:
            data = data[:, None, :]
        arrays.append(np.asarray(data, dtype=complex))
    return arrays


# --- kernels -----------------------------------------------------------------
def build_sampler(state, n, frame, rep=PTM):
    """Pre-process a state MPS for sequential outcome sampling.

    Returns ``(A_pi, R)``: ``A_pi[q]`` of shape (K, l, r) is the site tensor
    contracted against each effect functional, and ``R[q]`` of shape (l,) is
    the right environment marginalised with the trace functional over sites
    q..n-1.  Built once, reused for every shot.
    """
    eff = frame.effect_functionals(rep)                 # (K, 4)
    tr = rep.trace_covector()                           # (4,)
    arrays = mps_to_lrp_arrays(state, n)
    A_pi = [np.einsum('lrp,kp->klr', A, eff) for A in arrays]
    A_I = [np.einsum('lrp,p->lr', A, tr) for A in arrays]
    R = [None] * (n + 1)
    R[n] = np.ones(1, dtype=complex)
    for q in range(n - 1, -1, -1):
        R[q] = A_I[q] @ R[q + 1]
    return A_pi, R


def build_xi_kernel(obs_mps, n, frame, rep=PTM):
    """Pre-process an operator MPS for per-shot xi_k = Tr[O D_k].

    Returns ``BT_dual[q]`` of shape (K, l, r); the per-shot xi is the chain
    product of ``BT_dual[q][k_q]``.
    """
    M = frame.dual_functionals(rep)                     # (K, 4)
    return [np.einsum('lrp,kp->klr', A, M)
            for A in mps_to_lrp_arrays(obs_mps, n)]


# --- sampling ----------------------------------------------------------------
def sample_outcomes(A_pi, R, n, n_shots, rng, budget=DEFAULT_BUDGET):
    """Exact sequential conditional IC-POVM sampling off the state MPS.

    Returns an int array of shape (n_shots, n).  Batched over shots; the
    batching preserves stream semantics, since each shot's draws are
    independent given the pre-computed kernels.
    """
    K = A_pi[0].shape[0]
    bond_sq = max(a.shape[1] * a.shape[2] for a in A_pi)
    chunk = budget.chunk(bond_sq * K)
    if chunk < n_shots:
        return np.concatenate([
            sample_outcomes(A_pi, R, n, min(chunk, n_shots - a), rng, budget)
            for a in range(0, n_shots, chunk)], axis=0)

    L = np.ones((n_shots, 1), dtype=complex)
    ks = np.empty((n_shots, n), dtype=np.int8)
    for q in range(n):
        tmp = np.einsum('sl,klr->skr', L, A_pi[q])          # (S, K, r)
        probs = (tmp @ R[q + 1]).real                       # (S, K)
        probs = np.clip(probs, 0.0, None)
        sums = probs.sum(axis=1, keepdims=True)
        probs = np.where(sums > 0.0, probs / sums,
                         np.full_like(probs, 1.0 / probs.shape[1]))
        cum = probs.cumsum(axis=1)
        u = rng.random(n_shots) * cum[:, -1]
        k_q = (cum > u[:, None]).argmax(axis=1).astype(np.int8)
        ks[:, q] = k_q
        L = tmp[np.arange(n_shots), k_q, :]
    return ks


def eval_xi(BT_dual, ks, budget=DEFAULT_BUDGET):
    """Per-shot xi(s) = Tr[O D_{k(s)}] on an *existing* shot set."""
    n_shots, n = ks.shape
    bond_sq = max(k.shape[1] * k.shape[2] for k in BT_dual)
    chunk = budget.chunk(bond_sq)
    out = np.empty(n_shots, dtype=float)
    for a in range(0, n_shots, chunk):
        b = min(a + chunk, n_shots)
        xi_L = np.ones((b - a, 1), dtype=complex)
        for q in range(n):
            xi_L = np.einsum('sl,slr->sr', xi_L, BT_dual[q][ks[a:b, q]])
        out[a:b] = _real_estimator_values(xi_L.squeeze(axis=1))
    return out


# --- exact moments -----------------------------------------------------------
def exact_moments(A_pi, BT_dual, n):
    """Exact E[xi] and E[xi^2], by TN contraction rather than sampling.

    Both p(k) = Tr[rho Pi_k] and xi_k = Tr[B D_k] factorise over sites, with
    the per-site per-outcome factors being exactly the arrays the sampler and
    the xi-kernel already hold.  Hence

        E[xi]   = sum_k p(k) xi_k     -> the state with ONE copy of B
        E[xi^2] = sum_k p(k) xi_k^2   -> the state with TWO copies of B

    contracted left to right, summing the outcome index at each site.  Keeping
    k explicit avoids ever forming the joint (K, K, K) site tensor densely.

    E[xi] must equal Tr[B rho] by the frame condition sum_k p(k) D_k = rho --
    a free correctness check on the whole construction.

    Cost ~ n K D_rho D_B^2 max(D_rho, D_B).  Returns (E[xi], E[xi^2]).
    """
    K = A_pi[0].shape[0]
    E1 = np.ones((1, 1), dtype=complex)
    E2 = np.ones((1, 1, 1), dtype=complex)
    for q in range(n):
        Ap, Bp = A_pi[q], BT_dual[q]
        acc1 = np.zeros((Ap.shape[2], Bp.shape[2]), dtype=complex)
        acc2 = np.zeros((Ap.shape[2], Bp.shape[2], Bp.shape[2]), dtype=complex)
        for k in range(K):
            a, b = Ap[k], Bp[k]
            t1 = np.tensordot(E1, a, axes=([0], [0]))
            acc1 += np.tensordot(t1, b, axes=([0], [0]))
            t2 = np.tensordot(E2, a, axes=([0], [0]))
            t2 = np.tensordot(t2, b, axes=([0], [0]))
            acc2 += np.tensordot(t2, b, axes=([0], [0]))
        E1, E2 = acc1, acc2
    return complex(E1[0, 0]), complex(E2[0, 0, 0])


def exact_sd(frame, obs_mps, state, n, rep=PTM):
    """std[xi] of the per-shot estimator under ``frame``, exactly.

    Unlike the script's version this rebinds no globals -- the frame is an
    argument, so evaluating several frames against one state is just a loop.
    """
    if not isinstance(frame, PauliFrame) and isinstance(frame, tuple):
        frame = PauliFrame(frame)
    A_pi, _ = build_sampler(state, n, frame, rep)
    m1, m2 = exact_moments(A_pi, build_xi_kernel(obs_mps, n, frame, rep), n)
    return float(np.sqrt(max(m2.real - m1.real ** 2, 0.0)))


def tail_concentration(xi, top=10):
    """Share of sum(xi^2) carried by the ``top`` largest shots.

    A value near 1 means the sampled variance -- and hence any error bar built
    from it -- is dominated by rare events and is not trustworthy.
    """
    sq = np.sort(np.asarray(xi) ** 2)[::-1]
    tot = sq.sum()
    return float(sq[:top].sum() / tot) if tot > 0 else 0.0
