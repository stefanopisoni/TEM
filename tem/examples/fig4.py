"""Reproduce Fig. 4 of arXiv:2307.11740: TEM on a 100-qubit stabiliser circuit.

    python3 -m tem.examples.fig4 --validate
    python3 -m tem.examples.fig4 --run --depths 0:100:5 --stem fig4_paper
    python3 -m tem.examples.fig4 --replot fig4_paper.npz

The paper's configuration, from the Fig. 4 caption and Appendices I, L, O and P:

    100 qubits, brick-wall cnot layers with random single-qubit Cliffords
    one sparse Pauli-Lindblad channel per *unique* cnot layer, bond-4 MPO
    effective noise per layer per qubit   gamma_bar_PEC - 1 = 9.1e-4
    observable (b)  O_L = U_L Z^{(x)N} U_L^dag, high Pauli weight
    observable (c)  a weight-20 string, with the initial state re-stabilised
    TEM             bond dimension 700, 3e5 shots
    ZNE             gains 1.0 / 1.2 / 1.6, 3e5 shots each, bootstrapped

Four things are ours rather than the paper's, all recorded in the output:

  * the *draw* of the 1191 rates (their tables are unpublished), rescaled by
    one common factor so the published gamma_bar - 1 is matched exactly;
  * the *realisation* of the random Clifford circuit (seeded);
  * the Monte-Carlo seed;
  * the low-weight observable of panel (c) is the paper's own string, but
    which fermionic mode it came from does not matter to anything here.

Two routes, one answer.  ``--route observable`` pushes M^dag's factors through
the observable; for a Clifford circuit under Pauli noise B = M^dag(A) stays a
single Pauli string at bond 1 all the way down, so the paper's bond-700 cap is
never approached and the whole sweep costs minutes and megabytes.
``--route map`` instead builds M^dag as a standalone MPO first, which is
Appendix M's algorithm and is what the paper's 63 hours and ~100 GB buy: the
map is observable-agnostic, its bond saturates the cap within three layers,
and quimb forms each MPO-MPO product in full before compressing it, so one
intermediate at n = 100, chi = 700 is ~100 GB in float64.

Both compute the same scalar, and because the closed form is known exactly the
difference between them is not a matter of opinion -- it is the map's
truncation error at bond 700, which is what Appendix N's convergence question
is about.  Every depth is checkpointed as it completes, since the map route is
measured in days, and ``--state`` makes such a run resumable: the points, the
shot generator and M^dag itself are written after every depth, and a run
started on an existing state file continues where that one stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Tuple

import numpy as np

from tem import reference, stabiliser as st
from tem.basis import PTM
from tem.compress import clifford_plan

#: The paper's low-weight observable, Fig. 4 caption, 1-indexed as printed.
PAPER_LOW_WEIGHT = {
    "X": (10, 20, 28, 29, 38, 48, 49, 50, 57, 69, 70, 71, 77, 90, 91, 92, 96),
    "Y": (11, 30),
    "Z": (100,),
}


def low_weight_observable(n=100) -> st.SignedPauli:
    """The Fig. 4c string, as a :class:`tem.stabiliser.SignedPauli`.

    Declared on 100 qubits; on a smaller register the sites that do not fit are
    dropped, which keeps the validation runs meaningful without pretending they
    are the paper's observable.
    """
    sites = {q - 1: P for P, qs in PAPER_LOW_WEIGHT.items() for q in qs
             if q - 1 < n}
    return st.from_sites(n, sites)


# --- configuration ------------------------------------------------------------
@dataclass(frozen=True)
class Fig4Config:
    n_qubits: int = 100
    depths: Tuple[int, ...] = tuple(range(0, 101, 5))
    chi: int = 700
    svd_method: str = "svd"     # "rsvd" is the paper's App. P choice
    n_shots: int = 300_000
    zne_gains: Tuple[float, ...] = reference.ZNE_GAINS
    zne_boot: int = 100
    gamma_bar_excess: float = st.PAPER_GAMMA_BAR_EXCESS
    calibrate_noise: bool = True
    seed_noise: int = 2307
    seed_circuit: int = 11740
    seed_shots: int = 4
    #: "observable" pushes M^dag's factors through A (cheap here -- see the
    #: module docstring); "map" builds M^dag as a standalone MPO first, which
    #: is Appendix M's algorithm and what the paper's bond dimension 700 is
    #: for.  The two compute the same scalar.
    route: str = "observable"
    with_zne: bool = True

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    def build(self):
        """The two channels and the circuit, both seeded independently."""
        ch_even, ch_odd = st.stabiliser_noise(
            self.n_qubits, np.random.default_rng(self.seed_noise),
            calibrated=self.calibrate_noise, excess=self.gamma_bar_excess)
        circuit = st.brickwork(self.n_qubits, self.max_depth, ch_even, ch_odd,
                               seed=self.seed_circuit)
        return circuit, ch_even, ch_odd


# --- one measured point --------------------------------------------------------
@dataclass
class Point:
    arm: str
    depth: int
    weight: int                 # Pauli weight of the measured observable
    gamma_pec: float            # the PEC overhead of the whole circuit
    exact: float                # 1, by construction
    noisy_mean: float           # prod_l f_l, the closed form
    noisy: float                # what the shots say, unmitigated
    noisy_sd: float
    tem: float                  # what the shots say, mitigated
    tem_sd: float
    gamma_tn: float             # amplification read off B = M^dag(A)
    gamma_exact: float          # prod_l 1 / f_l
    residual: float             # || B - gamma A || / |gamma|
    max_bond: int               # bond of vec(B)
    map_bond: int               # bond of the standalone M^dag; 0 if unbuilt
    zne: float
    zne_lo: float
    zne_hi: float
    zne_fail: int
    zne_dropped: int            # resampled gain values with no logarithm
    seconds: float

    @property
    def overhead(self) -> float:
        """Delta O_n.m. / Delta O_noisy -- the quantity Fig. 4d plots.

        Both standard errors are measured on the same +-1 shot set and the
        mitigated estimator is the raw one scaled by gamma, so this ratio
        *is* gamma -- which is why Fig. 4d can be read as a statement about
        the mitigation map rather than about the Monte Carlo.  At depth 0 the
        circuit is noiseless, every shot returns +1, and both standard errors
        vanish; the ratio is 1 there by continuity.
        """
        if self.noisy_sd == 0.0:
            return float(self.gamma_tn)
        return self.tem_sd / self.noisy_sd


ARMS = ("high", "low")


def run(cfg: Fig4Config, rep=PTM, verbose=True, checkpoint=None,
        state_path=None):
    """The whole experiment: both observables, every depth, both arms of data.

    Depth is the outer loop, so the two routes differ only in how ``B`` is
    obtained at each depth:

    ``route="observable"``
        push M^dag's factors through A, once per (depth, observable).
    ``route="map"``
        extend the standalone M^dag by the layers since the last measured
        depth, then apply it to each observable.  This is Appendix M's
        algorithm; the recursion passes through every intermediate depth
        anyway, so a sweep costs the same as the deepest point alone.

    ``checkpoint(points)`` is called after each depth, which is what lets a
    multi-day run be read while it is still going.

    ``state_path`` makes the run resumable.  After each depth everything needed
    to continue is written there (:func:`save_state`); if the file already
    exists, the run picks up after the last depth it records instead of
    starting over, and returns what an uninterrupted run would: the shots bit
    for bit, the values read off the map to round-off (see
    :meth:`tem.map.MitigationMap.restore`).
    """
    circuit, ch_even, ch_odd = cfg.build()
    plan = clifford_plan(cfg.chi, method=cfg.svd_method)
    rng = np.random.default_rng(cfg.seed_shots)
    tables = {}

    if verbose:
        print(f"circuit: {circuit}   chi = {cfg.chi}   shots = {cfg.n_shots:,}")
        print(f"route:   {cfg.route}   map compression: {cfg.svd_method}   "
              f"ZNE: {'on' if cfg.with_zne else 'off'}")
        print(f"noise:   {len(ch_even)} generators per layer, "
              f"gamma_bar - 1 = {st.gamma_bar(ch_even, cfg.n_qubits) - 1:.4g} "
              f"(even) / {st.gamma_bar(ch_odd, cfg.n_qubits) - 1:.4g} (odd)")
        print("building the two inverse-noise MPOs ...", flush=True)
    t0 = time.perf_counter()
    noise_inverse = st.inverse_channel_mpos(circuit, plan, rep)
    if verbose:
        print(f"  done in {time.perf_counter() - t0:.1f}s, bond "
              f"{[m.max_bond() for m in noise_inverse.values()]}\n", flush=True)

    # The high-weight arm propagates one stabiliser forward once: the string at
    # layer l does not depend on how many layers come after it.
    fwd, _ = st.layer_strings(circuit, st.z_string(cfg.n_qubits))
    low = low_weight_observable(cfg.n_qubits)

    mmap = None
    if cfg.route == "map":
        from tem.map import MitigationMap
        mmap = MitigationMap(circuit, plan, rep, noise_inverse=noise_inverse)

    def layer_hook(i, M):
        if verbose:
            print(f"    layer {i:>3}/{cfg.max_depth}  map bond {M.max_bond():>4}"
                  f"  {time.perf_counter() - t_depth:8.1f}s", flush=True)

    points, done = [], set()
    if state_path is not None and os.path.exists(state_path):
        points, rng_state, map_state = load_state(state_path, cfg)
        rng.bit_generator.state = rng_state
        done = {p.depth for p in points}
        if mmap is not None:
            mmap.restore(map_state)
            if mmap.depth_built != max(done):
                raise ValueError(f"{state_path}: map built to depth "
                                 f"{mmap.depth_built}, points to {max(done)}")
        del map_state
        if verbose:
            print(f"resuming from {state_path}: depths through {max(done)} "
                  f"done" + ("" if mmap is None else
                             f", map bond {mmap.max_bond}") + "\n", flush=True)

    for depth in sorted(cfg.depths):
        if depth in done:
            continue
        sub = circuit[:depth]
        t_depth = time.perf_counter()
        if mmap is not None and depth:
            mmap.extend_to(depth, hook=layer_hook)
        t_map = time.perf_counter() - t_depth

        for arm in ARMS:
            t0 = time.perf_counter()
            if arm == "high":
                strings = fwd[:depth]
                measured = fwd[depth - 1] if depth else st.z_string(cfg.n_qubits)
            else:
                strings, _stab = st.layer_strings(sub, low, backward=True)
                measured = low
            f = (st.noise_factors(sub, strings, tables) if depth
                 else np.ones(0))
            noisy_mean = float(np.prod(f))
            gamma_exact = float(np.prod(1.0 / f)) if depth else 1.0

            if mmap is None:
                tn = st.tem_amplification(sub, measured, plan, rep,
                                          noise_inverse=noise_inverse)
                gamma_tn, residual, b_bond = tn.gamma, tn.residual, tn.max_bond
                map_bond = 0
            else:
                gamma_tn, residual, b_bond = _score_map(mmap, measured, depth,
                                                        plan, rep)
                map_bond = 0 if mmap.mpo is None else int(mmap.max_bond)

            # One shot set, scored twice -- the unmitigated and the mitigated
            # arm differ only by the factor gamma, exactly as they do on
            # hardware, which is what makes their ratio a paired comparison.
            signs = st.sample_signs(f, cfg.n_shots, rng)
            raw = float(signs.mean())
            raw_sd = float(signs.std(ddof=1) / np.sqrt(cfg.n_shots))
            xi = gamma_tn * signs
            tem = float(xi.mean())
            tem_sd = float(xi.std(ddof=1) / np.sqrt(cfg.n_shots))

            if cfg.with_zne:
                zmeans = np.array([noisy_mean ** g for g in cfg.zne_gains])
                zmed, zlo, zhi, _obs, zfail, zdrop = reference.zne_bootstrap(
                    zmeans, cfg.n_shots, cfg.zne_gains, cfg.zne_boot, rng)
            else:
                zmed = zlo = zhi = np.nan
                zfail = zdrop = -1

            p = Point(arm=arm, depth=depth, weight=measured.weight,
                      gamma_pec=st.gamma_pec(sub, tables), exact=1.0,
                      noisy_mean=noisy_mean, noisy=raw, noisy_sd=raw_sd,
                      tem=tem, tem_sd=tem_sd, gamma_tn=gamma_tn,
                      gamma_exact=gamma_exact, residual=residual,
                      max_bond=b_bond, map_bond=map_bond, zne=zmed,
                      zne_lo=zlo, zne_hi=zhi, zne_fail=zfail,
                      zne_dropped=zdrop,
                      seconds=(time.perf_counter() - t0
                               + (t_map if arm == ARMS[0] else 0.0)))
            points.append(p)
            if verbose:
                print(f"  {arm:>4} L={depth:>3}  w={p.weight:>3}  "
                      f"noisy={p.noisy:+.4f}  TEM={p.tem:+.4f}+-{p.tem_sd:.4f}  "
                      f"gamma={p.gamma_tn:9.4f} (exact {p.gamma_exact:9.4f}, "
                      f"rel {abs(p.gamma_tn / p.gamma_exact - 1):.2e})  "
                      f"map bond={p.map_bond:>4}  B bond={p.max_bond}  "
                      f"{p.seconds:7.1f}s", flush=True)
        if checkpoint is not None:
            checkpoint(points)
        if state_path is not None:
            t0 = time.perf_counter()
            save_state(state_path, cfg, points, rng, mmap)
            if verbose:
                print(f"  state saved: {os.path.getsize(state_path) / 1e9:.2f} GB"
                      f" in {time.perf_counter() - t0:.1f}s", flush=True)
    return points, circuit


def _score_map(mmap, measured, depth, plan, rep):
    """B = M^dag(A) from the standalone map, and what it says about A."""
    n = mmap.circuit.n_qubits
    A = measured.as_observable().as_mps(n, rep)
    B = A if depth == 0 else mmap.observable(A)
    coeff = st.pauli_coefficient(B, measured.letters, rep) * measured.sign
    norm = st.mps_norm(B, n)
    residual = float(np.sqrt(max(norm ** 2 - coeff ** 2, 0.0)) / abs(coeff))
    return float(coeff), residual, int(B.max_bond())


# --- storage -------------------------------------------------------------------
_FIELDS = tuple(f for f in Point.__dataclass_fields__ if f != "arm")


def to_arrays(points) -> dict:
    out = {"arm": np.array([p.arm for p in points])}
    for f in _FIELDS:
        out[f] = np.array([getattr(p, f) for p in points])
    out["overhead"] = np.array([p.overhead for p in points])
    return out


def save(points, cfg: Fig4Config, path, extra=None):
    cols = to_arrays(points)
    cols["config_json"] = json.dumps(asdict(cfg))
    if extra:
        cols.update(extra)
    np.savez_compressed(path, **cols)
    return path


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def from_arrays(cols) -> list:
    """Points back from :func:`to_arrays`' columns (``overhead`` is derived)."""
    kinds = {f.name: f.type for f in fields(Point)}
    return [Point(arm=str(cols["arm"][i]),
                  **{f: (int if kinds[f] == "int" else float)(cols[f][i])
                     for f in _FIELDS})
            for i in range(len(cols["arm"]))]


# --- resumable state -----------------------------------------------------------
def _config_key(cfg: Fig4Config) -> str:
    return json.dumps(asdict(cfg), sort_keys=True)


def save_state(path, cfg: Fig4Config, points, rng, mmap=None):
    """Everything a run needs to continue after its last finished depth.

    The points so far; the shot generator's state, since one stream is drawn
    from across all depths and restoring it is what makes a resumed run draw
    the same shots as an uninterrupted one; and on the map route M^dag itself.
    Written under a temporary name and renamed into place, so a job killed
    mid-write leaves the previous state intact rather than a truncated file.
    """
    arrays = {f"pt_{k}": v for k, v in to_arrays(points).items()}
    arrays["config_json"] = np.array(_config_key(cfg))
    arrays["rng_json"] = np.array(json.dumps(rng.bit_generator.state))
    if mmap is not None:
        arrays.update(mmap.state())
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def load_state(path, cfg: Fig4Config):
    """Read :func:`save_state`'s file: ``(points, rng_state, map_state)``.

    Refuses a file written by a run with any other configuration -- a
    different seed, bond or depth list would splice two experiments together
    without any visible seam.
    """
    with np.load(path, allow_pickle=False) as d:
        saved = json.loads(str(d["config_json"]))
        want = json.loads(_config_key(cfg))
        diff = sorted(k for k in set(saved) | set(want)
                      if saved.get(k) != want.get(k))
        if diff:
            raise ValueError(f"{path} was written by a different run "
                             f"({', '.join(diff)} differ)")
        points = from_arrays({k[3:]: d[k] for k in d.files
                              if k.startswith("pt_")})
        rng_state = json.loads(str(d["rng_json"]))
        map_state = {k: d[k] for k in d.files if k.startswith("map_")}
    return points, rng_state, map_state


def select(cols, arm):
    m = cols["arm"] == arm
    return {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape
                else v) for k, v in cols.items()}


# --- validation ------------------------------------------------------------
def parse_depths(spec: str) -> Tuple[int, ...]:
    """``"0:100:5"`` or ``"0,20,40"`` -> a tuple of depths."""
    if ":" in spec:
        parts = [int(x) for x in spec.split(":")]
        start, stop = parts[0], parts[1]
        step = parts[2] if len(parts) > 2 else 1
        return tuple(range(start, stop + 1, step))
    return tuple(int(x) for x in spec.split(","))


def validate(n_probe=100, depth_probe=20, rep=PTM):
    """Cheap checks that the Fig. 4 configuration is wired up correctly.

    The dense confrontation -- Clifford propagation, the noisy expectation and
    B = M^dag(A) against 2^n x 2^n arithmetic -- lives in
    ``python3 -m tem.tests.test_stabiliser``, which runs at n = 4 where it can
    be decided exactly.  What is checked here is the *paper's configuration*
    at the size it is actually run, which the dense tests cannot reach.
    """
    print("validating the Fig. 4 configuration\n", flush=True)
    ok = True

    def chk(name, got, want, tol=0.0):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print(f"  {'ok  ' if good else 'FAIL'}  {name:<48} "
              f"{got:.6g}  (want {want:.6g})", flush=True)

    def chk_true(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'ok  ' if cond else 'FAIL'}  {name:<48} {detail}", flush=True)

    cfg = Fig4Config(n_qubits=n_probe, depths=(depth_probe,))
    circuit, ch_even, ch_odd = cfg.build()

    print("  the noise model (App. O, stabiliser rows)")
    chk("generators per layer, 3N + 9(N-1)", len(ch_even),
        3 * n_probe + 9 * (n_probe - 1), 0)
    chk("gamma_bar - 1, even layer",
        st.gamma_bar(ch_even, n_probe) - 1.0, st.PAPER_GAMMA_BAR_EXCESS, 1e-9)
    chk("gamma_bar - 1, odd layer",
        st.gamma_bar(ch_odd, n_probe) - 1.0, st.PAPER_GAMMA_BAR_EXCESS, 1e-9)
    raw_even, _ = st.stabiliser_noise(n_probe,
                                      np.random.default_rng(cfg.seed_noise),
                                      calibrated=False)
    scale = (sum(g.rate for g in ch_even)
             / sum(g.rate for g in raw_even))
    print(f"        (this draw before calibration: "
          f"{st.gamma_bar(raw_even, n_probe) - 1:.3g}; "
          f"every rate then scaled by {scale:.4f})")

    print("\n  the circuit (Fig. 4a, App. I)")
    chk("qubits", circuit.n_qubits, n_probe, 0)
    chk("depth", circuit.depth, depth_probe, 0)
    n2 = [sum(1 for op in L.ops if op[0] == "2q") for L in circuit]
    chk_true("cnot bricks alternate 50 / 49",
             n2[::2] == [n_probe // 2] * len(n2[::2])
             and n2[1::2] == [n_probe // 2 - 1] * len(n2[1::2]),
             f"{n2[:4]} ...")
    chk_true("one 1q Clifford on every qubit, every layer",
             all(sum(1 for op in L.ops if op[0] == "1q") == n_probe
                 for L in circuit))
    chk_true("two distinct channels, one per unique cnot layer",
             len({id(L.channel) for L in circuit}) == 2)

    print("\n  the observables")
    fwd, OL = st.layer_strings(circuit, st.z_string(n_probe))
    low = low_weight_observable(n_probe)
    chk("low-weight observable: Pauli weight", low.weight, 20, 0)
    chk_true("low-weight observable: the caption's letters",
             low.counts() == {"I": 80, "X": 17, "Y": 2, "Z": 1},
             str({k: v for k, v in low.counts().items() if k != "I"}))
    print(f"        (O_L at depth {depth_probe}: weight {OL.weight}, "
          f"{ {k: v for k, v in OL.counts().items() if k != 'I'} })")
    chk_true("O_L has high relative Pauli weight", OL.weight > 0.6 * n_probe,
             f"{OL.weight}/{n_probe}")

    print(f"\n  the tensor network at n = {n_probe}, depth = {depth_probe}")
    plan = clifford_plan(cfg.chi)
    sub = circuit[:depth_probe]
    noise_inverse = st.inverse_channel_mpos(sub, plan, rep)
    chk_true("Lambda^-1 is an exact bond-4 MPO",
             all(m.max_bond() == 4 for m in noise_inverse.values()),
             str([m.max_bond() for m in noise_inverse.values()]))
    f = st.noise_factors(sub, fwd[:depth_probe])
    gamma = float(np.prod(1.0 / f))
    tn = st.tem_amplification(sub, OL, plan, rep, noise_inverse=noise_inverse)
    chk("gamma from B = M^dag(A) vs the closed form", tn.gamma, gamma,
        1e-8 * gamma)
    chk("B stays proportional to O_L (residual)", tn.residual, 0.0, 1e-12)
    chk_true(f"vec(B) never approaches the bond cap {cfg.chi}",
             tn.max_bond < 8, f"max bond {tn.max_bond}")
    chk("noisy <O_L> == 1 / gamma", float(np.prod(f)), 1.0 / gamma,
        1e-12 / gamma)
    gpec = st.gamma_pec(sub)
    print(f"        (gamma_PEC = {gpec:.4g}, sqrt = {np.sqrt(gpec):.4g}, "
          f"gamma_TEM = {gamma:.4g}, ratio to sqrt "
          f"{gamma / np.sqrt(gpec):.4f})")

    print("\n" + ("ALL PASS" if ok else "FAILURES"), flush=True)
    return 0 if ok else 1


def map_bond_study(n=8, depth=8, chi=256, rep=PTM, verbose=True):
    """Build M^dag standalone (App. M) beside the observable route, layer by layer.

    Appendix M builds the mitigation map as an MPO independently of the
    observable and compresses it to chi_max; that is the step the paper spends
    63 hours and 100 GB on at n = 100, L = 100, chi = 700.  The observable
    route computes M^dag(A) instead, and for a Clifford circuit that object is
    a single Pauli string.  This puts the two side by side at a size where the
    standalone map is still affordable, and checks they agree while they do.

    Returns one row per depth: the bond each object reached, and the
    amplification each route reports against the closed form.
    """
    from tem.map import MitigationMap

    cfg = Fig4Config(n_qubits=n, depths=(depth,), chi=chi)
    circuit, _e, _o = cfg.build()
    plan = clifford_plan(chi)
    noise_inverse = st.inverse_channel_mpos(circuit, plan, rep)
    fwd, _ = st.layer_strings(circuit, st.z_string(n))
    mmap = MitigationMap(circuit, plan, rep)
    tables, rows = {}, []
    if verbose:
        print(f"  standalone M^dag vs the observable route, n = {n}, "
              f"chi = {chi}\n")
        print(f"  {'L':>3} {'map bond':>9} {'B bond':>7} {'gamma map':>12} "
              f"{'gamma obs':>12} {'gamma exact':>12} {'map rel':>9} "
              f"{'obs rel':>9} {'map s':>7}")
    for l in range(1, depth + 1):
        t0 = time.perf_counter()
        mmap.extend_to(l)
        t_map = time.perf_counter() - t0
        measured = fwd[l - 1]
        B = mmap.observable(measured.as_observable().as_mps(n, rep))
        g_map = st.pauli_coefficient(B, measured.letters, rep) * measured.sign
        arm = st.tem_amplification(circuit[:l], measured, plan, rep,
                                   noise_inverse=noise_inverse)
        f = st.noise_factors(circuit[:l], fwd[:l], tables)
        g_exact = float(np.prod(1.0 / f))
        rows.append((l, int(mmap.max_bond), int(arm.max_bond), g_map,
                     arm.gamma, g_exact, t_map))
        if verbose:
            print(f"  {l:>3} {int(mmap.max_bond):>9} {int(arm.max_bond):>7} "
                  f"{g_map:>12.8f} {arm.gamma:>12.8f} {g_exact:>12.8f} "
                  f"{abs(g_map / g_exact - 1):>9.1e} "
                  f"{abs(arm.gamma / g_exact - 1):>9.1e} {t_map:>7.1f}",
                  flush=True)
    return rows


# --- command line ------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--replot", default=None, metavar="NPZ")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--depths", default="0:100:5")
    ap.add_argument("--chi", type=int, default=700)
    ap.add_argument("--shots", type=int, default=300_000)
    ap.add_argument("--seed-noise", type=int, default=2307)
    ap.add_argument("--seed-circuit", type=int, default=11740)
    ap.add_argument("--seed-shots", type=int, default=4)
    ap.add_argument("--route", choices=("observable", "map"),
                    default="observable",
                    help="observable: push M^dag through A. "
                         "map: build M^dag standalone first (App. M)")
    ap.add_argument("--svd-method", choices=("svd", "rsvd"), default="svd",
                    help="compression of the accumulating map; rsvd is the "
                         "paper's App. P choice")
    ap.add_argument("--no-zne", action="store_true",
                    help="skip the ZNE arm; exact, noisy and TEM only")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="keep the drawn rates instead of matching "
                         "gamma_bar - 1 = 9.1e-4")
    ap.add_argument("--stem", default="fig4_paper")
    ap.add_argument("--state", default=None, metavar="NPZ",
                    help="resumable state, written after every depth; a run "
                         "started on an existing file continues from it")
    ap.add_argument("--map-bond-study", action="store_true",
                    help="build M^dag standalone (App. M) beside the "
                         "observable route, at a size where both are cheap")
    ap.add_argument("--map-n", type=int, default=8)
    ap.add_argument("--map-depth", type=int, default=8)
    ap.add_argument("--map-chi", type=int, default=256)
    a = ap.parse_args(argv)

    if a.validate:
        rc = validate(n_probe=a.n,
                      depth_probe=min(20, max(parse_depths(a.depths))))
        if not (a.run or a.replot):
            return rc
        if rc:
            return rc

    if a.map_bond_study:
        map_bond_study(a.map_n, a.map_depth, a.map_chi)
        if not (a.run or a.replot):
            return 0

    if a.replot:
        from tem import plot
        cols = load(a.replot)
        print(plot.fig4_table(cols))
        fig = plot.fig4(cols)
        out = a.replot.replace(".npz", ".pdf")
        fig.savefig(out, bbox_inches="tight")
        print(f"\nwrote {out}")
        return 0

    if a.run:
        cfg = Fig4Config(n_qubits=a.n, depths=parse_depths(a.depths),
                         chi=a.chi, n_shots=a.shots, seed_noise=a.seed_noise,
                         seed_circuit=a.seed_circuit, seed_shots=a.seed_shots,
                         calibrate_noise=not a.no_calibrate,
                         route=a.route, with_zne=not a.no_zne,
                         svd_method=a.svd_method)
        t0 = time.perf_counter()

        # A map-route run at chi = 700 is measured in days, so every depth is
        # written out as it completes rather than only at the end.
        def checkpoint(pts):
            save(pts, cfg, f"{a.stem}.npz")

        points, circuit = run(cfg, checkpoint=checkpoint,
                              state_path=a.state)
        print(f"\ntotal {time.perf_counter() - t0:.1f}s")
        cols = to_arrays(points)
        save(points, cfg, f"{a.stem}.npz")
        from tem import plot
        print("\n" + plot.fig4_table(cols))
        fig = plot.fig4(cols)
        fig.savefig(f"{a.stem}.pdf", bbox_inches="tight")
        print(f"\nwrote {a.stem}.npz and {a.stem}.pdf")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
