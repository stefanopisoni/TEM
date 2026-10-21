"""The protocol end to end: learn the SSP noise of one layer from its
two-qubit data, invert it, and mitigate a circuit with TEM.

Groups:
  tem    The Fig. 3 circuit of the TEM paper (TFIM Trotter steps, four
         noise-bearing layers per step) at n = 8, up to 5 steps (20 layers),
         with the same SSP noise channel after every layer.  At n = 8 the
         tensor networks at bond 256 are exact, so every difference below is
         physics.  True noise: device-like SSP Lindblad noise
         (`channels.device_channel`, scale 1 and 5) and hidden-Markov noise
         (chi = 2, eps = 0.003 and 0.015); two channels each.  For K = 10^3 ...
         10^7 shots per setting (three data sets each) and exact data, the
         model of the noise's family is learned (`pipeline.characterise`),
         inverted, and used in TEM's observable-side route; the noisy state
         always comes from the true channel.  Observables: Z^{(x)n}, mean Z,
         mean nearest-neighbour ZZ, mean X.
  fig3   The same at the paper's own size, n = 10, bond 400 (truncated, so
         TEM with the learned inverse is compared with TEM with the true
         inverse at identical truncation), device-like noise, one channel,
         K = 10^4 ... 10^7 and exact data.
  fig4   The paper's Fig. 4 circuit (100-qubit Clifford brickwork) at depth 5
         and 10, observable O_L = U_L Z^(x)N U_L^dag (ideal value 1),
         device-like noise at the Fig. 4 rate level with coherent errors.
         Non-Pauli noise makes B = M^dag(O_L) spread (bond 157 at depth 10,
         against 1 for Pauli noise), so depth is limited to what bond 512
         holds exactly.  The TEM value is <0| N^dag(B) |0>: B pushed back
         through the true noisy circuit.  One record per depth and piece
         (true noise, or the noise learned from K = 10^5 ... 10^8 or exact
         data), so a long run keeps what it has finished.
  bond   TEM's cost with non-Pauli noise: the Fig. 4 circuit at n = 20, depth
         5 ... 20, bond 512, true noise, and its Pauli twirl (the diagonal of
         its PTM) as a control: bond of B and the TEM value (ideal 1).
  scale  Learning only, device-like noise (scale 1), N = 10 ... 100, from
         nearest-neighbour data in two parallel rounds: channel error,
         residual noise, chi^2, fit time.

Writes results/protocol.json (or $SSP_RESULTS), resuming from it;
$SSP_WORKERS processes (default 8).  `python run_protocol.py <group> ...`.
Run on the cluster (submit_ssp_learning.slurm, SSP_SCRIPT=run_protocol.py).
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # the repository root, for `tem`

import channels        # noqa: E402
import pipeline as P   # noqa: E402
import ssp             # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # Accelerate noise

SHOTS = (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7)
REPS = 3
N_TEM, STEPS, CHI = 8, 5, 256
TFIM = dict(h=1.0, J=0.5236, dt=0.5)        # the paper's Fig. 3 parameters
FIG4_TRUTH = {'family': 'device', 'scale': 1.0, 'rates': 'fig4', 'coherent': 3e-4}


def jobs():
    out = []
    seed = 7000

    def add(group, truth, n, k, **opts):
        nonlocal seed
        for _ in range(k):
            seed += 1
            out.append(dict(group=group, truth=truth, n=n, seed=seed, **opts))

    for truth in ({'family': 'device', 'scale': 1.0}, {'family': 'device', 'scale': 5.0},
                  {'family': 'markov', 'chi': 2, 'eps': 0.003},
                  {'family': 'markov', 'chi': 2, 'eps': 0.015}):
        add('tem', truth, N_TEM, 2, steps=STEPS, chi=CHI, shots=SHOTS, reps=REPS)
    add('fig3', {'family': 'device', 'scale': 1.0}, 10, 1, steps=5, chi=400,
        shots=SHOTS[1:], reps=1)
    # Fig. 4 in pieces, one channel (one seed): per depth, the noisy and
    # true-noise TEM values ('true'), and TEM with the noise learned from K
    # shots per setting or from exact data ('exact'), each saved on its own.
    seed += 1
    for depth in (5, 10):
        for part in ('true',) + SHOTS[2:] + (10 ** 8, 'exact'):
            out.append(dict(group='fig4', truth=FIG4_TRUTH, n=100, seed=seed, depth=depth,
                            chi=512, part=part))
    for n in (10, 20, 50, 100):
        add('scale', {'family': 'device', 'scale': 1.0}, n, 2)
    seed += 1
    for depth in (5, 10, 15, 20):
        for part in ('ssp', 'pauli'):
            out.append(dict(group='bond', truth=FIG4_TRUTH, n=20, seed=seed, depth=depth,
                            chi=512, part=part))
    return out


def observables(n):
    from tem import observable as ob
    return [ob.global_z(n),
            ob.Observable(tuple((1.0 / n, ((q, 'Z'),)) for q in range(n)), 'mean Z', 'z'),
            ob.Observable(tuple((1.0 / (n - 1), ((q, 'Z'), (q + 1, 'Z'))) for q in range(n - 1)),
                          'mean ZZ', 'zz'),
            ob.Observable(tuple((1.0 / n, ((q, 'X'),)) for q in range(n)), 'mean X', 'x')]


def true_channel(truth, n, rng):
    fam = truth['family']
    kw = {k: v for k, v in truth.items() if k != 'family'}
    E, par, _ = channels.make(fam, n, rng, **kw)
    if fam == 'device':
        Einv = channels.lindblad_inverse_cores(par['rot'], par['c'], par['pair'])
    else:
        Einv = ssp.inverse(E)
    return E, Einv


def model_for(truth):
    return 'lindblad' if truth['family'] == 'device' else 'markov'


def run_tem(job):
    from tem import channels as tch, circuit as ci, map as tmap
    from tem.basis import PTM
    from tem.compress import legacy_core
    n, steps_max, chi = job['n'], job['steps'], job['chi']
    rng = np.random.default_rng(job['seed'])
    E, Einv = true_channel(job['truth'], n, rng)
    idn = ssp.identity_cores(n)
    rec = dict(job, noise=ssp.distance(E, idn) / ssp.frobenius(idn), bond=ssp.bond_dims(E))
    plan = legacy_core(chi, cutoff=0.0)
    obs = observables(n)
    rec['observables'] = [o.name for o in obs]
    true = tch.MPOChannel(E, Einv, 'true')

    def circ(ch, steps):
        return ci.tfim_trotter(n, steps, TFIM['h'], TFIM['J'], TFIM['dt'], ch, ch)

    def tem_values(ch, noisy_states):
        out = []
        for s in range(1, steps_max + 1):
            c = circ(ch, s)
            out.append([PTM.expect(tmap.apply_to_observable(o.as_mps(n, PTM), c, plan),
                                   noisy_states[s - 1], n).real for o in obs])
        return out

    noisy_states, rec['ideal'], rec['noisy'] = [], [], []
    for s in range(1, steps_max + 1):
        c = circ(true, s)
        ideal_state = tmap.evolve(c, plan, noiseless=True)
        noisy_state = tmap.evolve(c, plan)
        noisy_states.append(noisy_state)
        rec['ideal'].append([PTM.expect(o.as_mps(n, PTM), ideal_state, n).real for o in obs])
        rec['noisy'].append([PTM.expect(o.as_mps(n, PTM), noisy_state, n).real for o in obs])
    rec['tem_true'] = tem_values(true, noisy_states)
    rec['runs'] = []
    model = model_for(job['truth'])
    for K in tuple(job['shots']) + (None,):
        for rep in range(job['reps'] if K else 1):
            r_rng = np.random.default_rng([job['seed'], K or 0, rep])
            data, learned = P.characterise(E, K, r_rng, model=model, exact=K is None)
            r = {'shots': K, 'rep': rep, 'total_shots': data.total_shots(),
                 'chi2_dof': learned.chi2_dof, 'fit_seconds': learned.seconds,
                 'inverse_bond': max(A.shape[3] for A in learned.inverse[:-1]),
                 **P.assess(learned, E)}
            t = time.time()
            r['tem'] = tem_values(tch.MPOChannel(learned.cores, learned.inverse), noisy_states)
            r['tem_seconds'] = time.time() - t
            rec['runs'].append(r)
    return rec


def on_zero(B, n):
    """<0|B|0> = Tr[B |0><0|^n]: the sum of B's coefficients on {I, Z}^n,
    by an explicit left-to-right sweep (quimb's searched contraction
    overruns numpy's 64-dimension limit at n = 100)."""
    from tem.estimator import mps_to_lrp_arrays
    acc = np.ones(1)
    for A in mps_to_lrp_arrays(B, n):
        acc = acc @ (A[:, :, 0] + A[:, :, 3])
    return float(np.real(acc.reshape(-1)[0]))


def back_through_noisy(B, circ, n, plan):
    """N^dag(B): the observable B pushed back through the noisy circuit."""
    from tem import map as tmap
    from tem.basis import PTM
    for L in reversed(circ.layers):
        B = tmap.apply_channel(B, L.channel, n, plan.observable, PTM, adjoint=True)
        B = tmap.apply_ops(B, L.ops, plan.gate_split, PTM, inverse=True)
    return B


def run_fig4(job):
    from tem import channels as tch, map as tmap, stabiliser as st
    from tem.basis import PTM
    from tem.compress import legacy_core
    n, chi, depth, part = job['n'], job['chi'], job['depth'], job['part']
    rng = np.random.default_rng(job['seed'])
    E, Einv = true_channel(job['truth'], n, rng)
    idn = ssp.identity_cores(n)
    rec = dict(job, noise=ssp.distance(E, idn) / ssp.frobenius(idn), runs=[])
    plan = legacy_core(chi, cutoff=1e-12)
    true = tch.MPOChannel(E, Einv, 'true')
    circ = st.brickwork(n, depth, true, true)
    obs = st.layer_strings(circ, st.z_string(n))[0][depth - 1].as_observable().as_mps(n, PTM)
    if part == 'true':
        rec['noisy'] = on_zero(back_through_noisy(obs.copy(), circ, n, plan), n)
        B = tmap.apply_to_observable(obs.copy(), circ, plan)
        rec['bond_true'] = B.max_bond()
        rec['tem_true'] = on_zero(back_through_noisy(B, circ, n, plan), n)
        return rec
    K = None if part == 'exact' else part
    r_rng = np.random.default_rng([job['seed'], K or 0])
    data, learned = P.characterise(E, K, r_rng, model='lindblad', exact=K is None)
    r = {'shots': K, 'rep': 0, 'total_shots': data.total_shots(),
         'chi2_dof': learned.chi2_dof, 'fit_seconds': learned.seconds,
         **P.assess(learned, E)}
    lc = tch.MPOChannel(learned.cores, learned.inverse)
    t = time.time()
    B = tmap.apply_to_observable(obs.copy(), st.brickwork(n, depth, lc, lc), plan)
    r['bond'] = B.max_bond()
    r['tem'] = on_zero(back_through_noisy(B, circ, n, plan), n)
    r['tem_seconds'] = time.time() - t
    rec['runs'].append(r)
    return rec


def run_bond(job):
    from tem import channels as tch, map as tmap, stabiliser as st
    from tem.basis import PTM
    from tem.compress import legacy_core
    n, depth = job['n'], job['depth']
    rng = np.random.default_rng(job['seed'])
    E, Einv = true_channel(job['truth'], n, rng)
    if job['part'] == 'pauli':
        E = [np.einsum('labr,ab->labr', A, np.eye(A.shape[1])) for A in E]
        Einv = ssp.inverse(E)
    plan = legacy_core(job['chi'], cutoff=1e-12)
    true = tch.MPOChannel(E, Einv, job['part'])
    circ = st.brickwork(n, depth, true, true)
    obs = st.layer_strings(circ, st.z_string(n))[0][depth - 1].as_observable().as_mps(n, PTM)
    rec = dict(job, runs=[])
    rec['noisy'] = on_zero(back_through_noisy(obs.copy(), circ, n, plan), n)
    t = time.time()
    B = tmap.apply_to_observable(obs.copy(), circ, plan)
    rec['bond_true'] = B.max_bond()
    rec['tem_true'] = on_zero(back_through_noisy(B, circ, n, plan), n)
    rec['tem_seconds'] = time.time() - t
    return rec


def run_scale(job):
    n = job['n']
    rng = np.random.default_rng(job['seed'])
    E, _ = true_channel(job['truth'], n, rng)
    idn = ssp.identity_cores(n)
    rec = dict(job, noise=ssp.distance(E, idn) / ssp.frobenius(idn), runs=[])
    for K in SHOTS[1:] + (None,):
        for rep in range(2 if K else 1):
            r_rng = np.random.default_rng([job['seed'], K or 0, rep])
            data, learned = P.characterise(E, K, r_rng, model='lindblad', exact=K is None)
            rec['runs'].append({'shots': K, 'rep': rep, 'total_shots': data.total_shots(),
                                'chi2_dof': learned.chi2_dof, 'fit_seconds': learned.seconds,
                                'n_params': learned.n_params, 'n_data': len(data.estimate),
                                **P.assess(learned, E)})
    return rec


def run(job):
    t0 = time.time()
    rec = {'scale': run_scale, 'fig4': run_fig4, 'bond': run_bond}.get(job['group'], run_tem)(job)
    rec['seconds'] = time.time() - t0
    return rec


def key(job):
    return (job['group'], json.dumps(job['truth'], sort_keys=True), job['n'], job['seed'],
            job.get('depth'), job.get('part'))


def safe_run(job):
    """`run`, with any failure recorded instead of stopping the pool."""
    try:
        return run(job)
    except Exception as exc:     # noqa: BLE001
        import traceback
        return dict(job, error=repr(exc), trace=traceback.format_exc())


def main():
    todo = jobs()
    if len(sys.argv) > 1:
        todo = [j for j in todo if j['group'] in sys.argv[1:]]
    todo.sort(key=lambda j: -{'fig3': 1000, 'fig4': 900 + j.get('depth', 0),
                              'tem': 60}.get(j['group'], j['n']))
    path = os.environ.get('SSP_RESULTS', os.path.join(HERE, 'results', 'protocol.json'))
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
            msg = f"[{len(results)}] {rec['group']} {rec['truth']} N={rec['n']}"
            if 'part' in rec:
                msg += f" depth={rec['depth']} part={rec['part']}"
            if 'error' in rec:
                print(msg + ' FAILED ' + rec['error'], flush=True)
                print(rec.get('trace', ''), flush=True)
                continue
            last = [r for r in rec['runs'] if r['shots'] == 10 ** 7]
            if last:
                msg += f" eta(K=1e7)={np.median([r['eta'] for r in last]):.2e}"
            print(msg + f" ({rec['seconds']:.0f}s)", flush=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
