"""Checks for tem.compress -- the explicit truncation policy.

Run:  python3 -m tem.tests.test_compress
"""
import numpy as np
import quimb.tensor as qtn

from tem.compress import (
    CompressionPolicy, CompressionPlan, EXACT,
    legacy_core, paper_appendix_p, exact_plan,
)

np.seterr(all="ignore")
FAIL = 0


def chk(name, cond, detail=""):
    global FAIL
    ok = bool(cond)
    if not ok:
        FAIL += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))


def norm_mpo(n, D, seed):
    M = qtn.MPO_rand(n, D, phys_dim=4, seed=seed)
    return M / M.norm()


# --- policy semantics ------------------------------------------------------
print("policy semantics")
chk("EXACT is a no-op", EXACT.is_noop)
chk("a capped policy is not a no-op",
    not CompressionPolicy(max_bond=8).is_noop)
chk("opts() omits max_bond when None",
    "max_bond" not in CompressionPolicy(max_bond=None).opts())
chk("opts() carries max_bond when set",
    CompressionPolicy(max_bond=8).opts()["max_bond"] == 8)
chk("with_() replaces a field and leaves the rest",
    CompressionPolicy(max_bond=8, method="rsvd").with_(max_bond=4)
    == CompressionPolicy(max_bond=4, method="rsvd"))
chk("gate_opts() carries only max_bond and cutoff",
    set(CompressionPolicy(max_bond=8).gate_opts()) == {"max_bond", "cutoff"})

# --- fused vs post-hoc: a cost axis, not a numerics axis --------------------
print("\nfused vs post-hoc agree to machine precision")
n = 8
A, B = norm_mpo(n, 8, 1), norm_mpo(n, 8, 2)
exact = EXACT.apply(A, B.copy())
en = exact.norm()
chk("EXACT does not truncate", exact.max_bond() == 64,
    f"bond {exact.max_bond()}")

worst = 0.0
for chi in (64, 32, 16, 8, 4):
    f = CompressionPolicy(max_bond=chi, cutoff=0.0, method="svd",
                          fused=True).apply(A, B.copy())
    p = CompressionPolicy(max_bond=chi, cutoff=0.0, method="svd",
                          fused=False).apply(A, B.copy())
    d = float(abs((f - p).norm() / en))
    worst = max(worst, d)
    chk(f"chi={chi:<3} both respect the cap",
        f.max_bond() <= chi and p.max_bond() <= chi)
chk("fused == post-hoc to 1e-12", worst < 1e-12, f"worst {worst:.2e}")

# --- method: the axis that does change the answer --------------------------
print("\nrsvd and svd genuinely differ at equal cap")
seen = []
for chi in (32, 16, 8):
    r = CompressionPolicy(max_bond=chi, cutoff=0.0, method="rsvd",
                          fused=True).apply(A, B.copy())
    s = CompressionPolicy(max_bond=chi, cutoff=0.0, method="svd",
                          fused=True).apply(A, B.copy())
    er = float(abs((r - exact).norm() / en))
    es = float(abs((s - exact).norm() / en))
    seen.append(float(abs((r - s).norm() / en)))
    chk(f"chi={chi:<3} exact svd is no worse than rsvd", es <= er + 1e-12,
        f"svd {es:.3e} vs rsvd {er:.3e}")
chk("rsvd differs from svd by a visible margin", min(seen) > 1e-3,
    f"min |rsvd-svd| {min(seen):.2e}")

# --- presets reproduce the two production scripts --------------------------
print("\npresets match the scripts they are named for")
lc = legacy_core(400)
chk("legacy_core: one policy for every object",
    len({getattr(lc, f) for f in
         ("layer_mpo", "noise_mpo", "map_mpo", "state",
          "observable", "gate_split")}) == 1)
chk("legacy_core: chi=400, cutoff=1e-12, exact svd, post-hoc",
    lc.map_mpo == CompressionPolicy(400, 1e-12, "svd", False))

pp = paper_appendix_p(400)
chk("paper: layer/noise MPOs capped at their exact bond 4",
    pp.layer_mpo.max_bond == 4 and pp.noise_mpo.max_bond == 4)
chk("paper: only the map is capped at chi",
    pp.map_mpo.max_bond == 400)
chk("paper: rsvd with cutoff 0 for every MPO product",
    all(p.method == "rsvd" and p.cutoff == 0.0
        for p in (pp.layer_mpo, pp.noise_mpo, pp.map_mpo)))
chk("paper: MPO products are fused",
    all(p.fused for p in (pp.layer_mpo, pp.noise_mpo, pp.map_mpo)))
chk("paper: the state keeps the post-hoc exact-svd path, cutoff 0",
    pp.state == CompressionPolicy(400, 0.0, "svd", False))
chk("exact_plan truncates nothing anywhere",
    all(getattr(exact_plan(), f).is_noop for f in
        ("layer_mpo", "noise_mpo", "map_mpo", "state",
         "observable", "gate_split")))
chk("plan.summary() reports every policy",
    len(paper_appendix_p().summary().strip().splitlines()) == 6)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
