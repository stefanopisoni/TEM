"""Run every check in the package.

    python3 -m tem.tests.run_all

Each test module prints its own checks and exits non-zero on failure; this
runner reports a summary and exits non-zero if any module failed.  No pytest.
"""
import subprocess
import sys

# test_dense comes first: it is the one module that checks the package against
# exact dense arithmetic rather than against another tensor network, so if the
# conventions are wrong everything after it is measuring the wrong thing.
MODULES = [
    "tem.tests.test_dense",
    "tem.tests.test_compress",
    "tem.tests.test_basis",
    "tem.tests.test_primitives",
    "tem.tests.test_weights",
    "tem.tests.test_b3",
    "tem.tests.test_map_estimator",
    "tem.tests.test_mpo_channel",
    "tem.tests.test_sweep",
    "tem.tests.test_stabiliser",
    "tem.tests.test_paper_plot",
]


def main() -> int:
    results = []
    for mod in MODULES:
        print("=" * 68, flush=True)
        print(f"  {mod}", flush=True)
        print("=" * 68, flush=True)
        rc = subprocess.call([sys.executable, "-m", mod])
        results.append((mod, rc))
        print()

    print("=" * 68)
    failed = [m for m, rc in results if rc != 0]
    for mod, rc in results:
        print(f"  {'PASS' if rc == 0 else 'FAIL'}  {mod}")
    print("=" * 68)
    print(f"  {len(results) - len(failed)}/{len(results)} modules passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
