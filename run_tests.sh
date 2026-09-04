#!/bin/sh
# Run every test suite.  There is no pytest in this environment, so each
# tests_*.py is a standalone script that exits non-zero on failure.
#
# Run this after touching anything in the pipeline: the suites check different
# layers and it is easy to leave one stale.  tests_ptm.py in particular pins
# REPRESENTATION on purpose, and went stale unnoticed once when gate_super_1q
# gained a dispatch.
set -e
cd "$(dirname "$0")"
fail=0
for t in tests_ptm.py tests_pauli_weight.py tests_representation.py \
         tests_b3_protocol.py; do
    printf '%-30s ' "$t"
    if out=$(conda run -n qibo_stable python "$t" 2>&1); then
        printf 'PASS\n'
    else
        printf 'FAIL\n'; echo "$out" | tail -20; fail=1
    fi
done
[ "$fail" = 0 ] && echo "all suites pass" || echo "SUITES FAILED"
exit $fail
