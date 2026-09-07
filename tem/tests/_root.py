"""Put the repository root on sys.path and neutralise the monolith's import.

Some checks still cross-reference the production script at the repository root
(`test_tem_mpo_SPL_TN.py`) because the tensor primitives have not been
extracted into the package yet -- that is phase 2.  Importing it is only safe
with TEM_IMPORT_ONLY=1, which suppresses its module-level sweep.

Once `tem.map` and friends exist, this shim and every import that uses it
should disappear.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def core():
    """Import and return the root production script, without running it."""
    os.environ["TEM_IMPORT_ONLY"] = "1"
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        import test_tem_mpo_SPL_TN as _core
    return _core
