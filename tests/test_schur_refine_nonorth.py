import numpy as np
import pytest

from ssj.schur_refine_nonorth import eigvals32_nonorth
from tests.test_schur_refine import _matched, _ginibre, _near_sym


@pytest.mark.parametrize("mk", [_ginibre, _near_sym])
@pytest.mark.parametrize("n", [120, 300])
def test_nonorth_matches_dgeev(mk, n):
    A = mk(n)
    nrm = np.linalg.norm(A, 2)
    wref = np.linalg.eigvals(A)
    for start in ("lu", "polar2"):
        w = eigvals32_nonorth(A, start=start)
        assert _matched(w, wref, nrm) < 1e-11


def test_polar1_start_is_inexact_by_construction():
    A = _ginibre(200, s=7)
    nrm = np.linalg.norm(A, 2)
    wref = np.linalg.eigvals(A)
    e_lu = _matched(eigvals32_nonorth(A, start="lu"), wref, nrm)
    e_p1 = _matched(eigvals32_nonorth(A, start="polar1"), wref, nrm)
    assert e_lu < 1e-12
    assert e_p1 > 10 * e_lu           # the 1e-10 defect is never removed
