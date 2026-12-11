"""Tests for the robust SVD (mps.svd) used by mps_compres, psi2mps and the truncation helpers.

Run:  python -m pytest tests -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mps as tt  # noqa: E402
from mps import core  # noqa: E402

torch.set_default_dtype(torch.float64)

# A core met while compressing a narrow Gaussian QTT (subnormal entry -1.4e-313): LAPACK's
# gesdd reports "failed to converge" on it in complex128.
GESDD_FAILS = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.43700418126e-313],
    [-4.411386769661392e-244, -2.7912748518882142e-183, -3.640327288173627e-131, -9.785626185160574e-88,
     -5.421845948680795e-53, -6.191788139835697e-27, -1.4574557034935211e-09, -0.7071067811865476],
    [-0.7071067811865476, -1.4574557527995057e-09, -6.191788139835698e-27, -5.421845948680796e-53,
     -9.785626185160574e-88, -3.640327288173627e-131, -2.7912748518882142e-183, -4.411386769661392e-244],
    [-9.19790100706881e-260, 0.0, 0.0, 0.0, -6.557012054924817e-69, 0.0, 0.0, 0.0],
]


def _check(T, U, S, Vh):
    k = min(T.shape)
    assert U.shape == (T.shape[0], k) and S.shape == (k,) and Vh.shape == (k, T.shape[1])
    assert U.dtype == T.dtype and Vh.dtype == T.dtype and not S.dtype.is_complex
    assert torch.all(S[:-1] >= S[1:]) and torch.all(S >= 0)
    scale = float(T.abs().max()) or 1.0
    assert float((U * S.to(U.dtype) @ Vh - T).abs().max()) <= 1e-13 * scale
    I = torch.eye(k, dtype=T.dtype)
    rank = int((S > 1e-13 * S[0]).sum()) if S[0] > 0 else 0
    assert torch.allclose((U.mH @ U)[:rank, :rank], I[:rank, :rank], atol=1e-12)
    assert torch.allclose((Vh @ Vh.mH)[:rank, :rank], I[:rank, :rank], atol=1e-12)


def test_real_gesdd_failure_is_recovered():
    T = torch.tensor(GESDD_FAILS).to(torch.complex128)
    U, S, Vh = tt.svd(T)
    _check(T, U, S, Vh)
    U, S, Vh = tt.svd_matrix_eps(T, 1e-14)                     # what mps_compres calls
    assert U.shape[1] == 2                                     # two O(1) singular values


def _failing_driver(n_fail, monkeypatch):
    """Make torch.linalg.svd (default driver) fail the first n_fail times."""
    real = torch.linalg.svd
    calls = {'n': 0}

    def fake(A, *a, **kw):
        if kw.get('driver') is None and calls['n'] < n_fail:
            calls['n'] += 1
            raise torch.linalg.LinAlgError('linalg.svd: The algorithm failed to converge (simulated)')
        return real(A, *a, **kw)

    monkeypatch.setattr(torch.linalg, 'svd', fake)
    return calls


@pytest.mark.parametrize('n_fail, scipy', [(1, True),         # stage 1: rescaled, flushed
                                           (2, True),          # stage 2: QR-preconditioned
                                           (3, True),          # stage 3: scipy gesvd
                                           (3, False)])        # stage 4: perturbation (no scipy)
@pytest.mark.parametrize('shape', [(7, 4), (4, 7), (5, 5)])
@pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
def test_every_fallback_stage(n_fail, scipy, shape, dtype, monkeypatch):
    if not scipy:
        monkeypatch.setitem(sys.modules, 'scipy', None)
        monkeypatch.setitem(sys.modules, 'scipy.linalg', None)
    g = torch.Generator().manual_seed(0)
    T = torch.randn(*shape, generator=g).to(dtype) * 1e-200
    if dtype.is_complex:
        T = T + 1j * torch.randn(*shape, generator=g) * 1e-200
    T[0] = 0                                                   # rank deficient
    _failing_driver(n_fail, monkeypatch)
    U, S, Vh = tt.svd(T)
    _check(T, U, S, Vh)


def test_gives_up_with_original_error(monkeypatch):
    _failing_driver(10, monkeypatch)
    monkeypatch.setitem(sys.modules, 'scipy', None)            # no scipy: stage 3 skipped
    monkeypatch.setitem(sys.modules, 'scipy.linalg', None)
    with pytest.raises(torch.linalg.LinAlgError, match='simulated'):
        tt.svd(torch.randn(4, 3))


def test_nan_input_raises_clear_error(monkeypatch):
    _failing_driver(1, monkeypatch)
    T = torch.randn(4, 3)
    T[1, 2] = float('nan')
    with pytest.raises(ValueError, match='nan/inf'):
        tt.svd(T)


def test_zero_matrix(monkeypatch):
    _failing_driver(1, monkeypatch)
    U, S, Vh = tt.svd(torch.zeros(5, 3, dtype=torch.complex128))
    assert torch.all(S == 0) and U.shape == (5, 3) and Vh.shape == (3, 3)


def test_mps_compres_survives_gesdd_failures(monkeypatch):
    g = torch.Generator().manual_seed(3)
    X = [torch.randn(1, 2, 4, generator=g)] + [torch.randn(4, 2, 4, generator=g) for _ in range(4)] \
        + [torch.randn(4, 2, 1, generator=g)]
    ref = tt.unfold_mps(tt.mps_compres(X, 1e-14))
    _failing_driver(3, monkeypatch)                            # the first SVDs of the sweep fail
    out = tt.unfold_mps(tt.mps_compres(X, 1e-14))
    assert torch.allclose(out, ref, atol=1e-12 * float(ref.abs().max()))


def test_fast_path_unchanged():
    T = torch.randn(6, 4, generator=torch.Generator().manual_seed(1))
    for a, b in zip(tt.svd(T), torch.linalg.svd(T, full_matrices=False)):
        assert torch.equal(a, b)
    assert core.svd_matrix_eps.__module__ == 'mps.core'
