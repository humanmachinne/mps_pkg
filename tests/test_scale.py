"""Tests for mps_scale (constants spread over the cores) and its use in mps_sum."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mps as tt  # noqa: E402

torch.set_default_dtype(torch.float64)


def _mps(n=8, r=3, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        rl, rr = (1 if i == 0 else r), (1 if i == n - 1 else r)
        T = torch.randn(rl, 2, rr, generator=g)
        out.append(T.to(dtype) if not dtype.is_complex else T + 1j * torch.randn(rl, 2, rr, generator=g))
    return out


def _log2_core_norms(X):
    return [math.log2(float(torch.linalg.norm(T))) for T in X]


@pytest.mark.parametrize('c', [1e-300, 3.7e-150, -2.5e-20, 1e-3, 0.75, 3.0, -1e20, 6.1e150, 1e300,
                               2.0 ** -1074, 1e-300 + 2e-300j])
@pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
def test_scale_is_exact_and_balanced(c, dtype):
    X = _mps(8, 3, dtype)
    Y = tt.mps_scale(X, c)
    assert all(torch.isfinite(T).all() for T in Y)
    # exact: Y = 2**e * (one-core scaling by the mantissa m), and powers of two pass through the
    # contraction without rounding, so the two dense vectors agree bit for bit
    e = math.frexp(abs(c))[1]
    m = c * 2.0 ** -e if abs(e) < 1000 else (complex(math.ldexp(c.real, -e), math.ldexp(c.imag, -e))
                                              if isinstance(c, complex) else math.ldexp(c, -e))
    Xc = [T.to(Y[0].dtype) for T in X]                           # complex c: all cores complex
    one_core = tt.unfold_mps([Xc[0] * m] + Xc[1:])
    assert all(T.dtype == Y[0].dtype for T in Y)
    v = tt.unfold_mps(Y)
    if abs(c) > 1e-280:                                       # dense entries stay normal numbers
        back = torch.ldexp(v.real, torch.tensor(-e)) if not v.is_complex() else \
            torch.complex(torch.ldexp(v.real, torch.tensor(-e)), torch.ldexp(v.imag, torch.tensor(-e)))
        assert torch.equal(back, one_core)
    # balanced: core i changed by 2**e_i (core 0 also by m), |e_i - e/n| < 1
    shift = [a - b for a, b in zip(_log2_core_norms(Y), _log2_core_norms(X))]
    assert all(abs(sh - e / len(X)) <= 2.0 for sh in shift), (shift, e)


def test_powers_of_two_are_exact_bitwise():
    X = _mps(6, 2)
    for c in (2.0 ** -700, 2.0 ** 700, 0.5, 1e-200):
        Y = tt.mps_scale(X, c)
        m, e = math.frexp(c)
        # undo the spreading exactly: core i was scaled by 2**k_i (exact), core 0 also by m
        for T, U in zip(X[1:], Y[1:]):
            ratio = (U / T)[T != 0]
            assert torch.all(ratio == ratio[0]) and math.frexp(float(ratio[0]))[0] == 0.5


def test_identity_zero_nonfinite_and_single_core():
    X = _mps(5)
    assert all(a is b for a, b in zip(tt.mps_scale(X, 1), X))           # c = 1: untouched
    Z = tt.mps_scale(X, 0.0)
    assert float(tt.unfold_mps(Z).abs().max()) == 0.0
    assert not torch.isfinite(tt.mps_scale(X, float('inf'))[0]).all()
    one = [torch.randn(1, 4, 1)]
    assert torch.equal(tt.mps_scale(one, 1e-300)[0], one[0] * 1e-300)


def test_tensor_constant_keeps_autograd():
    X = _mps(6)
    c = torch.tensor(1e-200, requires_grad=True)
    Y = tt.mps_scale(X, c)
    s = tt.unfold_mps(Y).sum() * 1e200
    s.backward()
    assert torch.isclose(c.grad * 1e-200, tt.unfold_mps(X).sum(), rtol=1e-12)


def test_sum_with_extreme_coefficients():
    X, Y = _mps(10, 3, seed=1), _mps(10, 2, seed=2)
    for a, b in [(1e-300, 1e-300), (1e300, -1e300), (1e-200, 3.0)]:
        S = tt.mps_sum(X, Y, a, b)
        assert all(torch.isfinite(T).all() for T in S)
        # compare in log space, the dense vector itself may not be representable
        ref = tt.unfold_mps(tt.mps_sum(X, Y, a / max(abs(a), abs(b)), b / max(abs(a), abs(b))))
        got = tt.unfold_mps(tt.mps_scale(S, 1 / max(abs(a), abs(b))))
        assert torch.allclose(got, ref, rtol=1e-12, atol=1e-12 * float(ref.abs().max()))
    # a tiny coefficient used to underflow on one core: 1e-200 * 1e-200 entries
    S = tt.mps_sum(X, Y, 1e-200, 1e-200)
    S = tt.mps_sum(S, Y, 1e-200, 0.0)
    assert float(torch.linalg.norm(S[0])) > 0 and all(torch.isfinite(T).all() for T in S)


def test_compres_of_tiny_scaled_mps():
    X = _mps(12, 4, seed=3)
    Y = tt.mps_compres(tt.mps_scale(X, 1e-290), 1e-12)
    ref = tt.unfold_mps(tt.mps_compres(X, 1e-12))
    assert torch.allclose(tt.unfold_mps(tt.mps_scale(Y, 1e290)), ref, rtol=1e-10, atol=1e-10 * float(ref.abs().max()))
