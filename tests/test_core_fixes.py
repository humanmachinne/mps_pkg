"""Tests for shift_mpo / toeplitz_mpo, eps rounding in mps_compres, and rand_Hadamard_prod.

Run:  python -m pytest tests -q      (or  python tests/test_core_fixes.py)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mps as tt  # noqa: E402

torch.set_default_dtype(torch.float64)


def vec2mps(v):
    L = int(round(torch.log2(torch.tensor(float(v.numel()))).item()))
    if L == 1:
        return [v.reshape(1, 2, 1)]
    return tt.psi2mps(v, torch.tensor(L * [2]), 2 ** L)


def decaying_mps(L, r, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (0.01 ** (1.0 / r)) ** torch.arange(r, dtype=torch.float64)
    cores = []
    for i in range(L):
        rl, rr = (1 if i == 0 else r), (1 if i == L - 1 else r)
        T = torch.randn(rl, 2, rr, generator=g)
        if dtype.is_complex:
            T = T + 1j * torch.randn(rl, 2, rr, generator=g)
        cores.append(T * w[:rr].to(T.dtype))
    return cores


# ---------------------------------------------------------------- shift / toeplitz

def test_shift_all_n():
    for L in (1, 2, 5):
        N = 2 ** L
        v = torch.randn(N, dtype=torch.complex128)
        m = vec2mps(v)
        j = torch.arange(N)
        for n in range(-2 * N, 2 * N + 1):
            for periodic in (True, False):
                S = tt.shift_mpo(L, torch.tensor([n]) if n % 3 == 0 else n, periodic=periodic,
                                 dtype=torch.complex128)
                out = tt.unfold_mps(tt.mpo_mps(S, m)) if L > 1 else torch.einsum('anmb,amb->n', S[0], m[0])
                if periodic:
                    exp = v[(j + n) % N]
                else:
                    i = j + n
                    exp = torch.where((i >= 0) & (i < N), v[i.clamp(0, N - 1)], torch.zeros_like(v))
                assert torch.allclose(out, exp, atol=1e-12), (L, n, periodic)
                assert max(T.shape[0] for T in S) <= 2 and max(T.shape[3] for T in S) <= 2


def test_shift_default_is_circulant_and_unitary():
    L, N = 6, 64
    M = tt.unfold_mpo(tt.shift_mpo(L, 5)).reshape(N, N)
    assert torch.allclose(M @ M.T, torch.eye(N))
    assert M[N - 1, 4] == 1                                   # (S v)[N-1] = v[(N-1+5) mod N] = v[4]


def test_toeplitz_default_unchanged_and_periodic_option():
    L, N = 5, 32
    D = tt.unfold_mpo(tt.toeplitz_mpo(L, {-1: 1, 0: -2, 1: 1})).reshape(N, N)
    ref = -2 * torch.eye(N) + torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
    assert torch.allclose(D, ref, atol=1e-12)                 # zero (Dirichlet) boundary as before
    Dp = tt.unfold_mpo(tt.toeplitz_mpo(L, {-1: 1, 0: -2, 1: 1}, periodic=True)).reshape(N, N)
    ref[0, N - 1] = ref[N - 1, 0] = 1
    assert torch.allclose(Dp, ref, atol=1e-12)


# ---------------------------------------------------------------- eps rounding

def test_svd_matrix_eps_frobenius():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(60, 40, generator=g) @ torch.diag(0.7 ** torch.arange(40.)) @ torch.randn(40, 40, generator=g)
    for eps in (1e-1, 1e-3, 1e-6, 1e-10):
        U, S, Vh = tt.svd_matrix_eps(A, eps)
        err = torch.linalg.norm(A - U @ torch.diag(S) @ Vh) / torch.linalg.norm(A)
        assert err <= eps * (1 + 1e-8)
        if S.numel() > 1:                                     # minimal: one less would violate
            U2, S2, V2 = U[:, :-1], S[:-1], Vh[:-1]
            assert torch.linalg.norm(A - U2 @ torch.diag(S2) @ V2) / torch.linalg.norm(A) > eps


def test_mps_compres_eps_is_global_relative_error():
    for dtype in (torch.float64, torch.complex128):
        X = tt.mps_prod(decaying_mps(14, 8, dtype, 1), decaying_mps(14, 8, dtype, 2))   # bond 64
        x = tt.unfold_mps(X)
        prev_bond = 10 ** 9
        for eps in (1e-1, 1e-2, 1e-4, 1e-8, 1e-12):
            Y = tt.mps_compres(X, eps)
            err = (torch.linalg.norm(tt.unfold_mps(Y) - x) / torch.linalg.norm(x)).item()
            assert err <= eps, (dtype, eps, err)
            b = max(T.shape[2] for T in Y)
            assert b <= 64
        assert max(T.shape[2] for T in tt.mps_compres(X, 1e-1)) < max(T.shape[2] for T in tt.mps_compres(X, 1e-8))


def test_mps_compres_exact_rank_kept():
    L, N = 12, 4096
    x = torch.sin(torch.linspace(0, 6.28, N)) + torch.linspace(0, 1, N) ** 2          # rank <= 2 + 3
    Y = tt.mps_compres(vec2mps(x), 1e-12)
    assert max(T.shape[2] for T in Y) <= 5
    assert torch.allclose(tt.unfold_mps(Y), x, atol=1e-10)


# ---------------------------------------------------------------- randomised Hadamard product

def _best_and_sketch(dtype, r, chi, **kw):
    A, B = decaying_mps(12, r, dtype, 3), decaying_mps(12, r, dtype, 4)
    exact = tt.unfold_mps(A) * tt.unfold_mps(B)
    best = tt.unfold_mps(tt.mps_compres(tt.mps_prod(A, B), chi, 'bond'))
    sk = tt.rand_Hadamard_prod(A, B, chi, generator=torch.Generator().manual_seed(0), **kw)
    rel = lambda y: (torch.linalg.norm(y - exact) / torch.linalg.norm(exact)).item()  # noqa: E731
    return rel(best), rel(tt.unfold_mps(sk)), sk


def test_rand_hadamard_exact_when_bond_suffices():
    for dtype in (torch.float64, torch.complex128):
        A, B = decaying_mps(10, 3, dtype, 5), decaying_mps(10, 4, dtype, 6)
        exact = tt.unfold_mps(A) * tt.unfold_mps(B)
        sk = tt.rand_Hadamard_prod(A, B, 12)                  # rank(A (.) B) <= 12
        assert torch.allclose(tt.unfold_mps(sk), exact, atol=1e-10 * exact.abs().max())


def test_rand_hadamard_near_optimal_real_and_complex():
    for dtype in (torch.float64, torch.complex128):
        best, sk, Y = _best_and_sketch(dtype, 8, 16)
        assert Y[0].dtype == dtype and max(T.shape[2] for T in Y) <= 16
        assert sk <= 1.6 * best, (dtype, best, sk)


def test_rand_hadamard_eps_and_phys_dim():
    best, sk, Y = _best_and_sketch(torch.complex128, 6, 36, eps=1e-10)
    assert sk < 1e-9
    g = torch.Generator().manual_seed(1)
    A = [torch.randn(1, 3, 4, generator=g), torch.randn(4, 3, 4, generator=g), torch.randn(4, 3, 1, generator=g)]
    B = [torch.randn(1, 3, 2, generator=g), torch.randn(2, 3, 2, generator=g), torch.randn(2, 3, 1, generator=g)]
    exact = tt.unfold_mps(A) * tt.unfold_mps(B)
    assert torch.allclose(tt.unfold_mps(tt.rand_Hadamard_prod(A, B, 8)), exact, atol=1e-10)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
