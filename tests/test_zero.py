"""A zero MPS (all cores zero, or one zero core) must stay an exact zero, not become nan;
and the QR used by the canonical sweeps must not return nan for a finite matrix."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mps as tt  # noqa: E402


def _rand(L=6, d=2, r=3, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    bonds = [1] + [r] * (L - 1) + [1]
    return [torch.randn(bonds[i], d, bonds[i + 1], generator=g, dtype=torch.float64).to(dtype)
            for i in range(L)]


def _zeros(where):
    """A zero MPS: every core zero ('all'), or a single zero core at a position."""
    X = _rand(dtype=torch.complex128)
    if where == 'all':
        return [torch.zeros_like(T) for T in X]
    X[where] = torch.zeros_like(X[where])
    return X


@pytest.mark.parametrize('where', ['all', 0, 3, 5])
@pytest.mark.parametrize('method,par', [('eps', 1e-10), ('bond', 4)])
def test_compress_zero(where, method, par):
    out = tt.mps_compres(_zeros(where), par, method)
    assert len(out) == 6
    assert all(T.shape == (1, 2, 1) for T in out)
    assert all(T.dtype == torch.complex128 for T in out)
    assert all(bool((T == 0).all()) for T in out)


@pytest.mark.parametrize('where', ['all', 0, 3, 5])
def test_canonical_zero(where):
    for f in (tt.left_canonical, tt.right_canonical):
        cores, log_norm = f(_zeros(where))
        assert log_norm.item() == -math.inf
        assert float(tt.unfold_mps(tt.spread_the_norm(cores, log_norm)).abs().max()) == 0
        for T in cores:                          # still orthonormal (product of unit vectors)
            assert torch.linalg.norm(T).item() == pytest.approx(1.0)


@pytest.mark.parametrize('where', ['all', 3])
def test_norms_of_zero(where):
    Z, X = _zeros(where), _rand(dtype=torch.complex128, seed=1)
    assert tt.logZ(Z).item() == -math.inf
    assert float(tt.mps_mps(Z, X).abs()) == 0
    assert float(tt.mps_mps(X, Z).abs()) == 0
    bits = torch.randint(0, 2, (6, 20))
    assert bool((tt.query_mps(Z, bits) == 0).all())


def test_nonzero_unchanged():
    X = _rand()
    v = tt.unfold_mps(X)
    assert torch.allclose(tt.unfold_mps(tt.mps_compres(X, 1e-14)), v, atol=1e-12 * v.abs().max())
    assert tt.logZ(X).item() == pytest.approx(math.log(float(v @ v)))
    bits = torch.randint(0, 2, (6, 20))
    idx = sum(bits[i] * 2 ** (5 - i) for i in range(6))
    assert torch.allclose(tt.query_mps(X, bits), v[idx])


def test_compress_then_use_zero():
    """A rounded zero takes part in further arithmetic without nan."""
    Z = tt.mps_compres(_zeros('all'), 1e-12)
    X = _rand()
    S = tt.mps_compres(tt.mps_sum(Z, X), 1e-12)
    assert torch.allclose(tt.unfold_mps(S).real, tt.unfold_mps(X))


@pytest.mark.parametrize('where', ['all', 3])
def test_rand_hadamard_with_zero(where):
    Z, X = _zeros(where), _rand(dtype=torch.complex128, seed=1)
    for A, B in ((Z, X), (X, Z)):
        for kw in ({}, {'eps': 1e-12}, {'oversample': 0}):
            out = tt.rand_Hadamard_prod(A, B, 4, **kw)
            v = tt.unfold_mps(out)
            assert bool(torch.isfinite(v).all()) and float(v.abs().max()) == 0


# A 12 x 6 matrix met while right-canonicalising D (.) (u * u) for an almost constant u
# (Burgers flux, D(0) = 0): its directions span 0.7 .. 1e-300 and Householder QR (geqrf)
# returns nan for it.  Entries as exact hex floats (real, imag).
GEQRF_FAILS = [
    [('-0x1.6a09e667f3bcdp-1', '0x0.0p+0'), ('-0x1.a5e15ba6228fdp-396', '0x1.9d6413dcbf652p-451'), ('-0x1.6a09e667f3bcdp-1', '0x0.0p+0'), ('-0x1.05f5ad99d1bc8p-527', '0x1.d26d498baf8f0p-529'), ('-0x1.314259e759fe0p-922', '0x1.0fc2efc49e373p-923'), ('-0x1.05f5ad99d1bc8p-527', '0x1.d26d498baf8f0p-529')],
    [('0x0.0p+0', '0x0.0p+0'), ('-0x1.1459373291746p-198', '0x0.0p+0'), ('0x1.1459373291748p-198', '-0x1.a4c23f00a1c3ap-342'), ('-0x0.00000001055a8p-1022', '-0x0.00000000a7fa2p-1022'), ('-0x1.8fe9fb04f3ddep-725', '0x1.6407801c43d3dp-726'), ('0x1.8fe9fb04f3de0p-725', '-0x1.6407801c43d3fp-726')],
    [('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x1.2032f29a729ffp-242', '0x0.0p+0'), ('0x1.77e8f9eb2e0c8p-1011', '0x1.e335ced32c434p-1012'), ('0x1.77e8f9eb2e0cap-1009', '0x1.e335ced32c436p-1010'), ('0x1.a110346d6aa83p-769', '-0x1.734bf647cfeedp-770')],
    [('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('-0x1.f4214a50dae0dp-1007', '0x1.a923be772b647p-1009'), ('-0x1.f4214a50dae0ep-1005', '0x1.a923be772b647p-1007'), ('0x0.0000000008160p-1022', '-0x0.0000000029f20p-1022')],
    [('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('-0x0.000000000a106p-1022', '0x0.0000000002238p-1022'), ('0x0.0p+0', '0x0.0p+0')],
    [('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
    [('-0x1.3b28bfd6afa26p-263', '0x1.0be7547350692p-265'), ('-0x1.3b28bfd6afa26p-260', '0x1.0be7547350692p-262'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.73090f433a184p-1022', '0x0.2b8aaa5fb153ap-1022'), ('0x1.cc243d0ce8614p-1021', '0x1.5c5552fd8a9ccp-1022'), ('0x0.0p+0', '0x0.0p+0')],
    [('-0x1.f00a843b745f0p-793', '-0x1.eb57cdc896fb4p-793'), ('-0x1.e1212f2ac569bp-461', '0x1.98fcf88f368a2p-463'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
    [('0x1.64bbb2cdeb0fbp-749', '0x1.615ac14010b1ap-749'), ('0x1.0b8cc61a704bcp-745', '0x1.090410f00c854p-745'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
    [('-0x1.1f43087ef7197p-744', '0x0.0p+0'), ('-0x1.aee48cbe72a63p-741', '-0x1.3d62af0a32914p-796'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
    [('0x0.0p+0', '0x0.0p+0'), ('-0x1.71f26344bf5a5p-797', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
    [('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0'), ('0x0.0p+0', '0x0.0p+0')],
]


def _geqrf_case():
    return torch.tensor([[complex(float.fromhex(a), float.fromhex(b)) for a, b in r]
                         for r in GEQRF_FAILS], dtype=torch.complex128)


def test_qr_does_not_return_nan():
    T = _geqrf_case()
    Q, R = tt.qr(T)
    assert bool(torch.isfinite(Q).all()) and bool(torch.isfinite(R).all())
    assert Q.shape == (12, 6) and R.shape == (6, 6)
    assert torch.allclose(Q.mH @ Q, torch.eye(6, dtype=Q.dtype), atol=1e-12)
    assert float(torch.linalg.norm(Q @ R - T)) <= 1e-14 * float(torch.linalg.norm(T))


def test_qr_fast_path_unchanged():
    T = _rand()[2].reshape(6, 3)
    Q, R = tt.qr(T)
    Q0, R0 = torch.linalg.qr(T)
    assert torch.equal(Q, Q0) and torch.equal(R, R0)


def test_qr_rejects_nan():
    T = torch.ones(4, 3)
    T[1, 1] = float('nan')
    with pytest.raises(ValueError, match='nan/inf'):
        tt.qr(T)
