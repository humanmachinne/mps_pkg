"""
Core MPS / MPO operations: canonicalisation, contraction, compression,
arithmetic, sampling, Toeplitz MPO construction, and finite-difference stencils.
"""

import math

import torch
import numpy as np
from typing import List, Tuple, Dict, Optional

Tensor = torch.Tensor
MPS = List[Tensor]   # list of 3-index cores [left, phys, right]
MPO = List[Tensor]   # list of 4-index cores [left, phys_out, phys_in, right]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def int10tobase_torch(num: Tensor, dims: list) -> Tensor:
    """Convert base-10 integers to mixed-radix representation."""
    Ndigits = len(dims)
    c = num
    max_digit = Ndigits - 1
    res = torch.zeros((max_digit + 1, num.shape[0]), dtype=torch.int32)
    i = max_digit
    j = 0
    dims_inv = np.array(dims)[::-1]
    while torch.sum(c) != 0:
        base = dims_inv[j]
        res[i, :] = torch.remainder(c, base)
        c = (c / base).type(torch.int32)
        i -= 1
        j += 1
    return res


def change_type(tensors: MPS, dtype) -> MPS:
    """Cast every core to *dtype*."""
    return [T.type(dtype) for T in tensors]


def tensor_conj(tensors: MPS) -> MPS:
    """Element-wise conjugate of every core."""
    return [torch.conj(T) for T in tensors]


def hc(T: Tensor) -> Tensor:
    """Hermitian conjugate (conjugate transpose)."""
    return torch.conj(T.t())


# ---------------------------------------------------------------------------
# Reshaping helpers
# ---------------------------------------------------------------------------

def Vfold(T: Tensor) -> Tensor:
    """Reshape a 3-index core (l, d, r) → (l·d, r)."""
    sh = T.shape
    return T.reshape(sh[0] * sh[1], sh[2])


def Hfold(T: Tensor) -> Tensor:
    """Reshape a 3-index core (l, d, r) → (l, d·r)."""
    sh = T.shape
    return T.reshape(sh[0], sh[1] * sh[2])


# ---------------------------------------------------------------------------
# SVD truncation
# ---------------------------------------------------------------------------

def eps_rank(S: Tensor, eps: float) -> int:
    """Smallest rank k with  ||S[k:]||_2 <= eps * ||S||_2  (at least 1).

    For singular values S of a matrix T this is the smallest k with
    ||T - T_k||_F <= eps * ||T||_F (Eckart-Young)."""
    s2 = S.abs() ** 2
    tail = torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0])   # tail[k] = sum_{i>=k} s_i^2
    if tail.numel() == 0 or tail[0] == 0:
        return 1
    return max(int((tail > (eps ** 2) * tail[0]).sum()), 1)


def svd(T: Tensor):
    """Thin SVD  T = U diag(S) Vh  that does not give up when LAPACK does.

    torch.linalg.svd uses the divide-and-conquer driver (gesdd) on CPU, which sometimes
    reports "failed to converge" on matrices that are valid but badly scaled: subnormal
    entries (|x| < 2.2e-308, e.g. decayed spectral tails, products of tiny sketch
    factors), a huge dynamic range, or many (near-)zero singular values (rank-deficient
    sketches).  The fast path is unchanged; only on failure:
      1. rescale to max|T| = 1 and flush entries below the smallest normal number to 0
         (< 1e-308 relative: no change at double precision), retry gesdd;
      2. QR-precondition: T = Q R (on the taller side), SVD of the small triangular R;
      3. QR-iteration SVD (gesvd): torch driver on CUDA, scipy on CPU (if installed);
      4. last resort: add a seeded perturbation of relative size 1e-15 ||T||_F (below the
         rounding error of any truncation) and retry.
    A matrix with nan/inf entries raises ValueError: it has no SVD, the bug is upstream."""
    try:
        return torch.linalg.svd(T, full_matrices=False)
    except torch.linalg.LinAlgError as err:
        first = err
    return _svd_fallback(T, first)


def _svd_fallback(T: Tensor, first: Exception):
    if not bool(torch.isfinite(T).all()):
        raise ValueError(f'SVD of a {tuple(T.shape)} matrix with nan/inf entries: '
                         'the input was already broken before the SVD') from first
    m, n = T.shape
    k = min(m, n)
    rdtype = T.real.dtype if T.is_complex() else T.dtype
    scale = T.abs().max()
    if scale == 0:                                   # zero matrix: S = 0, any orthonormal U, Vh
        eye = torch.eye(max(m, n), dtype=T.dtype, device=T.device)
        return eye[:m, :k], torch.zeros(k, dtype=rdtype, device=T.device), eye[:k, :n]
    X = T / scale
    X = torch.where(X.abs() < torch.finfo(rdtype).tiny, torch.zeros_like(X), X)

    def scaled(U, S, Vh):
        return U, S * scale, Vh

    try:                                             # 1. rescaled, subnormals flushed
        return scaled(*torch.linalg.svd(X, full_matrices=False))
    except torch.linalg.LinAlgError:
        pass
    try:                                             # 2. QR-preconditioned
        if m >= n:
            Q, R = torch.linalg.qr(X)
            Ur, S, Vh = torch.linalg.svd(R, full_matrices=False)
            return scaled(Q @ Ur, S, Vh)
        Q, R = torch.linalg.qr(X.mH)                 # X = R^H Q^H
        Ur, S, Vh = torch.linalg.svd(R.mH, full_matrices=False)
        return scaled(Ur, S, Vh @ Q.mH)
    except torch.linalg.LinAlgError:
        pass
    try:                                             # 3. gesvd (QR iteration)
        if X.is_cuda:
            return scaled(*torch.linalg.svd(X, full_matrices=False, driver='gesvd'))
        import scipy.linalg
        U, S, Vh = scipy.linalg.svd(X.detach().numpy(), full_matrices=False,
                                    lapack_driver='gesvd', check_finite=False)
        return scaled(torch.from_numpy(U).to(T.dtype), torch.from_numpy(S).to(rdtype),
                      torch.from_numpy(Vh).to(T.dtype))
    except (ImportError, torch.linalg.LinAlgError, np.linalg.LinAlgError, ValueError):
        pass
    g = torch.Generator(device=X.device).manual_seed(0)   # 4. tiny deterministic perturbation
    P = torch.randn(X.shape, generator=g, dtype=rdtype, device=X.device).to(X.dtype)
    X = X + P * (1e-15 * torch.linalg.norm(X) / torch.linalg.norm(P))
    try:
        return scaled(*torch.linalg.svd(X, full_matrices=False))
    except torch.linalg.LinAlgError:
        raise first


def qr(T: Tensor):
    """Reduced QR  T = Q R  (Q with orthonormal columns) that does not return nan.

    Householder QR (geqrf) can turn a finite matrix into nan when some of its directions
    are near the bottom of the double range relative to the others (seen at ~1e-250:
    a cancellation such as D (.) (u * u) with D(0) = 0 and u almost constant, canonicalised
    core by core).  The fast path is unchanged; if its output is not finite, the SVD
    T = U S Vh (with svd's own fallbacks) gives Q = U and R = S Vh instead: same shapes,
    same product, Q orthonormal, but R is not triangular (every caller here uses R only
    as a gauge).  A matrix with nan/inf entries raises ValueError, as in svd."""
    Q, R = torch.linalg.qr(T)
    if bool(torch.isfinite(Q).all()) and bool(torch.isfinite(R).all()):
        return Q, R
    if not bool(torch.isfinite(T).all()):
        raise ValueError(f'QR of a {tuple(T.shape)} matrix with nan/inf entries: '
                         'the input was already broken before the QR')
    U, S, Vh = svd(T)
    return U, S.to(Vh.dtype).reshape(-1, 1) * Vh


def svd_matrix_eps(T: Tensor, eps: float):
    """Truncated SVD with relative Frobenius tolerance:
    keeps the smallest rank k such that ||T - U S Vh||_F <= eps * ||T||_F."""
    U, S, Vh = svd(T)
    bond = eps_rank(S, eps)
    return U[:, :bond], S[:bond], Vh[:bond]


def svd_matrix_bond(T: Tensor, bond: int):
    """Truncated SVD keeping at most *bond* singular values."""
    U, S, Vh = svd(T)
    return U[:, :bond], S[:bond], Vh[:bond]


# ---------------------------------------------------------------------------
# Vector ↔ MPS conversions
# ---------------------------------------------------------------------------

def psi2mps(psi_vec: Tensor, phys_dims: Tensor, bond_max: int) -> MPS:
    """Decompose a state vector into an MPS via sequential SVDs."""
    mps: MPS = []
    dim = len(phys_dims)
    U, S, Vh = svd(psi_vec.reshape(phys_dims[0], phys_dims[1:].prod()))
    U = U[:, :bond_max]
    S = S[:bond_max]
    Vh = Vh[:bond_max]
    mps.append(U.reshape(1, phys_dims[0], U.shape[1]))
    psi_cur = (S.reshape(S.shape[0], 1) * Vh).flatten()
    bond_cur = S.shape[0]

    for i in range(1, dim - 1):
        U, S, Vh = svd(psi_cur.reshape(bond_cur * phys_dims[i], phys_dims[i + 1 :].prod()))
        U = U[:, :bond_max]
        S = S[:bond_max]
        Vh = Vh[:bond_max]
        U = U.reshape(U.shape[0] // phys_dims[i], phys_dims[i], U.shape[1])
        mps.append(U)
        psi_cur = (S.reshape(S.shape[0], 1) * Vh).flatten()
        bond_cur = S.shape[0]

    mps.append(
        psi_cur.reshape(psi_cur.shape[0] // phys_dims[-1], phys_dims[-1], 1)
    )
    return mps


def unfold_mps(mps: MPS) -> Tensor:
    """Contract an MPS into a full state vector."""
    vec = torch.clone(mps[0])
    for i in range(1, len(mps)):
        vec = torch.einsum('inj,jmk->inmk', vec, mps[i])
        sh = vec.shape
        vec = vec.reshape(sh[0], sh[1] * sh[2], sh[3])
    return vec.flatten()


def _normalized(T: Tensor) -> Tuple[Tensor, Tensor]:
    """(T / ||T||, log ||T||) for the log-stable sweeps.  A zero T stays zero with log -inf
    (dividing gave nan): the contraction it belongs to is exactly zero."""
    norm = torch.linalg.norm(T)
    return (T / norm if norm != 0 else T), torch.log(norm)


def _zero_canonical(mps: MPS) -> Tuple[MPS, Tensor]:
    """Canonical form of the zero vector: exp(-inf) times a product state.  The cores are
    unit vectors e_0 of bond 1, so they are left- and right-orthonormal at once and every
    later SVD of them is well defined."""
    cores = []
    for T in mps:
        Z = torch.zeros(1, T.shape[1], 1, dtype=T.dtype, device=T.device)
        Z[0, 0, 0] = 1
        cores.append(Z)
    rdtype = mps[0].real.dtype if mps[0].is_complex() else mps[0].dtype
    return cores, torch.full((), -math.inf, dtype=rdtype, device=mps[0].device)


def query_mps(mps: MPS, bitstrings: Tensor) -> Tensor:
    """Evaluate an MPS on a batch of bitstrings (log-stable)."""
    T, log_norm = _normalized(mps[0][:, bitstrings[0], :])
    for i in range(1, len(mps)):
        T, ln = _normalized(torch.einsum('inj,jnk->ink', T, mps[i][:, bitstrings[i], :]))
        log_norm = log_norm + ln
    T = T.flatten() * torch.exp(log_norm)
    return T


# ---------------------------------------------------------------------------
# Canonical forms
# ---------------------------------------------------------------------------

def left_canonical(mps: MPS) -> Tuple[MPS, Tensor]:
    """Left-canonicalise an MPS.  Returns (mps_canonical, log_norm).
    A zero MPS gives log_norm = -inf and unit-vector cores of bond 1."""
    mps_canonical: MPS = []
    T = torch.clone(mps[0])
    norm = torch.linalg.norm(T)
    if norm == 0:
        return _zero_canonical(mps)
    log_norm = torch.log(norm)
    T = T / norm
    for i in range(len(mps)):
        sh = T.shape
        T = T.reshape(sh[0] * sh[1], sh[2])
        Q, R = qr(T)
        Q = Q.reshape(sh[0], sh[1], Q.shape[1])
        mps_canonical.append(Q)
        if i != len(mps) - 1:
            T = torch.einsum('kl,lqi->kqi', R, torch.clone(mps[i + 1]))
            norm = torch.linalg.norm(T)
            if norm == 0:                        # the whole vector is zero
                return _zero_canonical(mps)
            T = T / norm
            log_norm = log_norm + torch.log(norm)
    mps_canonical[-1] = mps_canonical[-1] * torch.sgn(R.flatten())
    return mps_canonical, log_norm


def right_canonical(mps: MPS) -> Tuple[MPS, Tensor]:
    """Right-canonicalise an MPS.  Returns (mps_canonical, log_norm).
    A zero MPS gives log_norm = -inf and unit-vector cores of bond 1."""
    mps_canonical: MPS = []
    T = torch.clone(mps[len(mps) - 1])
    norm = torch.linalg.norm(T)
    if norm == 0:
        return _zero_canonical(mps)
    log_norm = torch.log(norm)
    T = T / norm
    for i in range(len(mps) - 1, -1, -1):
        sh = T.shape
        T = T.reshape(sh[0], sh[1] * sh[2]).permute(1, 0)
        Q, R = qr(T)
        Q = Q.permute(1, 0)
        Q = Q.reshape(Q.shape[0], sh[1], sh[2])
        mps_canonical.insert(0, Q)
        if i != 0:
            T = torch.einsum('iql,kl->iqk', torch.clone(mps[i - 1]), R)
            norm = torch.linalg.norm(T)
            if norm == 0:                        # the whole vector is zero
                return _zero_canonical(mps)
            T = T / norm
            log_norm = log_norm + torch.log(norm)
    mps_canonical[0] = mps_canonical[0] * torch.sgn(R.flatten())
    return mps_canonical, log_norm


def mixed_canonical(mps: MPS, site: int, bond: int):
    """Mixed-canonical form centred on *site*.  Returns (U_list, V_list, S_site)."""
    U = []
    T = torch.clone(mps[0])
    for i in range(site):
        sh = T.shape
        T = T.reshape(sh[0] * sh[1], sh[2])
        Q, R = qr(T)
        Q = Q.reshape(sh[0], sh[1], Q.shape[1])
        U.append(Q)
        T = torch.einsum('kl,lqi->kqi', R, torch.clone(mps[i + 1]))
    Rleft = torch.clone(R)

    V = []
    T = torch.clone(mps[len(mps) - 1])
    for i in range(len(mps) - 1, site - 1, -1):
        sh = T.shape
        T = T.reshape(sh[0], sh[1] * sh[2]).permute(1, 0)
        Q, R = qr(T)
        Q = Q.permute(1, 0)
        Q = Q.reshape(Q.shape[0], sh[1], sh[2])
        V.insert(0, Q)
        T = torch.einsum('iql,kl->iqk', torch.clone(mps[i - 1]), R)
    Rright = torch.clone(R)

    Usite, Ssite, Vsite = svd_matrix_bond(Rleft @ Rright.t(), bond)
    U[-1] = torch.einsum('inj,jk->ink', U[-1], Usite)
    V[0] = torch.einsum('ij,jnk->ink', Vsite, V[0])
    return U, V, Ssite


def spread_the_norm(mps: MPS, log_norm) -> MPS:
    """Multiply by exp(log_norm), spread evenly: every core gets exp(log_norm / n).
    Use it for factors given by their logarithm (they may not exist as a float, e.g. e^-1000);
    use mps_scale for a plain number (exact)."""
    norm = torch.exp(torch.as_tensor(log_norm, dtype=torch.float64) / len(mps))
    return [T * norm.to(T.real.dtype if T.is_complex() else T.dtype) for T in mps]


def _ldexp(c, k: int):
    """c * 2**k without rounding (python numbers or tensors)."""
    if isinstance(c, Tensor):
        return torch.ldexp(c, torch.tensor(k, device=c.device))
    if isinstance(c, complex):
        return complex(math.ldexp(c.real, k), math.ldexp(c.imag, k))
    return math.ldexp(c, k)


def mps_scale(mps: MPS, c) -> MPS:
    """c * mps with |c| spread evenly over the cores (works for MPO core lists too).

    Putting c on one core leaves a factor like 1e-300 or 1e+300 in a single core: entries
    under/overflow, and the unbalanced cores make later products, contractions and SVDs
    lose precision.  Here c = c0 * 2**e with |c0| in [0.5, 1) (frexp); the first core takes
    c0 and 2**e is split into integer powers of two e_1 + ... + e_n = e with |e_i - e/n| < 1,
    one per core.  Multiplying by a power of two is exact in floating point, so the result
    has the same single rounding as c * T_0 (exact constants stay exact) and every core
    carries at most a factor 2**ceil(e/n).
    c = 1 returns the cores unchanged; c = 0 gives a zero first core; nan/inf go to the
    first core.  c may be a python number or a one-element tensor (autograd is kept)."""
    n = len(mps)
    if not isinstance(c, Tensor) and c == 1:
        return list(mps)
    dtype = torch.result_type(mps[0], c)                  # e.g. real cores, complex c: all complex
    mps = [T if T.dtype == dtype else T.to(dtype) for T in mps]
    mag = float(c.detach().abs()) if isinstance(c, Tensor) else abs(c)
    if mag == 0 or not math.isfinite(mag) or n == 1:
        return [mps[0] * c] + list(mps[1:])
    e = math.frexp(mag)[1]
    q, r = divmod(e, n)                                   # e = q n + r, 0 <= r < n
    exps = [q + 1 if i >= n - r else q for i in range(n)]
    out = [mps[0] * _ldexp(c, exps[0] - e)]               # c0 * 2**e_1, one rounding
    out += [T * math.ldexp(1.0, k) if k else T for T, k in zip(mps[1:], exps[1:])]
    return out


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------

def mps_compres(mps: MPS, trunc_par, method: str = 'eps') -> MPS:
    """Compress an MPS via right-canonical + left sweep with truncated SVD (TT-SVD rounding).

    method='eps' : trunc_par is the *relative* tolerance of the whole MPS,
                   ||mps - result|| <= trunc_par * ||mps||  (Frobenius / L2 of the full vector).
                   Each of the L-1 bonds is truncated with trunc_par / sqrt(L-1)
                   (Oseledets, SISC 2011, Thm. 2.2; exact because the sweep is in canonical form).
    method='bond': trunc_par is the maximal bond dimension.
    A zero MPS gives zero cores of bond 1.
    """
    if method == 'eps':
        eps_bond = trunc_par / max(len(mps) - 1, 1) ** 0.5
        trunc_func = lambda T, _: svd_matrix_eps(T, eps_bond)  # noqa: E731
    elif method == 'bond':
        trunc_func = svd_matrix_bond
    else:
        raise ValueError(f'Unknown truncation method: {method}')

    mps_right, log_norm = right_canonical(mps)
    norm = torch.exp(log_norm / len(mps))
    mps_canon: MPS = []
    T = mps_right[0]
    for i in range(len(mps) - 1):
        d = mps_right[i].shape[1]
        sh = T.shape
        T = T.reshape(sh[0] * sh[1], sh[2])
        U, S, Vh = trunc_func(T, trunc_par)
        gauge = S.reshape(S.shape[0], 1) * Vh
        mps_canon.append(U.reshape(U.shape[0] // d, d, U.shape[1]) * norm)
        T = torch.einsum('ij,jnk->ink', gauge, mps_right[i + 1])
    mps_canon.append(T * norm)
    return mps_canon


# ---------------------------------------------------------------------------
# MPS inner products & norms
# ---------------------------------------------------------------------------

def mps_mps(mps1: MPS, mps2: MPS) -> Tensor:
    """Inner product ⟨mps1 | mps2⟩ (log-stable)."""
    T, log_norm = _normalized(torch.einsum('nj,nl->jl', mps1[0][0], mps2[0][0]))
    for i in range(1, len(mps1)):
        T, ln = _normalized(torch.einsum('jl,jnk,lnp->kp', T, mps1[i], mps2[i]))
        log_norm = log_norm + ln
    res = torch.exp(log_norm) * torch.sgn(T)
    return res.flatten()


def logZ(mps: MPS) -> Tensor:
    """Log of the squared norm ⟨mps|mps⟩ (log-stable); -inf for a zero MPS."""
    T, log_norm = _normalized(torch.einsum('nj,nl->jl', torch.conj(mps[0][0]), mps[0][0]))
    for i in range(1, len(mps)):
        T, ln = _normalized(torch.einsum('jl,jnk,lnp->kp', T, torch.conj(mps[i]), mps[i]))
        log_norm = log_norm + ln
    return log_norm


# ---------------------------------------------------------------------------
# MPS arithmetic
# ---------------------------------------------------------------------------

def mps_sum(mps1: MPS, mps2: MPS, c1: float = 1.0, c2: float = 1.0) -> MPS:
    """Direct-sum of two MPS:  c1·|mps1⟩ + c2·|mps2⟩  (c1, c2 spread over the cores, mps_scale)."""
    mps1, mps2 = mps_scale(mps1, c1), mps_scale(mps2, c2)
    dtype = torch.Tensor.type(mps1[0])
    sh1, sh2 = mps1[0].shape, mps2[0].shape
    T = torch.zeros((1, sh1[1], sh1[2] + sh2[2])).type(dtype)
    T[:, :, :sh1[2]] = mps1[0]
    T[:, :, sh1[2]:] = mps2[0]
    mps = [T]
    for i in range(1, len(mps1) - 1):
        sh1, sh2 = mps1[i].shape, mps2[i].shape
        T = torch.zeros((sh1[0] + sh2[0], sh1[1], sh1[2] + sh2[2])).type(dtype)
        T[:sh1[0], :, :sh1[2]] = mps1[i]
        T[sh1[0]:, :, sh1[2]:] = mps2[i]
        mps.append(T)
    sh1, sh2 = mps1[-1].shape, mps2[-1].shape
    T = torch.zeros((sh1[0] + sh2[0], sh1[1], 1)).type(dtype)
    T[:sh1[0], :, :] = mps1[-1]
    T[sh1[0]:, :, :] = mps2[-1]
    mps.append(T)
    return mps


def mps_prod(mps1: MPS, mps2: MPS) -> MPS:
    """Hadamard (element-wise) product of two MPS."""
    res: MPS = []
    for i in range(len(mps1)):
        T = torch.einsum('inj,knp->iknjp', mps1[i], mps2[i])
        sh = T.shape
        res.append(T.reshape(sh[0] * sh[1], sh[2], sh[3] * sh[4]))
    return res


# ---------------------------------------------------------------------------
# MPO ↔ MPS conversions & MPO operations
# ---------------------------------------------------------------------------

def mpo2mps(mpo: MPO) -> MPS:
    """Flatten MPO cores into MPS cores by merging physical indices."""
    mps: MPS = []
    for T in mpo:
        sh = T.shape
        mps.append(T.reshape(sh[0], sh[1] * sh[2], sh[3]))
    return mps


def mps2mpo(mps: MPS) -> MPO:
    """Unflatten MPS cores into MPO cores (assuming square physical dims)."""
    mpo: MPO = []
    for T in mps:
        sh = T.shape
        n = int(np.sqrt(sh[1]))
        mpo.append(T.reshape(sh[0], n, n, sh[2]))
    return mpo


def diag_mpo(mps: MPS) -> MPO:
    """Embed an MPS as a diagonal MPO."""
    mpo: MPO = []
    for T in mps:
        sh = T.shape
        Tcur = torch.zeros((sh[0], sh[1], sh[1], sh[2]))
        inds = tuple(torch.arange(sh[1]))
        Tcur[:, inds, inds, :] = T
        mpo.append(Tcur)
    return mpo


def mpo_T(mpo: MPO) -> MPO:
    """Transpose an MPO (swap physical indices)."""
    return [T.permute(0, 2, 1, 3) for T in mpo]


def mpo_mpo(mpo1: MPO, mpo2: MPO) -> MPO:
    """Compose two MPOs: result = mpo1 @ mpo2."""
    res: MPO = []
    for T1, T2 in zip(mpo1, mpo2):
        T = torch.einsum('inmj,lmkp->ilnkjp', T1, T2)
        sh = T.shape
        res.append(T.reshape(sh[0] * sh[1], sh[2], sh[3], sh[4] * sh[5]))
    return res


def mpo_mps(mpo: MPO, mps: MPS) -> MPS:
    """Apply an MPO to an MPS: result = MPO @ MPS."""
    T = torch.einsum('inmj,iml->injl', mpo[0], mps[0])
    sh = T.shape
    T = T.reshape(sh[0], sh[1], sh[2] * sh[3])
    res = [T]
    for i in range(1, len(mps) - 1):
        T = torch.einsum('inmj,kml->iknjl', mpo[i], mps[i])
        sh = T.shape
        res.append(T.reshape(sh[0] * sh[1], sh[2], sh[3] * sh[4]))
    T = torch.einsum('jnmi,lmi->jlni', mpo[-1], mps[-1])
    sh = T.shape
    res.append(T.reshape(sh[0] * sh[1], sh[2], sh[3]))
    return res


def mpo_sum(mpo1: MPO, mpo2: MPO, c1: float = 1.0, c2: float = 1.0) -> MPO:
    """Direct-sum of two MPOs."""
    return mps2mpo(mps_sum(mpo2mps(mpo1), mpo2mps(mpo2), c1, c2))


def mpo_compres(mpo: MPO, trunc_par, method: str = 'eps') -> MPO:
    """Compress an MPO via MPS compression."""
    return mps2mpo(mps_compres(mpo2mps(mpo), trunc_par, method))


def unfold_mpo(mpo: MPO) -> Tensor:
    """Contract an MPO into a full matrix."""
    dims = []
    for T in mpo:
        dims.append(T.shape[1])
        dims.append(T.shape[2])
    dim = len(dims) // 2
    vec = unfold_mps(mpo2mps(mpo)).reshape(dims)
    axes = tuple(np.arange(0, 2 * dim, 2)) + tuple(np.arange(1, 2 * dim, 2))
    return vec.permute(axes)


# ---------------------------------------------------------------------------
# Random MPS & construction helpers
# ---------------------------------------------------------------------------

def rand_mps(dim: int, d: int, bond: int, std: float = 1.0) -> MPS:
    """Generate a random MPS with physical dimension *d* and compress."""
    mps = [std * torch.randn(1, d, bond)]
    for _ in range(1, dim - 1):
        mps.append(std * torch.randn(bond, d, bond))
    mps.append(std * torch.randn(bond, d, 1))
    return mps_compres(mps, 1e-6)


def zero_mps(dim: int, dtype=None) -> MPS:
    """All-zero MPS."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    return [torch.zeros((1, 2, 1), dtype=dtype) for _ in range(dim)]


def int2mps(dims: list, num: int) -> MPS:
    """MPS encoding a single computational-basis state."""
    bits = int10tobase_torch(torch.tensor(num).reshape(1, 1), dims)[:, 0]
    mps: MPS = []
    for i in range(len(bits)):
        T = torch.zeros((1, dims[i], 1))
        T[0, bits[i], 0] = 1.0
        mps.append(T)
    return mps


# ---------------------------------------------------------------------------
# Toeplitz / shift MPO
# ---------------------------------------------------------------------------

def shift_mpo(dim: int, n, periodic: bool = True, dtype=None) -> MPO:
    """Shift MPO S_n on N = 2**dim sites (MSB-first binary index):

        (S_n v)[j] = v[(j + n) mod N]                    periodic=True  (circulant, default)
        (S_n v)[j] = v[j + n] if 0 <= j + n < N else 0   periodic=False (Toeplitz, zero fill)

    Bond 2: a binary adder of the constant n mod N, the carry runs from the last
    (least significant) site to the first.  Core q, bit b_q of n mod N:
        W[c_out, j, i, c_in] = 1  iff  j + b_q + c_in = i + 2 c_out.
    The final carry is summed over (periodic: overflow wraps) or fixed so that no
    overflow / underflow happens (non-periodic).  *n* may be an int or a 1-element tensor.
    """
    dtype = dtype or torch.get_default_dtype()
    n = int(n)
    N = 2 ** dim
    m, t = n % N, n // N                      # n = m + N t,  0 <= m < N
    cores: MPO = []
    for q in range(dim):
        b = (m >> (dim - 1 - q)) & 1
        W = torch.zeros((2, 2, 2, 2), dtype=dtype)
        for c_in in (0, 1):
            for j in (0, 1):
                s = j + b + c_in
                W[s // 2, j, s % 2, c_in] = 1
        cores.append(W)
    if periodic:
        cores[0] = cores[0].sum(0, keepdim=True)
    else:
        c = -t                                # i = j + m - N c_out must equal j + n
        cores[0] = cores[0][c:c + 1] if c in (0, 1) else torch.zeros_like(cores[0][:1])
    cores[-1] = cores[-1][..., :1]            # no carry into the least significant bit
    return cores


def toeplitz_mpo(dim: int, coefs: dict, periodic: bool = False) -> MPO:
    """Build a Toeplitz MPO  sum_s c_s S_s  from a dict {shift s: coefficient c_s}.
    periodic=False (default): zero boundary (banded Toeplitz matrix);
    periodic=True: circulant matrix (periodic boundary)."""
    mpo = [torch.zeros((1, 2, 2, 1)) for _ in range(dim)]
    for shift, c in coefs.items():
        mpo_cur = shift_mpo(dim, shift, periodic=periodic)
        mpo_cur = mps_scale(mpo_cur, c)        # e.g. 1/h**2 = 2**40: spread over the cores
        mpo = mpo_sum(mpo, mpo_cur)
        mpo = mps2mpo(mps_compres(mpo2mps(mpo), 1e-10))
    return mpo


# ---------------------------------------------------------------------------
# Finite-difference stencil coefficients
# ---------------------------------------------------------------------------

def coefs_D1_backward(order: int) -> dict:
    """Backward finite-difference stencil for 1st derivative."""
    stencils = {
        1: {0: 1, -1: -1},
        2: {0: 1.5, -1: -2, -2: 0.5},
        3: {0: 11 / 6, -1: -3, -2: 1.5, -3: -1 / 3},
        4: {0: 25 / 12, -1: -4, -2: 3, -3: -4 / 3, -4: 0.25},
        5: {0: 137 / 60, -1: -5, -2: 5, -3: -10 / 3, -4: 5 / 4, -5: -1 / 5},
        6: {0: 49 / 20, -1: -6, -2: 7.5, -3: -20 / 3, -4: 15 / 4, -5: -6 / 5, -6: 1 / 6},
    }
    if order not in stencils:
        raise ValueError(f"Unsupported order {order}")
    return stencils[order]


def coefs_D2_central(order: int) -> dict:
    """Central finite-difference stencil for 2nd derivative."""
    stencils = {
        2: {-1: 1, 0: -2, 1: 1},
        4: {-2: -1 / 12, -1: 4 / 3, 0: -5 / 2, 1: 4 / 3, 2: -1 / 12},
        6: {-3: 1 / 90, -2: -3 / 20, -1: 3 / 2, 0: -49 / 18, 1: 3 / 2, 2: -3 / 20, 3: 1 / 90},
    }
    if order not in stencils:
        raise ValueError(f"Unsupported order {order}")
    return stencils[order]


# ---------------------------------------------------------------------------
# Index reordering (stacked ↔ sequential)
# ---------------------------------------------------------------------------

def stacked2seq(psi: Tensor) -> Tensor:
    """Reorder indices from stacked to sequential layout."""
    dim = int(np.log2(len(psi.flatten()))) // 2
    psi = psi.flatten().reshape(2 * dim * [2])
    axes = np.concatenate(
        (np.arange(dim), np.arange(dim, 2 * dim))
    ).reshape(2, dim).T.flatten()
    return psi.permute(tuple(axes))


def seq2stacked(psi: Tensor) -> Tensor:
    """Reorder indices from sequential to stacked layout."""
    dim = int(np.log2(len(psi.flatten()))) // 2
    psi = psi.flatten().reshape(2 * dim * [2])
    axes = np.concatenate((np.arange(0, 2 * dim, 2), np.arange(1, 2 * dim, 2)))
    return psi.permute(tuple(axes))


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def marginal_probs(mps: MPS, Tprev: Tensor, i: int) -> Tensor:
    """Marginal probabilities at site *i* given contraction so far."""
    Tcur = torch.einsum('si,inj->snj', Tprev, mps[i])
    return (Tcur**2).sum(2)


def sampling_from_mps(mps: MPS, Nsamples: int) -> Tensor:
    """Draw *Nsamples* bit-string samples from an MPS Born distribution."""
    mps, log_norm = right_canonical(mps)
    p0 = (mps[0][0] ** 2).sum(1)
    if p0[1] > 1:
        p0[1] = 1.0
    dist = torch.distributions.Bernoulli(p0[1])
    bitstrings = dist.sample((Nsamples,)).type(torch.int32)
    Tprev = mps[0][0, bitstrings, :]
    probs_prev = (Tprev**2).sum(1)
    bitstrings = bitstrings.reshape(1, Nsamples)

    for i in range(1, len(mps) - 1):
        probs_cur = marginal_probs(mps, Tprev, i)
        probs_cond = probs_cur / probs_prev.reshape(Nsamples, 1)
        probs_cond[probs_cond[:, 1] > 1] = 1.0
        dist = torch.distributions.Bernoulli(probs_cond[:, 1])
        bitstrings_cur = dist.sample((1,)).type(torch.int32)
        Tprev = torch.einsum(
            'ni,inj->nj', Tprev, mps[i][:, bitstrings_cur[0], :]
        )
        probs_prev = (Tprev**2).sum(1)
        bitstrings = torch.cat((bitstrings, bitstrings_cur), axis=0)

    ampls = torch.einsum('ni,iq->nq', Tprev, mps[-1][:, :, 0])
    probs_cur = ampls**2
    probs_cond = probs_cur / probs_prev.reshape(Nsamples, 1)
    probs_cond[probs_cond[:, 1] > 1] = 1.0
    dist = torch.distributions.Bernoulli(probs_cond[:, 1])
    bitstrings_cur = dist.sample((1,)).type(torch.int32)
    bitstrings = torch.cat((bitstrings, bitstrings_cur), axis=0)
    spread_the_norm(mps, log_norm)
    return bitstrings


# ---------------------------------------------------------------------------
# Randomised compression (Hadamard product)
# ---------------------------------------------------------------------------
#
# Randomize-then-orthogonalize (Al Daas, Ballard, Cazeaux, Hallman, Miedlar, Pasha,
# Reid, Saibaba, SISC 2023) applied to the *implicit* product X = mps1 (.) mps2:
# X has bond r1 r2, so forming and rounding it costs O(L d (r1 r2)^3).  With a target
# bond chi we draw a Gaussian MPS R of bond ell = chi + p, contract right environments
# <X_{i:}, R_{i:}> core by core (cost O(L d r^3 ell)), and sweep left to right with QR
# (Z_i = M_{i-1} X_i, Q = qr(Z_i W_{i+1}), M_i = Q^H Z_i), never forming X.

def rand_sketch_mps(phys_dims, bond: int, dtype=None, generator=None) -> MPS:
    """Gaussian MPS with bond *bond*, cores scaled by 1/sqrt(d * r_left) (no compression)."""
    dtype = dtype or torch.get_default_dtype()
    L = len(phys_dims)
    cores: MPS = []
    for i, d in enumerate(phys_dims):
        rl = 1 if i == 0 else bond
        rr = 1 if i == L - 1 else bond
        T = torch.randn(rl, int(d), rr, dtype=torch.float64, generator=generator) / (int(d) * rl) ** 0.5
        cores.append(T.to(dtype))
    return cores


def envs_Hprod(mps1: MPS, mps2: MPS, mps_rand: MPS) -> Dict[int, Tensor]:
    """Right environments W[i] = <(mps1 (.) mps2)[i:], mps_rand[i:]>, i = L-1 .. 1,
    as matrices of shape (r1_{i-1} * r2_{i-1}, ell_{i-1}); each is normalised (scale is
    irrelevant for range finding).  Contracted core by core: O(d r^3 ell) per site."""
    W: Dict[int, Tensor] = {}
    L = len(mps1)
    Wi = torch.ones((1, 1, 1), dtype=mps1[0].dtype)
    for i in range(L - 1, 0, -1):
        T1 = torch.einsum('anx,xyf->anyf', mps1[i], Wi)               # (r1, d, r2', ell')
        T2 = torch.einsum('cny,anyf->acnf', mps2[i], T1)              # (r1, r2, d, ell')
        Wi = torch.einsum('acnf,enf->ace', T2, torch.conj(mps_rand[i]))
        Wi, _ = _normalized(Wi)                                       # zero product: stays zero
        W[i] = Wi.reshape(Wi.shape[0] * Wi.shape[1], Wi.shape[2])
    return W


def compression_randomized(mps: MPS, envs: Dict[int, Tensor]) -> MPS:
    """Randomised compression of an MPS, given right environments envs[i] of shape
    (bond of mps to the left of site i, ell).  Left-orthogonal result with bond ell."""
    out: MPS = []
    T = mps[0]
    for i in range(len(mps) - 1):
        g, d = T.shape[0], T.shape[1]
        Z = T.reshape(g * d, T.shape[2])
        Q, _ = qr(Z @ envs[i + 1])
        out.append(Q.reshape(g, d, Q.shape[1]))
        T = torch.einsum('gr,rnk->gnk', Q.mH @ Z, mps[i + 1])
    out.append(T)
    return out


def compression_prod_randomized(
    mps1: MPS, mps2: MPS, envs: Dict[int, Tensor]
) -> MPS:
    """Randomised compression of the Hadamard product mps1 (.) mps2 (never formed)."""
    L = len(mps1)
    out: MPS = []
    M = None
    for i in range(L):
        if M is None:
            Z = torch.einsum('anx,cny->acnxy', mps1[0], mps2[0])
            Z = Z.reshape(1, Z.shape[2], Z.shape[3], Z.shape[4])      # (1, d, r1', r2')
        else:
            S1 = torch.einsum('gac,anx->gcnx', M, mps1[i])            # (g, r2, d, r1')
            Z = torch.einsum('gcnx,cny->gnxy', S1, mps2[i])           # (g, d, r1', r2')
        g, d = Z.shape[0], Z.shape[1]
        Zm = Z.reshape(g * d, -1)
        if i == L - 1:
            out.append(Zm.reshape(g, d, 1))
            break
        Q, _ = qr(Zm @ envs[i + 1])
        out.append(Q.reshape(g, d, Q.shape[1]))
        M = (Q.mH @ Zm).reshape(Q.shape[1], Z.shape[2], Z.shape[3])
    return out


def rand_Hadamard_prod(mps1: MPS, mps2: MPS, bond_final: int, oversample: int = 8,
                       eps: Optional[float] = None, generator=None) -> MPS:
    """Compressed Hadamard (element-wise) product mps1 (.) mps2 with known final bond.

    Sketch with bond ell = bond_final + oversample (randomize-then-orthogonalize), then
    a deterministic SVD rounding of the sketch: to bond_final, or to relative tolerance
    *eps* if given.  oversample=0 and eps=None return the raw sketch (bond bond_final).
    Real or complex cores, any physical dimensions.
    Cost O(L d r^3 ell + L ell^3) instead of O(L d r^6) for mps_prod + mps_compres.
    """
    dtype = torch.promote_types(mps1[0].dtype, mps2[0].dtype)
    mps1 = [T.to(dtype) for T in mps1]
    mps2 = [T.to(dtype) for T in mps2]
    ell = bond_final + oversample
    mps_rand = rand_sketch_mps([T.shape[1] for T in mps1], ell, dtype, generator)
    envs = envs_Hprod(mps1, mps2, mps_rand)
    res = compression_prod_randomized(mps1, mps2, envs)
    if eps is not None:
        return mps_compres(res, eps)
    if oversample > 0:
        return mps_compres(res, bond_final, 'bond')
    return res
