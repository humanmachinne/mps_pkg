"""
Core MPS / MPO operations: canonicalisation, contraction, compression,
arithmetic, sampling, Toeplitz MPO construction, and finite-difference stencils.
"""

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

def svd_matrix_eps(T: Tensor, eps: float):
    """Truncated SVD keeping singular values with relative weight > eps."""
    U, S, Vh = torch.linalg.svd(T, full_matrices=False)
    bond = (S / S.sum() > eps).sum()
    return U[:, :bond], S[:bond], Vh[:bond]


def svd_matrix_bond(T: Tensor, bond: int):
    """Truncated SVD keeping at most *bond* singular values."""
    U, S, Vh = torch.linalg.svd(T, full_matrices=False)
    return U[:, :bond], S[:bond], Vh[:bond]


# ---------------------------------------------------------------------------
# Vector ↔ MPS conversions
# ---------------------------------------------------------------------------

def psi2mps(psi_vec: Tensor, phys_dims: Tensor, bond_max: int) -> MPS:
    """Decompose a state vector into an MPS via sequential SVDs."""
    mps: MPS = []
    dim = len(phys_dims)
    U, S, Vh = torch.linalg.svd(
        psi_vec.reshape(phys_dims[0], phys_dims[1:].prod()), full_matrices=False
    )
    U = U[:, :bond_max]
    S = S[:bond_max]
    Vh = Vh[:bond_max]
    mps.append(U.reshape(1, phys_dims[0], U.shape[1]))
    psi_cur = (S.reshape(S.shape[0], 1) * Vh).flatten()
    bond_cur = S.shape[0]

    for i in range(1, dim - 1):
        U, S, Vh = torch.linalg.svd(
            psi_cur.reshape(bond_cur * phys_dims[i], phys_dims[i + 1 :].prod()),
            full_matrices=False,
        )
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


def query_mps(mps: MPS, bitstrings: Tensor) -> Tensor:
    """Evaluate an MPS on a batch of bitstrings (log-stable)."""
    T = mps[0][:, bitstrings[0], :]
    norm = torch.linalg.norm(T)
    T = T / norm
    log_norm = torch.log(norm)
    for i in range(1, len(mps)):
        T = torch.einsum('inj,jnk->ink', T, mps[i][:, bitstrings[i], :])
        norm = torch.linalg.norm(T)
        T = T / norm
        log_norm += torch.log(norm)
    T = T.flatten() * torch.exp(log_norm)
    return T


# ---------------------------------------------------------------------------
# Canonical forms
# ---------------------------------------------------------------------------

def left_canonical(mps: MPS) -> Tuple[MPS, Tensor]:
    """Left-canonicalise an MPS.  Returns (mps_canonical, log_norm)."""
    mps_canonical: MPS = []
    T = torch.clone(mps[0])
    norm = torch.linalg.norm(T)
    log_norm = torch.log(norm)
    T = T / norm
    for i in range(len(mps)):
        sh = T.shape
        T = T.reshape(sh[0] * sh[1], sh[2])
        Q, R = torch.linalg.qr(T)
        Q = Q.reshape(sh[0], sh[1], Q.shape[1])
        mps_canonical.append(Q)
        if i != len(mps) - 1:
            T = torch.einsum('kl,lqi->kqi', R, torch.clone(mps[i + 1]))
            norm = torch.linalg.norm(T)
            T = T / norm
            log_norm = log_norm + torch.log(norm)
    mps_canonical[-1] = mps_canonical[-1] * torch.sgn(R.flatten())
    return mps_canonical, log_norm


def right_canonical(mps: MPS) -> Tuple[MPS, Tensor]:
    """Right-canonicalise an MPS.  Returns (mps_canonical, log_norm)."""
    mps_canonical: MPS = []
    T = torch.clone(mps[len(mps) - 1])
    norm = torch.linalg.norm(T)
    log_norm = torch.log(norm)
    T = T / norm
    for i in range(len(mps) - 1, -1, -1):
        sh = T.shape
        T = T.reshape(sh[0], sh[1] * sh[2]).permute(1, 0)
        Q, R = torch.linalg.qr(T)
        Q = Q.permute(1, 0)
        Q = Q.reshape(Q.shape[0], sh[1], sh[2])
        mps_canonical.insert(0, Q)
        if i != 0:
            T = torch.einsum('iql,kl->iqk', torch.clone(mps[i - 1]), R)
            norm = torch.linalg.norm(T)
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
        Q, R = torch.linalg.qr(T)
        Q = Q.reshape(sh[0], sh[1], Q.shape[1])
        U.append(Q)
        T = torch.einsum('kl,lqi->kqi', R, torch.clone(mps[i + 1]))
    Rleft = torch.clone(R)

    V = []
    T = torch.clone(mps[len(mps) - 1])
    for i in range(len(mps) - 1, site - 1, -1):
        sh = T.shape
        T = T.reshape(sh[0], sh[1] * sh[2]).permute(1, 0)
        Q, R = torch.linalg.qr(T)
        Q = Q.permute(1, 0)
        Q = Q.reshape(Q.shape[0], sh[1], sh[2])
        V.insert(0, Q)
        T = torch.einsum('iql,kl->iqk', torch.clone(mps[i - 1]), R)
    Rright = torch.clone(R)

    Usite, Ssite, Vsite = svd_matrix_bond(Rleft @ Rright.t(), bond)
    U[-1] = torch.einsum('inj,jk->ink', U[-1], Usite)
    V[0] = torch.einsum('ij,jnk->ink', Vsite, V[0])
    return U, V, Ssite


def spread_the_norm(mps: MPS, log_norm: Tensor) -> MPS:
    """Distribute a log-norm evenly across all cores."""
    norm = torch.exp(log_norm / len(mps))
    return [T * norm for T in mps]


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------

def mps_compres(mps: MPS, trunc_par, method: str = 'eps') -> MPS:
    """Compress an MPS via right-canonical + left sweep with truncated SVD."""
    if method == 'eps':
        trunc_func = svd_matrix_eps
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
    T = torch.einsum('nj,nl->jl', mps1[0][0], mps2[0][0])
    norm = torch.linalg.norm(T)
    T = T / norm
    log_norm = torch.log(norm)
    for i in range(1, len(mps1)):
        T = torch.einsum('jl,jnk,lnp->kp', T, mps1[i], mps2[i])
        norm = torch.linalg.norm(T)
        T = T / norm
        log_norm = log_norm + torch.log(norm)
    res = torch.exp(log_norm) * torch.sgn(T)
    return res.flatten()


def logZ(mps: MPS) -> Tensor:
    """Log of the squared norm ⟨mps|mps⟩ (log-stable)."""
    T = torch.einsum('nj,nl->jl', torch.conj(mps[0][0]), mps[0][0])
    norm = torch.linalg.norm(T)
    T = T / norm
    log_norm = torch.log(norm)
    for i in range(1, len(mps)):
        T = torch.einsum('jl,jnk,lnp->kp', T, torch.conj(mps[i]), mps[i])
        norm = torch.linalg.norm(T)
        T = T / norm
        log_norm = log_norm + torch.log(norm)
    return log_norm


# ---------------------------------------------------------------------------
# MPS arithmetic
# ---------------------------------------------------------------------------

def mps_sum(mps1: MPS, mps2: MPS, c1: float = 1.0, c2: float = 1.0) -> MPS:
    """Direct-sum of two MPS:  c1·|mps1⟩ + c2·|mps2⟩."""
    dtype = torch.Tensor.type(mps1[0])
    sh1, sh2 = mps1[0].shape, mps2[0].shape
    T = torch.zeros((1, sh1[1], sh1[2] + sh2[2])).type(dtype)
    T[:, :, :sh1[2]] = mps1[0] * c1
    T[:, :, sh1[2]:] = mps2[0] * c2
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

def shift_mpo(dim: int, n) -> MPO:
    """Construct the circulant-shift MPO for shift *n*."""
    if n == 0:
        return [torch.eye(2).reshape(1, 2, 2, 1) for _ in range(dim)]

    bits = 1 - int10tobase_torch(torch.abs(n) - 1, [2] * dim)[:, 0]
    I = torch.eye(2)
    J = torch.tensor([[0.0, 1.0], [0.0, 0.0]])

    R = torch.zeros((2, 1, 2, 2, 2))
    R[0, 0, :, :, 1] = J
    R[1, 0, :, :, 0] = J
    R[1, 0, :, :, 1] = I

    W = torch.zeros((2, 2, 2, 2, 2))
    W[0, 0, :, :, 0] = I
    W[0, 0, :, :, 1] = J.T
    W[0, 1, :, :, 1] = J
    W[1, 0, :, :, 0] = J.T
    W[1, 1, :, :, 0] = J
    W[1, 1, :, :, 1] = I

    V = torch.zeros((2, 2, 2, 2, 1))
    V[0, 0, :, :, 0] = I
    V[1, 0, :, :, 0] = J.T
    V[1, 1, :, :, 0] = J

    mpo = [R[bits[0]]]
    for i in range(1, dim - 1):
        mpo.append(W[bits[i]])
    mpo.append(V[bits[-1]])

    return mpo if n > 0 else mpo_T(mpo)


def toeplitz_mpo(dim: int, coefs: dict) -> MPO:
    """Build a Toeplitz MPO from a dict of {shift: coefficient}."""
    mpo = [torch.zeros((1, 2, 2, 1)) for _ in range(dim)]
    for shift, c in coefs.items():
        mpo_cur = shift_mpo(dim, torch.tensor(shift).reshape(1))
        mpo_cur[0] = mpo_cur[0] * c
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

def envs_Hprod(mps1: MPS, mps2: MPS, mps_rand: MPS) -> Dict[int, Tensor]:
    """Right environments for randomised Hadamard-product compression."""
    W: Dict[int, Tensor] = {}
    dim = len(mps1)
    W[dim - 1] = torch.einsum(
        'in,jn,kn->ijk',
        mps1[dim - 1][:, :, 0],
        mps2[dim - 1][:, :, 0],
        mps_rand[dim - 1][:, :, 0],
    )
    sh = W[dim - 1].shape
    W[dim - 1] = W[dim - 1].reshape(sh[0] * sh[1], sh[2])
    for i in range(dim - 2, 0, -1):
        U, S, Vh = torch.linalg.svd(W[i + 1], full_matrices=False)
        U = U.reshape(mps1[i].shape[2], mps2[i].shape[2], U.shape[1])
        WL = torch.einsum('inj,jks,onk->ions', mps1[i], U, mps2[i])
        WR = torch.einsum('inj,sj->ins', mps_rand[i], Vh)
        WL = WL.reshape(WL.shape[0] * WL.shape[1], WL.shape[2], WL.shape[3])
        W[i] = torch.einsum('s,ins,jns->ij', S, WL, WR)
    return W


def compression_randomized(mps: MPS, envs: Dict[int, Tensor]) -> MPS:
    """Randomised compression of an MPS using pre-computed environments."""
    mps_new = [mps[0]]
    for i in range(len(mps) - 1):
        Z = Vfold(mps_new[i])
        Y = Z @ envs[i + 1]
        Q, _ = torch.linalg.qr(Y)
        M = Q.T @ Z
        mps_new[i] = Q.reshape(Q.shape[0] // 2, 2, Q.shape[1])
        Tnew = M @ Hfold(mps[i + 1])
        sh = Tnew.shape
        mps_new.append(Tnew.reshape(sh[0], 2, sh[1] // 2))
    return mps_new


def compression_prod_randomized(
    mps1: MPS, mps2: MPS, envs: Dict[int, Tensor]
) -> MPS:
    """Randomised compression of a Hadamard product mps1 ⊙ mps2."""
    mps0 = torch.einsum('inj,kno->iknjo', mps1[0], mps2[0])
    sh = mps0.shape
    mps0 = mps0.reshape(sh[0] * sh[1], sh[2], sh[3] * sh[4])
    mps_new = [mps0]
    for i in range(len(mps1) - 1):
        Z = Vfold(mps_new[i])
        Y = Z @ envs[i + 1]
        Q, _ = torch.linalg.qr(Y)
        M = Q.T @ Z
        mps_new[i] = Q.reshape(Q.shape[0] // 2, 2, Q.shape[1])
        M = M.reshape(M.shape[0], mps1[i + 1].shape[0], mps2[i + 1].shape[0])
        Tnew = torch.einsum('inj,gik,knl->gnjl', mps1[i + 1], M, mps2[i + 1])
        sh = Tnew.shape
        mps_new.append(Tnew.reshape(sh[0], sh[1], sh[2] * sh[3]))
    return mps_new


def rand_Hadamard_prod(mps1: MPS, mps2: MPS, bond_final: int) -> MPS:
    """Compressed Hadamard product via randomised sketching."""
    dim = len(mps1)
    mps_rand = rand_mps(dim, 2, bond_final, 1.0)
    envs = envs_Hprod(mps1, mps2, mps_rand)
    return compression_prod_randomized(mps1, mps2, envs)
