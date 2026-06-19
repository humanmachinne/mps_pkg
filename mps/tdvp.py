"""
Time-Dependent Variational Principle (TDVP) integration for MPS.

Uses Lie-Trotter / Strang / Yoshida-4 splitting with exact or Krylov
matrix exponentials for the local effective Hamiltonians.

Note: the environment contractions here use ⟨ψ| (conjugate) on the bra side,
which differs from the non-Hermitian DMRG contractions in ``mps.dmrg``.
"""

import torch
from copy import deepcopy

from .core import (
    Tensor, MPS, MPO,
    right_canonical, spread_the_norm,
)


# ---------------------------------------------------------------------------
# Arnoldi / Krylov matrix exponential
# ---------------------------------------------------------------------------

def arnoldi(A: Tensor, v: Tensor, m: int):
    """
    Arnoldi iteration with modified Gram-Schmidt.

    Returns (V_m, H_m, beta) where V_m is the Krylov basis and
    H_m the projected (square) Hessenberg matrix.
    """
    n = v.numel()
    V = torch.zeros((n, m + 1), dtype=v.dtype, device=v.device)
    H = torch.zeros((m + 1, m), dtype=v.dtype, device=v.device)

    beta = torch.linalg.norm(v)
    if beta == 0:
        raise ValueError("Zero input vector")
    V[:, 0] = v / beta

    steps = 0
    for j in range(m):
        w = A @ V[:, j]
        for i in range(j + 1):
            H[i, j] = torch.dot(V[:, i].conj(), w)
            w -= H[i, j] * V[:, i]
        H[j + 1, j] = torch.linalg.norm(w)
        if H[j + 1, j].abs() < 1e-15:
            steps = j + 1
            break
        V[:, j + 1] = w / H[j + 1, j]
        steps = j + 1

    Vm = V[:, :steps]
    Hm = H[:steps, :steps]
    return Vm, Hm, beta


def expmv_krylov(A: Tensor, v: Tensor, h: float, m: int = 10) -> Tensor:
    """Compute exp(h·A) v via *m*-step Arnoldi Krylov."""
    Vm, Hm, beta = arnoldi(A, v, m)
    expHm = torch.linalg.matrix_exp(h * Hm)
    e1 = torch.zeros((Hm.shape[0],), dtype=v.dtype)
    e1[0] = beta
    return Vm @ (expHm @ e1)


# ---------------------------------------------------------------------------
# Hermitian environment contractions (with conjugate on bra)
# ---------------------------------------------------------------------------

def _left_mpocontract(Tprev, mpo, mps, q):
    return torch.einsum(
        'jlp,pnk,lnmf,jmo->ofk', Tprev, mps[q], mpo[q], torch.conj(mps[q])
    )


def _right_mpocontract(Tprev, mpo, mps, q):
    return torch.einsum(
        'knp,fnml,omj,jlp->ofk', mps[q], mpo[q], torch.conj(mps[q]), Tprev
    )


def _left_mpoenvironments(mpo, mps, dtype, device='cpu'):
    envs = {-1: torch.ones(3 * [1], dtype=dtype).to(device)}
    for i in range(len(mpo)):
        envs[i] = _left_mpocontract(envs[i - 1], mpo, mps, i)
    return envs


def _right_mpoenvironments(mpo, mps, dtype, device='cpu'):
    envs = {len(mpo): torch.ones(3 * [1], dtype=dtype).to(device)}
    for i in range(len(mpo) - 1, 0, -1):
        envs[i] = _right_mpocontract(envs[i + 1], mpo, mps, i)
    return envs


# ---------------------------------------------------------------------------
# Effective Hamiltonians
# ---------------------------------------------------------------------------

def Heff(Tleft, Tmpo, Tright):
    """Build the effective Hamiltonian for a single site."""
    return torch.einsum('ipo,pmln,jnk-> ilj omk', Tleft, Tmpo, Tright)


def HRL(Heff_tensor, Q):
    """Left-reduced effective Hamiltonian (after QR on site tensor)."""
    return torch.einsum(
        'imj olk, imf, olp -> fj pk', Heff_tensor, torch.conj(Q), Q
    )


def HRR(Heff_tensor, Q):
    """Right-reduced effective Hamiltonian (after QR on site tensor)."""
    return torch.einsum(
        'imj olk, fmj, plk-> if op', Heff_tensor, torch.conj(Q), Q
    )


# ---------------------------------------------------------------------------
# TDVP sweeps
# ---------------------------------------------------------------------------

def forward_sweep(mps, mpo, dt, Aright):
    """Forward (left-to-right) TDVP half-sweep."""
    dtype = mps[0].dtype
    mps_cur = deepcopy(mps)
    Aleft = {}
    Aleft[-1] = torch.ones(1, dtype=dtype).reshape(3 * [1])

    for i in range(len(mps_cur)):
        Hcur = Heff(Aleft[i - 1], mpo[i], Aright[i + 1])
        dimH = mps_cur[i].flatten().shape[0]
        Tcur = torch.linalg.matrix_exp(
            1j * Hcur.reshape(dimH, dimH) * dt
        ) @ mps_cur[i].flatten()
        Tcur = Tcur.reshape(mps_cur[i].shape)

        if i != len(mps_cur) - 1:
            sh = Tcur.shape
            Q, R = torch.linalg.qr(Tcur.reshape(sh[0] * sh[1], sh[2]))
            shR = R.shape
            mps_cur[i] = Q.reshape(sh).clone()
            HRcur = HRL(Hcur, mps_cur[i])
            dimH = R.flatten().shape[0]
            R = torch.linalg.matrix_exp(
                -1j * HRcur.reshape(dimH, dimH) * dt
            ) @ R.flatten()
            mps_cur[i + 1] = torch.einsum(
                'ij,jnk->ink', R.reshape(shR), mps_cur[i + 1]
            )
        else:
            mps_cur[i] = Tcur.clone()

        Aleft[i] = _left_mpocontract(Aleft[i - 1], mpo, mps_cur, i)

    return mps_cur, Aleft


def backward_sweep(mps, mpo, dt, Aleft):
    """Backward (right-to-left) TDVP half-sweep."""
    dtype = mps[0].dtype
    mps_cur = deepcopy(mps)
    Aright = {}
    Aright[len(mps)] = torch.ones(1, dtype=dtype).reshape(3 * [1])

    for i in range(len(mps) - 1, -1, -1):
        Hcur = Heff(Aleft[i - 1], mpo[i], Aright[i + 1])
        dimH = mps_cur[i].flatten().shape[0]
        Tcur = torch.linalg.matrix_exp(
            1j * Hcur.reshape(dimH, dimH) * dt
        ) @ mps_cur[i].flatten()
        Tcur = Tcur.reshape(mps_cur[i].shape)

        if i != 0:
            sh = Tcur.shape
            Q, R = torch.linalg.qr(
                torch.conj(Tcur).reshape(sh[0], sh[1] * sh[2]).T
            )
            shR = R.T.shape
            mps_cur[i] = torch.conj(Q).T.reshape(
                Q.shape[1], sh[1], sh[2]
            ).clone()
            HRcur = HRR(Hcur, mps_cur[i])
            dimH = R.flatten().shape[0]
            R = torch.linalg.matrix_exp(
                -1j * HRcur.reshape(dimH, dimH) * dt
            ) @ torch.conj(R).T.flatten()
            mps_cur[i - 1] = torch.einsum(
                'inj,jk->ink', mps_cur[i - 1], R.reshape(shR)
            )
        else:
            mps_cur[i] = Tcur.clone()

        Aright[i] = _right_mpocontract(Aright[i + 1], mpo, mps_cur, i)

    return mps_cur, Aright


# ---------------------------------------------------------------------------
# Composition integrators
# ---------------------------------------------------------------------------

def strang_step(mps: MPS, mpo: MPO, dt: float) -> MPS:
    """Strang (2nd-order) TDVP time step of size *dt*."""
    dtype = mps[0].dtype
    mps_cur, log_norm = right_canonical(mps)
    mps_cur[0] *= torch.exp(log_norm)
    Aright = _right_mpoenvironments(mpo, mps_cur, dtype=dtype)
    mps_cur, Aleft = forward_sweep(mps_cur, mpo, dt / 4.0, Aright)
    mps_cur, Aright = backward_sweep(mps_cur, mpo, dt / 2.0, Aleft)
    mps_cur, Aleft = forward_sweep(mps_cur, mpo, dt / 4.0, Aright)
    return mps_cur


def yoshida4_step(mps: MPS, mpo: MPO, h: float) -> MPS:
    """Yoshida 4th-order symmetric composition of Strang steps."""
    mps_cur = deepcopy(mps)
    g1 = 1.0 / (2.0 - 2.0 ** (1 / 3))
    g2 = -(2.0 ** (1 / 3)) / (2.0 - 2.0 ** (1 / 3))
    mps_cur = strang_step(mps_cur, mpo, g1 * h)
    mps_cur = strang_step(mps_cur, mpo, g2 * h)
    mps_cur = strang_step(mps_cur, mpo, g1 * h)
    return mps_cur
