"""
DMRG-based solvers for MPO linear systems  A|x⟩ = |b⟩.
"""

import torch
import numpy as np
from copy import deepcopy
from typing import Optional

from .core import (
    Tensor, MPS, MPO,
    Vfold, Hfold,
    svd_matrix_eps, svd_matrix_bond,
    left_canonical, right_canonical,
    mps_compres, mps_sum, mpo_mps,
    logZ, rand_mps, spread_the_norm,
)


# ---------------------------------------------------------------------------
# Dense iterative solvers (CG, GMRES) used inside local site updates
# ---------------------------------------------------------------------------

def gmres(A, b, x0=None, restart=None, tol=1e-8, maxiter=10):
    """
    GMRES for the local (dense) linear system.

    *A* can be a Tensor or a callable implementing the mat-vec product.
    """
    if callable(A):
        matvec = A
    else:
        matvec = lambda v: A @ v

    n = b.shape[0]
    if x0 is None:
        x = torch.zeros_like(b)
    else:
        x = x0.clone()

    if restart is None:
        restart = n
    if maxiter is None:
        maxiter = 10 * n

    r = b - matvec(x)
    beta = torch.norm(r)
    if beta < tol:
        return x, 0

    V = []
    H = torch.zeros((restart + 1, restart), dtype=b.dtype, device=b.device)
    info = 0

    for iter_outer in range(0, maxiter, restart):
        v = r / beta
        V = [v]
        g = torch.zeros(restart + 1, dtype=b.dtype, device=b.device)
        g[0] = beta

        for j in range(restart):
            w = matvec(V[j])
            for i in range(j + 1):
                h_ij = torch.dot(V[i].conj(), w)
                H[i, j] = h_ij
                w = w - h_ij * V[i]
            h_j1_j = torch.norm(w)
            H[j + 1, j] = h_j1_j
            if h_j1_j.abs() < 1e-14:
                k = j
                break
            else:
                V.append(w / h_j1_j)
                k = j
            y = torch.linalg.lstsq(H[: k + 2, : k + 1], g[: k + 2])[0]
            y = y[: k + 1]
            res_norm = torch.norm(g[: k + 2] - H[: k + 2, : k + 1] @ y)
            if res_norm < tol:
                break

        y = torch.linalg.lstsq(H[: k + 2, : k + 1], g[: k + 2])[0]
        y = y[: k + 1]
        x = x + torch.stack(V[: k + 1], dim=1) @ y
        r = b - matvec(x)
        beta = torch.norm(r)
        if beta < tol:
            return x, 0

    return x, info if beta < tol else iter_outer + k + 1


def conjgrad(A, b, maxiter=10000, x=None):
    """Conjugate gradient for symmetric positive-definite *A*."""
    if x is None:
        x = torch.ones_like(b)
    r = b - A @ x
    p = torch.clone(r)
    rsold = torch.linalg.norm(r)
    for i in range(maxiter):
        Ap = A @ p
        alpha = rsold**2 / (torch.conj(p) @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = torch.linalg.norm(r)
        if rsnew < 1e-8:
            break
        p = r + (rsnew / rsold) ** 2 * p
        rsold = rsnew
    return x


def solve_lin_sys(A, b, method, x0=None):
    """Dispatch to a dense linear solver."""
    if method == 'solve':
        return torch.linalg.solve(A, b)
    elif method == 'lstsq':
        return torch.linalg.lstsq(A, b)[0]
    elif method == 'conjgrad':
        return conjgrad(A, b)
    elif method == 'gmres':
        return gmres(A, b, x0)[0]
    else:
        raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Environment contractions (for real-valued DMRG; see tdvp for Hermitian)
# ---------------------------------------------------------------------------

def left_mpocontract(Tprev, mpo, mps, q):
    return torch.einsum('jlp,pnk,lnmf,jmo->ofk', Tprev, mps[q], mpo[q], mps[q])


def left_mpscontract(Tprev, mps1, mps2, q):
    return torch.einsum('jp,pnk,jnf->fk', Tprev, mps1[q], mps2[q])


def right_mpocontract(Tprev, mpo, mps, q):
    return torch.einsum('knp,fnml,omj,jlp->ofk', mps[q], mpo[q], mps[q], Tprev)


def right_mpscontract(Tprev, mps1, mps2, q):
    return torch.einsum('knp,fnj,jp->fk', mps1[q], mps2[q], Tprev)


def left_mpoenvironments(mpo, mps, dtype=torch.float64, device='cpu'):
    envs = {-1: torch.ones(3 * [1], dtype=dtype).to(device)}
    for i in range(len(mpo)):
        envs[i] = left_mpocontract(envs[i - 1], mpo, mps, i)
    return envs


def left_mpsenvironments(mps1, mps2, dtype=torch.float64):
    envs = {-1: torch.ones(2 * [1], dtype=dtype)}
    for i in range(len(mps1)):
        envs[i] = left_mpscontract(envs[i - 1], mps1, mps2, i)
    return envs


def right_mpoenvironments(mpo, mps, dtype=torch.float64, device='cpu'):
    envs = {len(mpo): torch.ones(3 * [1], dtype=dtype).to(device)}
    for i in range(len(mpo) - 1, 0, -1):
        envs[i] = right_mpocontract(envs[i + 1], mpo, mps, i)
    return envs


def right_mpsenvironments(mps1, mps2, dtype=torch.float64):
    envs = {len(mps1): torch.ones(2 * [1], dtype=dtype)}
    for i in range(len(mps1) - 1, 0, -1):
        envs[i] = right_mpscontract(envs[i + 1], mps1, mps2, i)
    return envs


# ---------------------------------------------------------------------------
# Bond contractions & splitting
# ---------------------------------------------------------------------------

def bond_mpocontract(mpo, q):
    return torch.einsum('inmj,jlkp->inmlkp', mpo[q], mpo[q + 1])


def bond_mpscontract(mps, q):
    return torch.einsum('inj,jlp->inlp', mps[q], torch.conj(mps[q + 1]))


def split_pair_left(Tcur, sh1, sh2, eps, bond_max):
    Tcur = Tcur.reshape(sh1[0] * sh1[1], sh2[1] * sh2[2])
    if max([sh1[0], sh2[2]]) < bond_max:
        U, S, Vh = svd_matrix_eps(Tcur, eps)
    else:
        U, S, Vh = svd_matrix_bond(Tcur, bond_max)
    T1 = U.reshape(sh1[0], sh1[1], U.shape[1])
    T2 = (S.reshape(S.shape[0], 1) * Vh).reshape(U.shape[1], sh2[1], sh2[2])
    return T1, T2


def split_pair_right(Tcur, sh1, sh2, eps, bond_max):
    Tcur = Tcur.reshape(sh1[0] * sh1[1], sh2[1] * sh2[2])
    if max([sh1[0], sh2[2]]) < bond_max:
        U, S, Vh = svd_matrix_eps(Tcur, eps)
    else:
        U, S, Vh = svd_matrix_bond(Tcur, bond_max)
    T2 = Vh.reshape(Vh.shape[0], sh2[1], sh2[2])
    T1 = (U * S.reshape(1, S.shape[0])).reshape(sh1[0], sh1[1], U.shape[1])
    return T1, T2


def contract_pair(mps, q):
    return torch.einsum(
        'inj,jmk->inmk', torch.conj(mps[q]), torch.conj(mps[q + 1])
    ).flatten()


# ---------------------------------------------------------------------------
# Two-site DMRG sweeps (bond-pair updates)
# ---------------------------------------------------------------------------

def left_sweep(mpo, mps_b, mps_sol, eps, bond_max, method='solve'):
    Aleft = torch.ones(1, dtype=mps_sol[0].dtype).reshape(3 * [1])
    bleft = torch.ones(1, dtype=mps_sol[0].dtype).reshape(2 * [1])
    Aright = right_mpoenvironments(mpo, mps_sol, dtype=mps_sol[0].dtype)
    bright = right_mpsenvironments(mps_b, mps_sol, dtype=mps_sol[0].dtype)
    mps_final = deepcopy(mps_sol)
    for i in range(1, len(mpo)):
        Tmpo = bond_mpocontract(mpo, i - 1)
        Tmps = bond_mpscontract(mps_b, i - 1)
        A = torch.einsum('ijl,jnmskp,opf ->lnsf imko', Aleft, Tmpo, Aright[i + 1])
        dim_loc = int(np.sqrt(np.array(A.shape).prod()))
        A = A.reshape(dim_loc, dim_loc)
        b = torch.einsum('li,inso,fo -> lnsf', bleft, Tmps, bright[i + 1])
        b = b.flatten()
        A, b = torch.conj(A), torch.conj(b)
        Tcur = torch.conj(solve_lin_sys(A, b, method))
        sh1, sh2 = mps_final[i - 1].shape, mps_final[i].shape
        mps_final[i - 1], mps_final[i] = split_pair_left(Tcur, sh1, sh2, eps, bond_max)
        Aleft = left_mpocontract(Aleft, mpo, mps_final, i - 1)
        bleft = left_mpscontract(bleft, mps_b, mps_final, i - 1)
    return mps_final


def right_sweep(mpo, mps_b, mps_sol, eps, bond_max, method='solve'):
    Aright = torch.ones(1, dtype=mps_sol[0].dtype).reshape(3 * [1])
    bright = torch.ones(1, dtype=mps_sol[0].dtype).reshape(2 * [1])
    Aleft = left_mpoenvironments(mpo, mps_sol, dtype=mps_sol[0].dtype)
    bleft = left_mpsenvironments(mps_b, mps_sol, dtype=mps_sol[0].dtype)
    mps_final = deepcopy(mps_sol)
    for i in range(len(mpo) - 1, 0, -1):
        Tmpo = bond_mpocontract(mpo, i - 1)
        Tmps = bond_mpscontract(mps_b, i - 1)
        A = torch.einsum('ijl,jnmskp,opf ->lnsf imko', Aleft[i - 2], Tmpo, Aright)
        dim_loc = int(np.sqrt(np.array(A.shape).prod()))
        A = A.reshape(dim_loc, dim_loc)
        b = torch.einsum('li,inso,fo -> lnsf', bleft[i - 2], Tmps, bright)
        b = b.flatten()
        A, b = torch.conj(A), torch.conj(b)
        Tcur = torch.conj(solve_lin_sys(A, b, method))
        sh1, sh2 = mps_final[i - 1].shape, mps_final[i].shape
        mps_final[i - 1], mps_final[i] = split_pair_right(Tcur, sh1, sh2, eps, bond_max)
        Aright = right_mpocontract(Aright, mpo, mps_final, i)
        bright = right_mpscontract(bright, mps_b, mps_final, i)
    return mps_final


def sweep(mpo, mps_b, mps_sol, eps, bond_max, Niters):
    """Run *Niters* left-right sweep pairs."""
    mps_final, log_norm = right_canonical(mps_sol)
    mps_final = spread_the_norm(mps_final, log_norm)
    for _ in range(Niters):
        mps_final = left_sweep(mpo, mps_b, mps_final, eps, bond_max)
        mps_final = right_sweep(mpo, mps_b, mps_final, eps, bond_max)
    return mps_final


# ---------------------------------------------------------------------------
# Noise injection (for escaping local minima)
# ---------------------------------------------------------------------------

def add_noise(mps, bond_noise, amplitude, canonical_form):
    mps_noise = rand_mps(len(mps), bond_noise, 2, 1.0)
    if canonical_form == 'right':
        mps_noise, _ = right_canonical(mps_noise)
    elif canonical_form == 'left':
        mps_noise, _ = left_canonical(mps_noise)
    else:
        raise ValueError(f"Unknown canonical form: {canonical_form}")
    mps_noise = spread_the_norm(mps_noise, torch.log(torch.tensor(amplitude)))
    return mps_sum(mps, mps_noise)


# ---------------------------------------------------------------------------
# Single-site DMRG
# ---------------------------------------------------------------------------

def site_update(mpo, mpsb, mps_final, i, Aleft, Aright, bleft, bright, method='solve'):
    A = torch.einsum('ijl,jnmp,opf ->lnf imo', Aleft, mpo[i], Aright)
    dim_loc = int(np.sqrt(np.array(A.shape).prod()))
    A = A.reshape(dim_loc, dim_loc)
    b = torch.einsum('li,ino,fo -> lnf', bleft, mpsb[i], bright)
    b = b.flatten()
    A, b = torch.conj(A), torch.conj(b)
    Tcur = torch.conj(solve_lin_sys(A, b, method))
    mps_final[i] = Tcur.reshape(mps_final[i].shape)


def DMRG_1site(mpo, mps_b, mps_sol, Nsweeps, eps, method='solve', verbose=True):
    """Single-site DMRG for MPO linear systems."""
    dtype = mps_sol[0].dtype
    device_str = mps_sol[0].device

    mps_final = deepcopy(mps_sol)
    mps_final, _ = right_canonical(mps_final)

    for iteration in range(Nsweeps):
        # --- left sweep ---
        Aright = right_mpoenvironments(mpo, mps_final, dtype=dtype)
        bright = right_mpsenvironments(mps_b, mps_final, dtype=dtype)
        Aleft_cur = torch.ones(1, dtype=dtype).reshape(3 * [1])
        bleft_cur = torch.ones(1, dtype=dtype).reshape(2 * [1])
        for i in range(len(mpo)):
            site_update(mpo, mps_b, mps_final, i, Aleft_cur, Aright[i + 1], bleft_cur, bright[i + 1], method)
            Q, _ = torch.linalg.qr(Vfold(mps_final[i]))
            mps_final[i] = Q.reshape(Q.shape[0] // 2, 2, Q.shape[1])
            Aleft_cur = left_mpocontract(Aleft_cur, mpo, mps_final, i)
            bleft_cur = left_mpscontract(bleft_cur, mps_b, mps_final, i)
        mps_final = add_noise(mps_final, 2, eps * 100, 'left')
        mps_final = mps_compres(mps_final, eps)
        mps_final, _ = left_canonical(mps_final)
        if verbose:
            print('left sweep', lognorm_residual(mpo, mps_b, mps_final))

        # --- right sweep ---
        Aleft = left_mpoenvironments(mpo, mps_final, dtype=dtype)
        bleft = left_mpsenvironments(mps_b, mps_final, dtype=dtype)
        Aright_cur = torch.ones(1, dtype=dtype).reshape(3 * [1])
        bright_cur = torch.ones(1, dtype=dtype).reshape(2 * [1])
        for i in range(len(mpo) - 1, -1, -1):
            site_update(mpo, mps_b, mps_final, i, Aleft[i - 1], Aright_cur, bleft[i - 1], bright_cur, method)
            Q, R = torch.linalg.qr(Hfold(mps_final[i]).t())
            Q = Q.t()
            mps_final[i] = Q.reshape(Q.shape[0], 2, Q.shape[1] // 2)
            Aright_cur = right_mpocontract(Aright_cur, mpo, mps_final, i)
            bright_cur = right_mpscontract(bright_cur, mps_b, mps_final, i)
        mps_final = add_noise(mps_final, 2, eps * 100, 'right')
        mps_final = mps_compres(mps_final, eps)
        mps_final, _ = right_canonical(mps_final)
        if verbose:
            print('right sweep', lognorm_residual(mpo, mps_b, mps_final))
            print()

    return mps_final


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------

def lognorm_residual(mpo, mpsb, mps_sol):
    """Log-norm of the residual  ||A x - b||."""
    delta = mps_sum(mpo_mps(mpo, mps_sol), mpsb, 1, -1)
    return logZ(delta)


def lognorm_l2dif(mps1, mps2):
    """Log-norm of ||mps1 - mps2||."""
    delta = mps_sum(mps1, mps2)
    return logZ(delta)
