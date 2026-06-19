"""
Fast Fourier Transform directly in MPS format.

Implements the butterfly decomposition of the DFT matrix as a
sequence of local two-site MPO operations with controlled bond growth.
"""

import torch
import numpy as np
from copy import deepcopy

from .core import (
    Tensor, MPS,
    mps_compres, spread_the_norm,
)


def mps_ft_multiplication(mps: MPS, bit: int, sign: int = 1) -> MPS:
    """Apply twiddle-factor multiplication for the *bit*-th butterfly stage."""
    dim = len(mps)
    dtype = torch.Tensor.type(mps[0])
    res: MPS = []

    for i in range(dim - bit - 1):
        res.append(mps[i])

    i = dim - bit - 1
    sh = mps[i].shape
    T = torch.zeros((sh[0], sh[1], 2 * sh[2])).type(dtype)
    T[:, 0, : sh[2]] = mps[i][:, 0, :]
    T[:, 1, sh[2] :] = mps[i][:, 1, :]
    res.append(T)

    m = 2 ** (bit + 1)
    alpha = -2j * np.pi / m * sign

    for p in range(bit - 1, 0, -1):
        i = dim - p - 1
        sh = mps[i].shape
        T = torch.zeros((2 * sh[0], sh[1], 2 * sh[2])).type(dtype)
        T[: sh[0], 0, : sh[2]] = mps[i][:, 0, :]
        T[sh[0] :, 0, sh[2] :] = mps[i][:, 0, :]
        T[: sh[0], 1, : sh[2]] = mps[i][:, 1, :]
        T[sh[0] :, 1, sh[2] :] = mps[i][:, 1, :] * np.exp(alpha * 2**p)
        res.append(T)

    # last core
    sh = mps[-1].shape
    T = torch.zeros((2 * sh[0], sh[1], 1)).type(dtype)
    T[: sh[0], 0, :] = mps[-1][:, 0, :]
    T[sh[0] :, 0, :] = mps[-1][:, 0, :]
    T[: sh[0], 1, :] = mps[-1][:, 1, :]
    T[sh[0] :, 1, :] = mps[-1][:, 1, :] * np.exp(alpha)
    res.append(T)

    return res


def mps_ft_step(mps: MPS, bit: int, sign: int = 1) -> MPS:
    """One butterfly step (twiddle + Hadamard) for the *bit*-th stage."""
    if bit != 0:
        mps_res = mps_ft_multiplication(mps, bit, sign)
    else:
        mps_res = [torch.clone(T) for T in mps]

    i = len(mps_res) - bit - 1
    Tbit = torch.clone(mps_res[i])
    mps_res[i][:, 0, :] = Tbit[:, 0, :] + Tbit[:, 1, :]
    mps_res[i][:, 1, :] = Tbit[:, 0, :] - Tbit[:, 1, :]
    return mps_res


def mps_bit_reverse(mps: MPS) -> MPS:
    """Bit-reversal permutation of an MPS (reverse core order + transpose)."""
    res: MPS = []
    for i in range(len(mps) - 1, -1, -1):
        res.append(mps[i].permute(2, 1, 0))
    return res


def mps_ft(mps: MPS, sign: int = 1) -> MPS:
    """
    Full DFT of an MPS.

    Parameters
    ----------
    mps : list of Tensor
        Input MPS with physical dimension 2 (QTT format).
    sign : {1, -1}
        +1 for DFT, -1 for inverse DFT.

    Returns
    -------
    list of Tensor
        The Fourier-transformed MPS (compressed after each stage).
    """
    res = mps_bit_reverse(mps)
    for bit in range(len(mps)):
        res = mps_ft_step(res, bit, sign)
        res = mps_compres(res, 1e-12)
    dtype = res[0].dtype
    log_norm = torch.tensor(-len(mps) / 2.0 * np.log(2.0), dtype=dtype)
    res = spread_the_norm(res, log_norm)
    return res
