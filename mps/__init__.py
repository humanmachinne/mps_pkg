"""
MPS — Matrix Product State / Operator toolkit (PyTorch backend).

Submodules
----------
core : MPS/MPO construction, arithmetic, canonicalisation, compression, sampling
dmrg : DMRG-based solvers for MPO linear systems
tdvp : Time-dependent variational principle integrators
fft  : Fourier transform in MPS (QTT) format
"""

__version__ = "0.1.0"

# Core MPS/MPO operations (most-used, exposed at top level)
from .core import (
    # conversions
    psi2mps, unfold_mps, query_mps, mpo2mps, mps2mpo, unfold_mpo,
    int2mps, int10tobase_torch,
    # canonical forms
    left_canonical, right_canonical, mixed_canonical, spread_the_norm,
    # compression
    mps_compres, mpo_compres, svd, qr, svd_matrix_eps, svd_matrix_bond, eps_rank,
    # inner products / norms
    mps_mps, logZ,
    # arithmetic
    mps_sum, mps_scale, mps_prod, mpo_sum, mpo_mpo, mpo_mps, mpo_T, diag_mpo,
    # construction
    rand_mps, zero_mps, shift_mpo, toeplitz_mpo,
    # finite-difference stencils
    coefs_D1_backward, coefs_D2_central,
    # sampling
    sampling_from_mps,
    # index reordering
    stacked2seq, seq2stacked,
    # randomised compression
    rand_Hadamard_prod, rand_sketch_mps,
    # helpers
    Vfold, Hfold, change_type, tensor_conj, hc,
)

# DMRG linear-system solver
from .dmrg import (
    sweep, DMRG_1site,
    lognorm_residual, lognorm_l2dif,
)

# TDVP time evolution
from .tdvp import (
    strang_step, yoshida4_step,
    expmv_krylov, arnoldi,
)

# MPS-FFT
from .fft import mps_ft
