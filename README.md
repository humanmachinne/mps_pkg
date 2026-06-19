# MPS

PyTorch-based Matrix Product State / Operator toolkit.

## Submodules

| Module | Description |
|---|---|
| `mps.core` | MPS/MPO construction, arithmetic, canonicalisation, compression, sampling, Toeplitz MPO, finite-difference stencils |
| `mps.dmrg` | DMRG-based solvers for MPO linear systems A\|x⟩ = \|b⟩ (1-site & 2-site sweeps) |
| `mps.tdvp` | TDVP time evolution (Strang & Yoshida-4 splitting, Krylov matrix exponential) |
| `mps.fft`  | Fourier transform directly in MPS/QTT format |

## Installation

```bash
pip install .
```

Or in editable mode:

```bash
pip install -e .
```

## Quick start

```python
import torch
import mps

# Build a random MPS and compress
psi = mps.rand_mps(dim=10, d=2, bond=8)
psi_c = mps.mps_compres(psi, 1e-8)

# Construct a Toeplitz MPO (e.g. 2nd-order Laplacian)
coefs = mps.coefs_D2_central(2)
L = mps.toeplitz_mpo(dim=10, coefs=coefs)

# Apply MPO to MPS
Lpsi = mps.mpo_mps(L, psi_c)

# Solve A|x⟩ = |b⟩ via DMRG sweeps
x = mps.sweep(L, psi_c, x0, eps=1e-6, bond_max=32, Niters=10)

# MPS Fourier transform
psi_k = mps.mps_ft(psi_c, sign=1)

# TDVP time step
psi_t = mps.strang_step(psi_c, H_mpo, dt=0.01)
```

## License

MIT
