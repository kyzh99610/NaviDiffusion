# How it works

## The problems on gfx1031, and the fixes

If you own a gfx1031 card and tried Stable Diffusion on Windows, you've probably hit one of these:

| Problem | Cause | What this project does |
|---|---|---|
| `hipErrorFileNotFound` / "Cannot read TensileLibrary…gfx1031" / instant crash on the first matrix multiply | AMD's **HIP SDK for Windows ships no rocBLAS kernels for gfx1031** (gfx1030 only) | Downloads community-built gfx1031 rocBLAS kernels ([likelovewant/ROCmLibs](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU), release v0.6.2.4) and points rocBLAS at them via `ROCBLAS_TENSILE_LIBPATH` — **only** when the GPU really is gfx1031 |
| `CUBLAS_STATUS_NOT_SUPPORTED` in every `Linear` layer | hipBLASLt has no gfx103x kernels | Sets `DISABLE_ADDMM_CUDA_LT=1` |
| Black images, NaN latents, garbage VAE output | MIOpen convolutions return wrong results under ZLUDA on gfx1031 | Disables cuDNN/MIOpen; PyTorch's own convolutions (via rocBLAS) are correct and faster |
| `HSA_OVERRIDE_GFX_VERSION=10.3.0` "fix" from Linux guides | Does nothing on Windows (verified) | Not used |
| DirectML works but is slow and memory-hungry | — | Uses [ZLUDA v6](https://github.com/vosen/ZLUDA): the regular CUDA build of PyTorch runs on the AMD GPU through HIP |
| "Is it working or broken?" | — | `selftest_zluda.py` compares GPU results with the CPU for every operation SD uses |

Every workaround was switched off in turn and checked with that self-test, so each one is known to be needed.
The notes are in [engineering log](ENGINEERING-LOG.md#gfx1031-audit-2026-09-27--each-workaround-toggled-against-the-extended-self-test).

## Two backends

| | Native ROCm | ZLUDA |
|---|---|---|
| PyTorch | 2.14, AMD's own Windows build | 2.4.1, the regular CUDA 11.8 build |
| Runs on the GPU through | ROCm 10.1 packages from pip | [ZLUDA v6](https://github.com/vosen/ZLUDA) and AMD's HIP SDK |
| Attention | flash attention | math attention |
| Convolutions | MIOpen | PyTorch's own, through rocBLAS |

`launch.bat` asks `hipInfo` which GPU you have and picks the backend. Everything above PyTorch is the same code and the same package versions.
