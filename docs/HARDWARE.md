# Hardware and performance

## RX 6800M (gfx1031) on ZLUDA

RX 6800M laptop (gfx1031, 12 GB), 20 steps, after the one-time kernel compile. The second and later images of a
session are faster than the first, because ZLUDA loads its cached kernels on the first run.

| Task | AMD HIP SDK 6.4 (what setup installs) |
|---|---|
| SD 1.5, 512×768 | ~16 s |
| SDXL / Pony / Illustrious, 832×1216 | ~90 s (4.2 s/step, peak VRAM 9.7 GB, no spill) |

A faster ROCm runtime ([TheRock](https://github.com/ROCm/TheRock) nightly builds) roughly halves these times
(SD 1.5 7.4 s, SDXL 26.8 s on the same laptop). If a `therock_sdk\bin` folder with its `rocblas.dll` exists next
to `ImageGenApp`, the launcher prefers it. Assembling one is advanced and unsupported, so the HIP SDK path is
the recommended one.

## How each GPU is handled

`backend/rocm_env.py` reads your GPU's architecture from `hipInfo` and picks the right runtime and kernels:
- **gfx1030** (RX 6800 / 6800 XT / 6900 XT / 6950 XT) uses the HIP SDK's own kernels and doesn't get the gfx1031 library.
- **RX 9070 XT (gfx1201), Radeon 780M (gfx1103):** `ImageGenApp\install_rocm.bat` installs AMD's native ROCm 10.1 PyTorch (Python 3.12, no ZLUDA, no HIP SDK) and `launch.bat` then uses it by itself; `--zluda` keeps ZLUDA. On an RX 9070 XT: SDXL 1024×1024 at 20 steps in 3.7 s against ZLUDA's 6.9 s, SD 1.5 512×768 in 0.98 s against 2.45 s. On a 780M, SD 1.5 512×768 takes ~60 s and SDXL 832×1216 at 12 steps about 2 minutes, with 11 GB of shared memory. `ImageGenApp\run_rocm.bat` runs the self-test and smoke test there. Keep the repo folder's path under about 60 characters (`install_rocm.bat` says so when it isn't): the kernels' file names are long. LoRA training works there too: SDXL, 57 pictures, 570 steps in about 10 minutes.
- **Other RDNA 3 / 4** get the HIP SDK runtime under ZLUDA. gfx1201 on HIP SDK 7.1 passes the self-test and smoke test; other cards are less tested.
- **XDNA1 NPU** (Ryzen 7 8700G): detected with the Ryzen AI SDK, but it gives Stable Diffusion's float text encoder nothing, so SmartSplit uses the iGPU unless you pick the NPU yourself.
- Anything else can use `launch.bat --dml` (DirectML).

Reports from other cards are welcome.
