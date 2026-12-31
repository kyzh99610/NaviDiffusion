<p align="center">
  <img src="docs/assets/header.svg" alt="NaviDiffusion: Stable Diffusion on AMD Radeon, on plain Windows" width="100%">
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">中文</a></p>

<p align="center">
  <a href="https://github.com/kyzh99610/NaviDiffusion/actions/workflows/tests.yml"><img src="https://github.com/kyzh99610/NaviDiffusion/actions/workflows/tests.yml/badge.svg" alt="Test status"></a>
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4" alt="Windows 10 and 11">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-ROCm%20%7C%20ZLUDA-EE4C2C" alt="PyTorch on ROCm or ZLUDA">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#will-it-run-on-my-card">Supported cards</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#what-you-get">Features</a> ·
  <a href="#documentation">Docs</a>
</p>

Run Stable Diffusion 1.5, SDXL, Pony and Illustrious models on your own Radeon card, on normal Windows. One script installs everything into one folder, and you work in your browser, in English or 中文.

It started with the **RX 6700 XT family**, which AMD's Windows tools leave out, and it now also runs on AMD's native ROCm PyTorch on the **RX 9070 XT**. Until December 2026 it was called ImageGen Studio.

<p align="center"><img src="docs/assets/screenshot.png" alt="The Generate tab: model on the left, prompt in the middle, a finished lighthouse picture on the right" width="100%"></p>

<table>
<tr>
<td width="33%"><img src="docs/assets/sample-lake.jpg" alt="Sample: a cabin by a mountain lake under a starry sky"></td>
<td width="33%"><img src="docs/assets/sample-cabin.jpg" alt="Sample: a snowy cabin with a boat and autumn leaves"></td>
<td width="33%"><img src="docs/assets/sample-lighthouse.jpg" alt="Sample: a lighthouse on a rocky coast at sunset"></td>
</tr>
</table>
<p align="center"><sub>Made in the app on an RX 9070 XT: two with SDXL (3.4 s each), one with SD 1.5 (0.9 s).</sub></p>

## Will it run on my card?

| Card | How it runs | Status |
|---|---|---|
| **RX 9070 XT** (gfx1201) | Native ROCm | ✅ Tested, fastest |
| **Radeon 780M** iGPU (gfx1103) | Native ROCm | ✅ Tested, slow but works |
| **RX 6700 / 6700 XT / 6750 XT / 6750 GRE / 6700M / 6800M / 6850M XT** (gfx1031) | ZLUDA | ✅ Tested on an RX 6800M |
| RX 6800 / 6800 XT / 6900 XT / 6950 XT (gfx1030) | ZLUDA | 🟡 Should work, reports welcome |
| Other RX 7000 / 9000 | ZLUDA | 🟡 Less tested, reports welcome |
| Any other DirectX 12 GPU | DirectML | 🟠 Works, slower |

## Quick start

<table>
<tr><th width="50%">RX 9070 XT or 780M</th><th width="50%">RX 6000 series and others</th></tr>
<tr valign="top"><td>

1. Install Python 3.12:
   ```powershell
   winget install Python.Python.3.12
   ```
2. [Download the ZIP](https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip) and extract it to a short path, such as `C:\ImageGen`
3. Run `ImageGenApp\install_rocm.bat`
4. Run `ImageGenApp\launch.bat`

</td><td>

1. Install [AMD HIP SDK **6.4**](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) (free)
2. [Download the ZIP](https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip) and extract it, for example to `C:\ImageGen`
3. Run `installer\setup.bat`
4. Run `ImageGenApp\launch.bat`

</td></tr>
</table>

Your browser opens at `http://127.0.0.1:7860`. No model yet? The **Civitai Hub** tab finds and downloads them.

> [!NOTE]
> The first picture is slow, once. The GPU kernels are compiled for your card: up to 15 minutes on ZLUDA, about a minute per picture size on native ROCm. After that, pictures take seconds.

Step by step, with every launch option: [docs/INSTALL.md](docs/INSTALL.md). To update later, run `installer\update.bat`; what changed is in the [changelog](CHANGELOG.md).

## Speed

<p align="center"><img src="docs/assets/speed.svg" alt="Seconds per picture on an RX 9070 XT: SD 1.5 takes 0.9 s on native ROCm and 2.4 s on ZLUDA, SDXL 3.4 s and 10.4 s" width="820"></p>

Measured in the app on December 30, 2026, once the kernels were compiled. SDXL peaks at about 8.3 GB of VRAM on both.

On an RX 6800M laptop (12 GB, ZLUDA with HIP SDK 6.4), SD 1.5 takes about 16 s and SDXL at 832 × 1216 about 90 s. More numbers: [docs/HARDWARE.md](docs/HARDWARE.md)

## What you get

| | |
|---|---|
| 🪄 **Quick picture** | Pick a model, say what to draw, press one button. Tested settings do the rest. |
| 🎨 **Full control** | txt2img, img2img, inpainting, hires fix, 14 samplers, pose and composition control, X/Y grids, three LoRA slots with LyCORIS |
| ✨ **Detail passes** | Faces, hands and eyes are found and redrawn at full resolution |
| 🔁 **Repeatable** | Every PNG stores its settings, compatible with A1111. Drop one in and everything comes back. |
| 🎓 **LoRA training** | SD 1.5 and SDXL, on the same card |
| 🔍 **Finishing** | Real-ESRGAN upscaling, tiled detail pass, watermark removal, one file or a whole folder |
| 🌐 **Models** | Search and download from Civitai inside the app |
| 🧪 **It tells you what's wrong** | A GPU self-test compares your card with the CPU, operation by operation. A VRAM estimate warns you before a picture spills into slow system memory. |

Everything runs on your PC. The app sends no telemetry, and its page loads nothing from other servers. The full list is in [docs/FEATURES.md](docs/FEATURES.md).

## Why not just use …?

| You may have hit | What happens here |
|---|---|
| `Cannot read TensileLibrary … gfx1031`, `hipErrorFileNotFound` | AMD's Windows HIP SDK has no kernels for gfx1031. Setup adds community-built ones, only for these cards. |
| Black or garbled pictures through ZLUDA | The convolution library returns wrong results on gfx1031. The app uses PyTorch's own instead. |
| DirectML is slow and runs out of memory | ZLUDA or native ROCm uses the card through AMD's compute stack instead. |
| Guides that start with "install Linux" | Not needed. No WSL either. |

Each workaround was switched off in turn to prove it is needed: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md)

## Documentation

- [Installation, launch options, desktop window, updating](docs/INSTALL.md)
- [Hardware and performance](docs/HARDWARE.md)
- [Every tab explained](ImageGenApp/README.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [How it works](docs/HOW-IT-WORKS.md) and the [engineering log](docs/ENGINEERING-LOG.md), with the measurements behind the settings

## Contributing

Results from cards that aren't marked as tested help the most: run `ImageGenApp\report.bat`, which tests the GPU and collects the versions without your name or folders, and paste the result into a [card report](https://github.com/kyzh99610/NaviDiffusion/issues/new?template=card_report.yml).

For code, run the test suite before a pull request. It needs no GPU and takes about 90 seconds:

```bat
python-3.12\python.exe ImageGenApp\run_tests_parallel.py
```

On native ROCm, use `python-rocm\Scripts\python.exe` instead. More in [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits and license

MIT, see [LICENSE](LICENSE). Built on [ZLUDA](https://github.com/vosen/ZLUDA) by Andrzej Janik and contributors, the gfx1031 kernels from [likelovewant](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU), AMD's ROCm, PyTorch, diffusers and Gradio. Downloads and licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Models have their own licenses; check them before you use the pictures.

This project isn't affiliated with AMD, NVIDIA or ZLUDA.
