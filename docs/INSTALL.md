# Installation

1. Download this project (**Code → Download ZIP**, or `git clone`) into a short path such as `C:\ImageGen`.
2. Run `installer\setup.bat`. It looks at your graphics card, says which path it takes, and installs that one.
3. Start `ImageGenApp\launch.bat`. Your browser opens at <http://127.0.0.1:7860>.

`installer\setup.bat -Plan` only says what it would install. `-Zluda` takes ZLUDA on a card that could use native ROCm. Running setup again is safe: it adds what is missing.

The rest of this page is what happens on each path, and how to do it by hand. Both keep everything inside the project folder, except Python 3.12 (native ROCm) and AMD's HIP SDK (ZLUDA).

| Your GPU | Path |
|---|---|
| RX 9070 XT and 9070 (gfx1201), Radeon 780M (gfx1103) | [Native ROCm](#native-rocm): faster, no HIP SDK |
| RX 6700 / 6700 XT / 6750 XT / 6750 GRE / 6700M / 6800M / 6850M XT (gfx1031), RX 6800 to 6950 XT (gfx1030), other RDNA 3 / 4 | [ZLUDA](#zluda) |
| Anything else with DirectX 12 | [ZLUDA](#zluda) setup, then start with `launch.bat --dml` (slower) |

You need Windows 10 (1803+) or 11, a recent Adrenalin driver, 16 GB of RAM and about 20 GB of free disk space. Each SDXL model adds about 7 GB.

Avoid folder names with `!` or `%`: Windows batch files can't handle them.

## Native ROCm

`installer\setup.bat` does steps 1 and 3 on these cards. If Python 3.12 is missing, it asks first and installs it with winget. By hand:

1. Install Python 3.12: `winget install Python.Python.3.12`
2. Download this project (**Code → Download ZIP**, or `git clone`) into a short path such as `C:\ImageGen`. The path must stay under about 60 characters, because the kernels' file names are long.
3. Run `ImageGenApp\install_rocm.bat` (several GB). It finds these cards by itself. For another one, name it: `install_rocm.bat gfx1201` for an RX 9070 XT, `install_rocm.bat gfx1103` for a 780M.
4. Check the GPU (optional): `ImageGenApp\run_rocm.bat selftest_zluda.py`
5. Start `ImageGenApp\launch.bat`. Your browser opens at <http://127.0.0.1:7860>.

A picture size you use for the first time costs 30 to 70 seconds once, while its GPU kernels are compiled.

## ZLUDA


1. **Install the AMD HIP SDK 6.4.** Download *"HIP SDK for Windows"*, **version 6.4** (not 7.x), from
   <https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html> and run it. You can untick the
   display driver in its installer if your driver is newer.
2. **Get this project:** use **Code → Download ZIP** and extract it (or `git clone` it), e.g. to `C:\ImageGen`.
   Avoid folder names containing `!` or `%`, because Windows batch files can't handle them.
3. **Run `installer\setup.bat`.** It downloads and verifies (SHA-256), all inside this folder:
   - Python 3.12.10 portable (python.org)
   - PyTorch 2.4.1 (CUDA 11.8 build) and the packages in `ImageGenApp\requirements.txt` (~5 GB)
   - ZLUDA v6 (`github.com/vosen/ZLUDA`, release `v6`)
   - the gfx1031 rocBLAS kernels (~8 MB)

   It then checks that it can see the HIP SDK and your GPU, and offers three starter SD 1.5 models (~6 GB).
   Expect 15–30 minutes, depending on your connection.
4. **Check the GPU** (optional, recommended):
   ```bat
   ImageGenApp\run_zluda.bat selftest_zluda.py
   ```
   `✅ All checks passed` means ZLUDA, the HIP SDK and the gfx1031 kernels work together.
5. **Start the app:** double-click `ImageGenApp\launch.bat`. Your browser opens at <http://127.0.0.1:7860>.

> ⏳ **The very first image takes 10–15 minutes.** ZLUDA compiles every GPU kernel once and caches them in
> `%LOCALAPPDATA%\zluda\ComputeCache`, and the app shows a notice while it does. It isn't stuck. After that,
> images take seconds. SDXL compiles a few more kernels the first time you use it. After a ZLUDA or
> driver update, this happens once more.

No models yet? Use the **🌐 Civitai Hub** tab to search for and download checkpoints and LoRAs from inside the
app, run `ImageGenApp\download_models.bat`, or put `.safetensors` files into `ImageGenApp\models\checkpoints`.

## Launch options

```bat
launch.bat --help            :: list everything
launch.bat --port 8080       :: another port (a busy port moves to the next free one automatically)
launch.bat --gpu 1           :: pick the HIP device (default: the best discrete GPU)
launch.bat --no-browser      :: don't open the browser
launch.bat --lan             :: also open it on your phone or another PC at home, behind a login
launch.bat --share           :: also create a public gradio.live link, behind a login
launch.bat --password X      :: your own password for that login (8 characters or more)
launch.bat --dml             :: DirectML instead of ZLUDA (any GPU, slower)
launch.bat --zluda           :: ZLUDA even when native ROCm is installed (install_rocm.bat)
launch.bat --cpu             :: CPU only (very slow)
```

The console prints which GPU and runtime it picked, e.g.
`[INFO] GPU 0 gfx1031 - ROCm runtime: 6.4 (C:\Program Files\AMD\ROCm\6.4\bin)`.

### Using it from your phone

Start `launch.bat --lan`. The window shows an address such as `http://192.168.1.20:7860`, the user name `navi` and a password that is new at every start (`--password` sets your own). Open the address on a phone in the same network and sign in. Windows asks once whether Python may be reached from the network: allow it for private networks only.

Without `--lan` or `--share`, only your own PC can open the app, and there is no login.

`--share` sends the page through Gradio's public servers, so anyone on the internet can reach the login page. Whoever signs in, on either path, can use the whole app: your pictures, downloads, and the tools that read and write folders. Give the password only to people you trust with that.

## Optional: desktop window

With [Node.js](https://nodejs.org) installed:

```bat
cd desktop
npm install
npm run package
powershell -ExecutionPolicy Bypass -File make_shortcuts.ps1
```

This adds a **NaviDiffusion** shortcut to your Desktop and Start menu. It opens the app in its own
window, shows a loading screen while it starts, and frees the GPU when you close it.

## Updating

- **From the ZIP:** close the app and run `installer\update.bat`. It downloads the current version, asks, and replaces the program files. Models, settings, pictures and the Python environments stay. So do your own versions of the starter wildcards, presets and poses. The replaced files are saved in `_update_backup\`, which you can delete once the new version works.
- **From a git clone:** `git pull`
- **Your copy has no `installer\update.bat` yet:** [download the ZIP](https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip) once more, extract it somewhere else, and copy its contents over your folder.

If the Python packages changed, the updater names the installer to run again. The app shows its version next to the name, and [CHANGELOG.md](../CHANGELOG.md) lists what changed.

### From a version with Python 3.10

Versions up to December 2026 used Python 3.10, which gets no more security fixes. After you update the files:

- **ZLUDA:** run `installer\setup.bat` once. It adds `python-3.12\`. You can delete the old `python-3.10\` afterwards.
- **Native ROCm:** run `ImageGenApp\install_rocm.bat` once.

Models, settings and pictures stay where they are.
