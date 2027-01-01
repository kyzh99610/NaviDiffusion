# Changelog

The version is the date of the release. It is shown next to the name in the app and stored in `ImageGenApp/VERSION`.
To update, see [docs/INSTALL.md](docs/INSTALL.md#updating). Measurements and the reasons behind each fix are in the [engineering log](docs/ENGINEERING-LOG.md).

## Not released yet

**Easier**
- One installer for every card: `installer\setup.bat` recognises the graphics card and takes the faster path. On an RX 9070 XT or a 780M that is native ROCm, and it installs Python 3.12 too if you agree. Before, it always installed ZLUDA
- `install_rocm.bat` finds an RX 9070 XT or a 780M on a PC without the HIP SDK. It stopped with "No AMD GPU found"
- Generate has a short view with half the controls. A line above them names everything that is switched on but not shown. New copies start with it, yours stays as it is

**For contributors**
- GitHub's tests now run the real `setup.bat` and wait until the app opens

## 2027.01.01

**Important fix**
- Copies made with `installer\setup.bat` (ZLUDA, DirectML) start again. 2026.12.31 stopped there with `No module named 'backend'`; native ROCm copies weren't affected

**Security**
- `--share` links ask for a user name and a password. Before, anyone with the link could use the whole app
- On ZLUDA and DirectML (PyTorch 2.4.1), a prepared `.ckpt` or `.pt` file could run code when it was opened (CVE-2025-32434, CVE-2026-24747). Such files are refused now. Native ROCm wasn't affected

**New**
- `launch.bat --lan` opens the app on your phone or another PC at home, behind the same login
- Text boxes and buttons are large enough for a finger on touch screens

**Fixed**
- The console shows the app's address again, and the desktop window finds the app when its port was taken

## 2026.12.31

The first numbered version, and the first under the name NaviDiffusion (before: ImageGen Studio).

**New**
- Python 3.12, Gradio 6 and one tested set of packages for ZLUDA and native ROCm
- A new look
- Studio Loop picks up an interrupted run (⏯ Resume), restarts the app if it stops, and can enlarge the best pictures
- `installer\update.bat` updates a copy made from the ZIP and keeps models, settings and pictures
- `ImageGenApp\report.bat` and Settings → 🩺 Report a problem collect what a bug report needs, without your name, folders or keys
- A Chinese README

**Fixed**
- The same seed gives the same picture after a restart
- Settings and records are written so that a power loss can't leave half a file
- Resuming Studio Loop no longer fails when a finished picture was still waiting for its score
- CFG rescale works on ordinary models: it calmed the noise prediction instead of the picture and turned it grey. **Old pictures made with CFG rescale on such a model come out differently now**
- LoRA training crops less: a picture loses 1–3 % at the edges instead of 3–7 %, and SDXL's own 832×1216 is one of the training sizes
- New saved settings, cards, LoRAs and wildcards show up in every tab without a page reload
- Quick picture's *Wide shot* really draws a wide shot
- Swap uses the plain name of the new accessory; pictures in an outputs folder outside the app open in History
- 中文: every error, note and progress line has its Chinese, and the Help tab was rewritten shorter in both languages
