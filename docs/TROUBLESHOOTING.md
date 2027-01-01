# Troubleshooting

| Symptom | Fix |
|---|---|
| `[WARN] No usable AMD HIP runtime found` | Install AMD HIP SDK **6.4** (step 1), then start again. On an RX 9070 XT or a 780M, run `ImageGenApp\install_rocm.bat` instead |
| The app or the self-test crashes at once on native ROCm, after you moved the folder | The new path is too long for the ROCm kernels' file names. Move it closer to the drive root, for example `C:\ImageGen`. `ImageGenApp\report.bat` says by how much. |
| Self-test fails / black or noisy images | Make sure you started with `launch.bat` / `run_zluda.bat`, not `python app.py`, and that `IMAGEGEN_CUDNN` isn't set. Post the text `ImageGenApp\report.bat` makes in an issue. |
| First image seems stuck | Normal the first time: ZLUDA compiles its kernels once (10–15 minutes), native ROCm needs about a minute for each new picture size. Watch Task Manager: the GPU is busy. |
| Generation suddenly very slow, "⚠ VRAM over-committed" | VRAM spilled into system RAM. Lower the resolution or batch size. |
| "Not enough free memory to load …" | Windows commit (RAM + page file) is short. Close big programs, or enlarge the page file (System → Advanced → Performance → Virtual memory). |
| `SyntaxError: source code string cannot contain null bytes` | A hard reset during an install left damaged files. Delete `python-rocm\` (or `python-3.12\Lib\site-packages`) and run the installer again. |
| "… is in an old format that can run code when it is opened" | The `.ckpt` / `.pt` file is a TorchScript or tar archive, which a model for this app never needs to be. Download the `.safetensors` version. |
| The phone can't open the `--lan` address | Both devices must be in the same network (not the guest Wi-Fi), and Windows must allow Python on private networks (Windows Security → Firewall → Allow an app). |
| `.bat` window flashes and closes | Run it from a Command Prompt to see the error; check the folder path has no `!` or `%` |
| Browser stuck on "Loading…" | Open <http://127.0.0.1:7860> in a new tab, and turn off browser auto-translate for the page |
| App keeps running after closing the browser | Close the console window, or use the desktop window, which stops the backend itself |
