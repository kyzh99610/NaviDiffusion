# NaviDiffusion — Agent Context

Single source of truth for AI assistants (Copilot, Gemini, Claude, Codex…) working in this repo.
`CLAUDE.md`, `GEMINI.md` and `.github/copilot-instructions.md` only point here — edit this file, not them.
User-facing docs: `README.md` (landing page), `docs/` (install, how it works, troubleshooting) and `ImageGenApp/README.md` (every tab).
Measurements and the fix history ("don't reintroduce") are in `docs/ENGINEERING-LOG.md`: search it before changing a recipe, a workaround or a pin.

**Last updated: 2027-01-01**: every function checked for its effect, the training sizes, Help and all messages in both languages (log 71–74); a login for shared apps, `--lan`, a safe model loader on torch 2.4, touch sizes (log 75–77); one installer for every card, Generate's short view (log 78–80)

---

## What this is

A Windows-only local Stable Diffusion app (Python 3.12 + Gradio 6 + diffusers) for **AMD GPUs via ZLUDA v6**
(CUDA → HIP). Supports SD 1.5, SDXL / Pony / Illustrious, LoRA, img2img, upscaling, watermark removal,
LoRA training, and a Civitai browser. Primary target: **RX 6800M (gfx1031, 12 GB)** laptop. An RX 9070 XT or a 780M can run on
AMD's native ROCm PyTorch instead (Python 3.12, no ZLUDA; see "Native ROCm PyTorch").

## Layout

```
<repo root>\                       ← runtimes/models are .gitignored (installer\setup.ps1 downloads them)
├── AGENTS.md                      ← this file
├── ImageGenApp/                   ← the app
│   ├── app.py                     ← Gradio Blocks UI (~2200 lines): start-up, shared helpers, _save_outputs(), puts the tabs together; each tab is backend/tab_NAME.py, parts of Generate are backend/gen_NAME.py
│   ├── config.py                  ← paths, device detection, ZLUDA env/cuDNN setup (import first!)
│   ├── launch.bat / launch.ps1    ← main launchers (native ROCm when installed, else ZLUDA v6 + therock_sdk PATH setup)
│   ├── run_zluda.bat <script.py>  ← run any script under the launch.bat ZLUDA environment
│   ├── install_rocm.bat           ← optional native ROCm PyTorch (python-rocm\, requirements-rocm.txt)
│   ├── run_rocm.bat <script.py>   ← run any script on native ROCm
│   ├── VERSION                    ← the date of the release; shown in the header, compared by the updater. Raise it with CHANGELOG.md
│   ├── report.bat                 ← backend/about.py: versions + GPU self-test for a bug report, personal details removed
│   ├── install.bat / requirements.txt
│   ├── selftest_zluda.py          ← GPU-vs-CPU correctness check (GEMM/conv/attention/GroupNorm)
│   ├── smoke_gpu.py               ← end-to-end GPU smoke test (run_zluda.bat smoke_gpu.py [--sdxl]; app closed)
│   ├── wildcards/                 ← starter wildcard files (__outfit__, __pose__…)
│   ├── run_tests.py               ← 273-test CPU suite (NPU/SmartSplit/accel-TE, UI build, LyCORIS, rocm_env, PNG Info,
│   │                                 prompt syntax, damaged files, edge cases in user input, launcher flags)
│   └── backend/
│       ├── sd_pipeline.py         ← SD 1.x: load, txt2img/img2img, LoRA, GPU VAE decode + VRAM spill check
│       ├── sdxl_pipeline.py       ← SDXL: same + iGPU DML text encoding, tiled GPU VAE, own img2img encode
│       ├── smartsplit_pipeline.py ← SD 1.5 multi-device (TE→CPU/iGPU, UNet→dGPU, VAE→CPU)
│       ├── hardware_detector.py   ← GPU/iGPU/NPU detection, _classify_gpu(), VRAM scoring
│       ├── upscaler.py            ← Lanczos / Real-ESRGAN ONNX (DML on the dGPU) / PyTorch ESRGAN
│       ├── watermark_remover.py   ← EasyOCR (GPU, with cuDNN / MIOpen off for it) + LaMa/OpenCV/SD inpainting
│       ├── lora_trainer.py, dataset_manager.py, auto_tagger.py
│       ├── lycoris.py             ← LoHa/LoKr fusion (diffusers can't load them)
│       ├── png_info.py            ← read A1111 / Forge / Civitai / NovelAI / ComfyUI metadata + imagegen records
│       ├── prompt_syntax.py       ← A1111 (x:1.2)/((x))/[x] → Compel weights (Compel ignores A1111 syntax)
│       ├── prompt_tools.py        ← tag parse/merge (strongest weight wins), CLIP token count, 75-token chunks
│       │                             at tag boundaries (BREAK = new chunk), encode_chunked(), prompt warnings
│       ├── lora_keywords.py       ← trigger words / creator prompts / training-tag coverage → keyword chips
│       ├── detail_tools.py        ← inpaint_region (only-masked), detect_faces, face_detail (ADetailer-style)
│       ├── sampling.py            ← scheduler table (real Karras, AYS), v-pred detection, run_pipe: PAG/FreeU/CFG rescale
│       ├── danbooru_tags.py       ← Danbooru tag list: autocomplete, near-miss spelling hints
│       ├── wildcards.py           ← {a|b} / __name__ dynamic prompts, resolved per image seed
│       ├── character_cards.py     ← settings/characters/*.json: model + LoRAs + tags + outfits, build from LoRA
│       ├── wd_tagger.py           ← WD14 (wd-vit-tagger-v3 ONNX, CPU) image → Danbooru tags
│       ├── model_hash.py          ← background SHA-256 cache (settings/_hash_cache.json) → A1111 "Model hash"
│       ├── civitai_client.py, model_manager.py, tag_fetcher.py, trigger_reader.py
│       ├── npu_bridge.py, vram_estimator.py, rocm_env.py (runtime + rocBLAS kernels per GPU arch), onnx_tools.py (torch.onnx.export on either torch)
│       ├── simple_mode.py        ← 🪄 Quick picture (一键出图): plain choices (where from, what, framing, detail, drawing style, shape, colour) → every argument of Generate, using the measured recipes; pure
│       ├── gen_view.py           ← the Generate tab's short / full view: controls with `elem_classes=["nd-more"]` are hidden in the short one; `hidden_on()` names what is on
│       ├── ui_simple.py          ← the 🪄 Quick picture tab (the first tab): `build_tab(ns)`, `wire(ns, ui, tabs)`; one endpoint `/do_simple_generate` runs Generate's own function
│       ├── zh_tags.py            ← everyday Chinese words → Danbooru tags for Quick picture's “what to draw” (unknown words are reported, never guessed)
│       ├── i18n.py               ← the 中文 / English switch: `T(en, zh)` registers a hint's Chinese, `L(en, zh)` = HTML in both languages, `page_js()` swaps the page's text
│       ├── ui_zh.py              ← the Chinese names of the controls (labels, tabs, accordions, buttons); labels stay English on the server (the API's names)
│       ├── ui_messages.py        ← the Chinese of messages and guide texts: whole fragments (EXACT) and templates with values (TEMPLATES → regex in the page)
│       └── help_content.py        ← bilingual (EN/中文) in-app Help tab — keep in sync with behaviour
├── installer/                     ← setup.bat/ps1 (fresh-PC bootstrap: Python, packages, ZLUDA, gfx1031 kernels), update.bat/ps1 (ZIP copies: new files over old, with backup and rollback)
├── python-3.12/                   ← portable Python (use this, not system python)
├── python-rocm/                   ← optional native ROCm PyTorch environment (install_rocm.bat), Python 3.12, no ZLUDA
├── ZLUDA_v6/zluda/                ← ZLUDA v6 (downloaded by setup)
├── therock_sdk/bin                ← OPTIONAL faster ROCm runtime (TheRock); used instead of the HIP SDK when present
└── _gfx1031_rocm624/…/library     ← gfx1031-ONLY rocBLAS Tensile kernels (downloaded by setup; set by rocm_env.py)
```

## Run & test

```bat
ImageGenApp\install.bat                         :: once
cd desktop && npm install && npm run package    :: optional desktop window (Electron 45)
ImageGenApp\launch.bat [--port N] [--lan] [--share] [--password X] [--cpu] [--dml] [--zluda] [--gpu N] [--no-browser] [--no-pause]
:: busy port: a NaviDiffusion already there is reopened, anything else → next free port
.\ImageGenApp\launch.ps1 [-Port N] [-Lan] [-Share] [-Password X] [-Cpu] [-NoZluda] [-Dml] [-Zluda]
ImageGenApp\install_rocm.bat                    :: native ROCm PyTorch in python-rocm\ (RX 9070 XT, 780M): launch.bat then uses it, --zluda keeps ZLUDA
ImageGenApp\run_rocm.bat selftest_zluda.py      :: the same checks on native ROCm (run_rocm.bat smoke_gpu.py --sdxl too)
ImageGenApp\run_zluda.bat selftest_zluda.py     :: GPU correctness (exit 0 = OK); add --cudnn to test MIOpen
python-3.12\python.exe ImageGenApp\run_tests.py :: 273 tests, about 4 minutes; run_tests_parallel.py does it in 90 s without opening the GPU; NPU tests skip on machines without a Ryzen AI NPU
ImageGenApp\run_zluda.bat smoke_gpu.py --sdxl   :: GPU smoke test with the app closed (11 checks)
installer\setup.bat [-Plan] [-Zluda]            :: fresh PC: native ROCm on an RX 9070 / 780M, else Python, packages, ZLUDA v6, gfx1031 kernels (SHA-256 pinned)
powershell -ExecutionPolicy Bypass -File installer\check_start.ps1 -LaunchArgs "--cpu" :: does an installed copy open? Before every release, on a copy made by setup.bat
```

Scripts that touch the GPU **must run under ZLUDA** (`run_zluda.bat`) with cwd = `ImageGenApp`
(model paths like `models/checkpoints/...` are cwd-relative) and must `import config` before building
pipelines — that's where cuDNN gets disabled. ZLUDA processes can hang on interpreter shutdown:
standalone scripts end with `os._exit(code)`.

## Hardware

Primary target and test machine: **RX 6800M (gfx1031, 12 GB)** laptop with a Vega 8 iGPU. The code also handles
multi-GPU PCs (iGPU + dGPU, e.g. 780M + RX 6800 XT) and an XDNA1 NPU, but those paths are less tested. Also measured: a desktop
with a Ryzen 7 8700G (780M, XDNA1) and an RX 9070 XT, 2026-11-01.

DML enumeration order differs per machine — never hardcode a DML index. Use
`sdxl_pipeline._dml_igpu_id()` (iGPU) or `upscaler._dml_dgpu_id()` (dGPU), both based on
`hardware_detector._classify_gpu(name)`.

---

## GPU backend (read before touching device code)

### Desktop window (`desktop/`, Electron 45)
`main.js` spawns `launch.bat --port N --no-browser --no-pause` hidden (same runtime selection as a normal launch),
shows `splash.html` with the backend's output until `GET /` answers, then loads the UI (`?__theme=dark`). It attaches
to a NaviDiffusion already running on 7860–7880 instead of starting a second backend (and leaves that one running).
Stopping: synchronous `taskkill /T` on close (an async one lost the race with app exit), plus `app.py` watches
`IMAGEGEN_PARENT_PID` and calls `TerminateProcess` on itself when the window dies — `os._exit` hangs in ZLUDA's DLL
unload, and printing first raises because stdout is a pipe to the dead window (both measured). `IMAGEGEN_SNAPSHOT_DIR`
makes it save PNGs of the splash and UI for testing. Logs: `ImageGenApp/logs/desktop-backend.log`.

### ZLUDA v6 — primary
ZLUDA **v6 stable** (2026-06-29, `ZLUDA_v6/VERSION.txt`) replaced v6-preview60 on 2026-09-27: self-test passes,
SD 1.5 512x768 7.4 s, SDXL 832x1216 26.8 s. A new ZLUDA version recompiles every kernel once (~14 min first image).
v7 is still preview-only.
`launch.bat` puts `therock_sdk\bin` then `ZLUDA_v6\zluda` on PATH and runs `zluda.exe -- python app.py`.
PyTorch (2.4.1+cu118 wheel) sees `cuda:0` named `"AMD Radeon RX 6800M [ZLUDA]"`.
Env set by launchers / `config.py`: `ROCBLAS_TENSILE_LIBPATH` (gfx1031 only, via `backend/rocm_env.py`),
`DISABLE_ADDMM_CUDA_LT=1` (hipBLASLt lacks gfx103x), `MIOPEN_*` cache/log vars, `HF_HOME=.hf_cache`.
**Do not set `HIP_VISIBLE_DEVICES` with v6** (breaks multi-GPU); `IMAGEGEN_GPU` selects the torch device.

### Fallback without therock_sdk (portable zip)
ZLUDA v6 + the system **HIP SDK 6.4** (`C:\Program Files\AMD\ROCm\6.4`) + the gfx1031 Tensile library passes
`selftest_zluda.py` and generates (SD 1.5 512x768: ~15 s vs ~8 s on therock). With ROCm 6.4's own rocBLAS library the
process crashes (0xC0000409) — the gfx1031 library is required. `launch.bat` / `launch.ps1` / `run_zluda.bat` pick
therock_sdk if present, else the newest system ROCm 6.x, then 7.x, and set `HIP_PATH` to match. ZLUDA v5 fails every op (CUBLAS_STATUS_ALLOC_FAILED, "operation not supported") on driver 32.0.21045, so only
v6 is supported. install.bat/launchers mention an `installer\hip_sdk_installer.exe` if someone places AMD's
installer there; otherwise users get the amd.com link.

### Native ROCm PyTorch (no ZLUDA) — `install_rocm.bat`, `python-rocm\`
ROCm 10.1's Windows wheels run PyTorch on the AMD GPU directly. `install_rocm.bat` builds `python-rocm\` next to `ImageGenApp` (Python 3.12,
torch 2.14.0+rocm10.1.0 with one `device-<arch>` extra per GPU in the PC, then `requirements-rocm.txt`). From then on `launch.bat` / `launch.ps1`
use it for those GPUs by themselves (`--zluda` / `-Zluda` keeps ZLUDA, `--dml` and `--cpu` are unchanged); `run_rocm.bat` is `run_zluda.bat` for scripts.
No ZLUDA is needed then, and no HIP SDK: with the system SDK's folders off PATH and `HIP_PATH` unset, `hipInfo` from the wheel, a matmul and a convolution work and no loaded DLL comes from the system SDK (RX 9070 XT, 2026-11-02; the SDK stayed installed, so a PC that never had it is not proven). The real app through `launch.bat` with `ProgramFiles` also pointed at an empty folder made an SD 1.5 and an SDXL picture (13 s, 5.7 s); its interpreter had 18 HIP / ROCm DLLs loaded, all from `python-rocm\` (`_rocm_sdk_core`, `_rocm_sdk_libraries`, `torch\lib`), none from the SDK. AMD's index also lists gfx1031 wheels; they have not been tried, so a gfx1031 machine stays on ZLUDA unless
`install_rocm.bat gfx1031` is run by hand.

Measured on an RX 9070 XT (gfx1201, 16 GB), Adrenalin 26.10.1, 2026-11-01. Plain diffusers, same seeds, after the kernels were cached:

| | ZLUDA v6 + HIP SDK 7.1 | native, flash attention | native, math SDPA |
|---|---|---|---|
| SDXL 1024×1024, 20 steps | 6.9 s | **3.7 s** | 11.8 s |
| SD 1.5 512×768, 20 steps | 2.45 s | **0.98 s** | 5.05 s |
| SDXL peak allocated | 12.45 GB | **8.1 GB** | 9.65 GB |

In the app (2026-12-30, Python 3.12, diffusers 0.38), which saves VRAM under ZLUDA: SDXL 10.4 s against 3.4 s native, SD 1.5 2.4 s against 0.9 s,
peak 8.2 / 8.3 GB. The old pins (diffusers 0.36, transformers 4.44) gave the same times within 2 % and the same pictures.

Same-seed pictures differ by 3-6/255 between the stacks (same composition). Through the app's own code with PAG 2 and two LoRAs fused, 832×1216, AYS 12 steps:
3.0 s per picture; hires 1.5× (8 effective steps) 5.6 s; hires to 1400×2040 7.3 s at 8.3 GB peak, no spill.

What differs from ZLUDA (`config.NATIVE_ROCM`, true when the `rocm_sdk` package is importable):
- Flash attention and cuDNN stay on, and attention slicing stays off (`enable_attention_slicing` would replace flash attention with a Python loop).
- **One visible GPU.** `config.py` sets `HIP_VISIBLE_DEVICES` to the chosen GPU before torch starts (so `import config` first), because transformers switches flash attention off for the
  whole process when it sees two devices ("Using the `SDPA` attention implementation on multi-gpu setup with ROCM…"): 3.15 s against 3.00 s per picture with a 780M beside the card. The chosen GPU is then device 0; DirectML still sees every GPU.
- MIOpen compiles kernels per tensor shape: a picture size never used before costs 28-70 s once, then it is cached across processes (no MIOpen at all: 4.1 s against 3.0 s per picture, so the main passes keep it).
  Detail crops change size with every picture, so `detail_tools.inpaint_region` runs with MIOpen off: an eye pass takes a flat 2.5 s against a mean of 11.8 s (1.3 s cached, 15 s not), identity equal (CCIP 0.926 / 0.923). The wheel ships no MIOpen find database for gfx1201 (the warning "File is unreadable: …gfx120140.HIP.fdb.txt"), which is why each new shape is tuned once, and it can't build the MIOpen kernels that are compiled at run time, such as batch norm ("'type_traits' file not found"): EasyOCR, the only model here with batch norm, runs with MIOpen off (Fix history).
- `MIOPEN_FIND_MODE=FAST` / `DYNAMIC_HYBRID` changed nothing measurable; `TORCH_BLAS_PREFER_HIPBLASLT=0` is 5 % slower. Both stay at the default.
- **Commit (RAM + page file).** safetensors' `load_file` maps the file copy-on-write and Windows charges commit for all of it, so a load counted the file twice: a first SDXL load 2.17× the file, a switch 1.83×, free commit down to 2.4 GB. `model_manager.read_only_checkpoints` loads `.safetensors` over a read-only mapping instead: first load 1.19-1.48× on all 18 checkpoints here (each in a fresh process), a switch 0.82× (lowest free 8.9 GB), pictures identical (8 real-app jobs, Polish and switches included, max difference 0). It is for a GPU device only (native ROCm, and ZLUDA since 2026-11-02): a write to the mapping is an access violation, and the CPU / DirectML paths fuse LoRAs in place; the trainer uses it too (see LoRA training). The first picture after a load takes ~2.5 GB more, so the preflight asks for 1.4× (`LOAD_COMMIT_FACTOR_MAPPED`), not the load's own 0.82×: 1.1 would let a load through into a crash at that picture. On a 32 GB PC with the default small page file the commit limit is ~36 GB, of which ~16 GB are held at idle, and an SD 1.5 cycle leaves ~5.4 GB in the process (flat over 3 cycles, no leak), so an SD 1.5 → SDXL switch has ~5 GB of margin (~1.4 GB before). A larger page file still helps; it is the user's to change.
- `install_rocm.bat` keeps torch pinned in its second pip step: left free, the resolver swapped it for a CPU-only PyPI build (via torchsde). torch 2.14 needs setuptools 77+.
- **LoRA training on native** keeps flash attention (the trainer's old switch stayed off for every later Generate of the process), encodes latents on the GPU (the CPU took 703 s for 6 SDXL pictures at 832×1280; 57 pictures now take 66 s in all) and saves without moving the whole model to the CPU (that second copy took free commit to 0.7 GB). MIOpen stays on for that encode: without it the untiled fp32 VAE took free commit from 20 GB to 0.8. Measured on an RX 9070 XT: SDXL, 57 pictures, rank 16, 570 steps in 10.4 min at 7.9 GB allocated, lowest free commit 2.4 GB on the default small page file; SD 1.5, 24 steps in 15 s at 4.3 GB. Flash attention against math SDPA in training: 7.7 against 10.1 GB on SDXL (12 steps 19 against 25 s), 4.3 against 6.1 GB on SD 1.5. The trainer loads its base model over the read-only mapping too (`read_only_checkpoints`, native + GPU): the model waits on the CPU through Prepare, and the copy-on-write load charged the whole file to commit until the training ended, so an SDXL Prepare right after a BLIP caption run asked for 16 GB and was refused with 13.9 free. Now it trains there (6 pictures, 6 steps in 0.4 min, lowest free commit 4.6 GB). PEFT adds its own layers and the dtype casts put new tensors in place, so nothing writes to the mapping. LyCORIS (LoHa / LoKr) adds its ΔW to the weights in place, but on a GPU those are already the card's copies: a synthetic LoHa on two attention layers, through the app's own `load_lora`, fused and came off exactly over the mapping on native ROCm and under ZLUDA (2026-11-03).
- **How many pictures:** a character LoRA from 9 pictures scored no better than no LoRA (CCIP 0.872 against 0.866, 405 steps); from 57 pictures, 570 steps, 0.905 against 0.881 at weight 0.8, and 0.886 at 1.0.
- **A PC with only `python-rocm\`** (no `python-3.12\`, no ZLUDA): the launchers use that environment's Python to run `rocm_env.py`; `launch.bat` used to skip the GPU choice there and start on the system Python. `install_rocm.bat` refuses a folder too deep for the kernels' file names (`rocm_env.native_path_problem`): `python-rocm\` plus its longest file, 183 characters, must fit in Windows' 259 unless long paths are on, so the repo folder's path has about 63 characters to use. pip's own error for this is "No such file or directory".

- **This torch has no MKL**, so CPU work is far slower than on `python-3.12\` (three 1500×1500 matmuls on the 8700G: 0.74 s against 0.05 s). A BLIP caption took 42-58 s on the CPU and 0.3-0.4 s on the GPU with the same words (14 s for the first, kernels), so BLIP runs on the GPU here. An SD 1.5 VAE decode on the CPU takes 44 s.
- **Settings' GPU choice is read-only here** and says which `--gpu N` is which: the other GPUs aren't visible to this process (see "One visible GPU"). `detect_hardware` ranks the GPU in use first and treats a Windows-named iGPU as the one HIP lists ("Radeon 7" / "AMD Radeon 780M Graphics").
- **ONNX exports** go through `onnx_tools.export_onnx`, because torch 2.14's default exporter needs onnxscript, and run under `torch.no_grad()`: without it an SD 1.5 VAE decoder export took 11 GB of commit at its peak and kept 10 GB, with it 4.5 and 3 GB. SmartSplit then works here (SD 1.5, RX 9070 XT + 780M): text encoder on the iGPU 0.12 s, VAE on the iGPU 1.3 s against 0.29 s on the card, and "VAE → CPU" runs through ONNX Runtime's CPU, 6.0 s for 512×768 (torch's CPU without MKL took 44 s). With the app itself on the 780M (`--gpu 1`) the UNet takes 33-35 s for 12 steps there, VAE on the CPU 5.5-6.6 s, on the iGPU through DirectML 2.4 s (2026-11-02, the timings after the fix in Fix history). ONNX Runtime's DirectML device numbers come from DXGI (`backend/dxgi.py`: the order of `IDXGIFactory1::EnumAdapters1` — 780M 0 and RX 9070 XT 1 here; on the RX 6800M laptop the Vega iGPU 0 and the RX 6800M 1, while torch-directml has an order of its own there and calls the RX 6800M 0, so the app never hands torch-directml's numbers to ONNX Runtime), so SmartSplit's iGPU stage and the upscaler's card are found without torch-directml; a Vega-class iGPU gets no stage (Fix history 53).
- **Accelerated SDXL text encoding stays off on a GPU backend** (native ROCm and ZLUDA; `sdxl_pipeline.accel_te_problem`), and the toggle says why: the text encoders already run on the card. Measured here with SDXL loaded: the OpenCLIP-G export took free commit from 11.3 to 5.9 GB and kept 2.3 GB, the two DirectML sessions on the 780M held 3.7 GB more (released, 0.6 GB came back), and after one picture the export ran the commit out; a new prompt took 250-330 ms on the iGPU against ~0.5 s on the card, where a repeated one is cached (4 ms). The embeddings were the same (cosine 1.0000). It stays for the DirectML backend and the CPU.
- **Cached helper models give way** (`backend/memory_guard.py`): every GPU byte is commit too here (8 GB on the card took 8.07 GB of it; with SDXL loaded and one picture made ~7 GB of commit are left), and what the app keeps loaded for speed added up. Real-ESRGAN, EasyOCR, LaMa, BLIP and the accelerated text encoders each register a release function, the Generate tab's model registers last; `make_room(gb)` releases them in that order until that much commit is free. It runs when a checkpoint load would be refused, before EasyOCR (4.5 GB), BLIP and an ONNX export (6 GB; the model being exported stays). Whatever is released loads again when it is next used. Under ZLUDA the watermark detector that had taken free commit to 0.8 GB bottomed at 2.9 GB, and at the Bridge's SDXL stage the guard released EasyOCR, LaMa and the SD 1.5 model instead of refusing the load. A preflight asked only as a question (the Bridge's "would SDXL fit beside SD 1.5?") passes `check_only=True` and releases nothing.

The real app driven over HTTP on native ROCm (8 Generate calls with Polish Cowboy shot / Full body / Full body — max detail / Wide shot, two LoRAs fused, two SDXL checkpoint switches): every call succeeded, the same recipe and seed after a switch there and back was identical (0.00/255), a repeat Cowboy shot with the eye pass took 5.8 s, a switch 27-30 s, free commit never under 4.6 GB. Each new picture size still costs its one-time kernel compile (Full body 40 s, Wide shot 79 s the first time).

Every GPU handler was then driven through the real app on native ROCm (2026-11-02, RX 9070 XT, the default small page file): X/Y grid with CFG, Steps and Checkpoint axes, Auto-Loop with and without Stop, Inpaint (0/255 change more than 48 px outside the mask), Upscale with Real-ESRGAN and with the SD detail pass, folder upscale, watermark detect / LaMa / TELEA / SD / folder, Bridge, BLIP captions, Train Prepare + Start (SD 1.5, 12 steps), SmartSplit, the accelerated text encoder toggle, LoRA Apply / Remove / Clear, the outfit batch, 🦋 Swap, 🖐 Re-draw hand and 🔬 Sharpen eyes (one picture, a folder, favourites). A fresh clone then ran `installer\setup.bat -Unattended -SkipModels` for real (287 s, `python-3.12\` 5.8 GB, HIP SDK 7.1 already on the PC), its CPU suite, the ZLUDA self-test and `launch.bat`, and `npm install` + `npm run package` + the packaged window, whose close also ended the backend. Each failure found is in Fix history, from the item on Settings' GPU choice on. Through `launch.bat --gpu 1` on the 780M: SD 1.5 512×768 20 steps 67 s, SDXL 832×1216 12 AYS steps with two LoRAs 156 s, lowest free commit 4.6 GB. A one-hour Studio Loop run then soaked the app (2026-11-02/03, 12 saved settings of one character card, Polish Auto from each setting, explore 0.5, the default small page file): 208 pictures in 61 minutes, 0 tracebacks, 16.9 s a picture (14.5 s in the second half: no slowdown), free commit flat at 6.3 GB on average in both halves after the first 3 minutes (lowest 3.6 GB), the app's private bytes 3.9-4.2 GB, the last session, prefs and favourites byte for byte unchanged. The machine went down without a clean shutdown (Kernel-Power 41) seven times between 2026-11-01 and 11-03, none during the soak: five while running with every field of the event zero (no bugcheck although minidumps are on, no WHEA record, no power-button press), among them a SmartSplit run on the 780M (the same job ran clean afterwards) and twice the CPU-only test suite (the rerun passed); one in S3 standby and one in a Fast Startup shutdown. Cause unproven: power delivery or memory stability (DDR5-7200, above the 8700G's rated 5200; the 780M uses system memory). Later on 2026-11-03 the memory was replaced with 2x32 GB DDR5-6000 and the CPU's Curve Optimizer turned off; the CPU test suites then ran back to back for 28 minutes (14 runs, all passing) without a reset, but it went down again while running at ~11:40 the same day (every field of the event zero again), during a DirectML generation on the 780M: the swap did not end the resets. It went down once more at ~14:00, again during a DirectML run on the 780M (fp32, after 7 clean pictures; every field of the event zero, no WHEA): three of the unexplained resets came during heavy work on the 780M and none in an hour of full load on the card, so from then on the bench runs nothing on the 780M (the user's decision). Until Fix history 61 a plain `python-3.12` process, the CPU test suite included, had `config.DEVICE` on the 780M through DirectML (`privateuseone:0`), so the two resets during that "CPU-only" suite need not have been free of the iGPU either (unproven). With a 32 GB page file (2026-11-03) the commit limit is 62.8 GB instead of 35.5, and 93.3 GB with the new memory: the commit figures above are the small-page-file, 32 GB case.

A process that spilled VRAM silently draws stripe garbage afterwards (seen under ZLUDA after an untiled 1248×1824 VAE decode: every later SD 1.5 picture, std 61, no error, RAM full and the SSD at 100 % during the spill). The app's tiled decode doesn't get there, and `smoke_gpu.py` now rejects such pictures by row noise (garbage 65, real pictures 1-12): its old std check passed them.

### gfx1103 (Radeon 780M, HIP calls it "Radeon 7")
Native ROCm runs it (`launch.bat --gpu 1`): the self-test passes, SD 1.5 512×768 with a LoRA takes ~60 s at 20 steps (~3 s/step), 7.3 GB of shared memory. The HIP SDK has no gfx1103 rocBLAS kernels, so ZLUDA can't. SDXL works since the read-only load: 832×1216, 12 AYS steps, 133 s per picture (441 s the first time, kernels), 10.9 GB of shared memory, lowest free commit 3.1 GB (load + picture 1.73× the file, so `commit_problem` adds `LOAD_COMMIT_IGPU_EXTRA` = 0.5 file sizes on an integrated GPU). Before it the first step took free commit from 13 GB to 0.4 GB. therock's older hipInfo doesn't list this device, so `gpu_devices()` takes the longest list.

### cuDNN/MIOpen is OFF under ZLUDA — do not re-enable there
`config.get_device()` sets, for ZLUDA/AMD devices:
- `torch.backends.cudnn.enabled = False` — MIOpen convolutions under ZLUDA on gfx1031 return garbage
  (rel. error 1.0 in `selftest_zluda.py --cudnn`), and NaN latents unless `AMD_SERIALIZE_KERNEL=3`
  (which costs ~1.4× per step). Native im2col + rocBLAS convs are correct and faster.
  `IMAGEGEN_CUDNN=1` re-enables MIOpen for experiments only.
- flash / mem-efficient SDPA disabled (they silently no-op under ZLUDA; math SDPA is used). No xFormers.
- `AMD_SERIALIZE_KERNEL` is **not** set anywhere any more. Setting it is a debugging tool only.

Consequences of native convs: big im2col scratch buffers. Untiled SDXL VAE decode at 832×1216 wants >4 GB,
so SDXL VAE is always tiled (512 px). ZLUDA compiles kernels once per PC into
`%LOCALAPPDATA%\zluda\ComputeCache\zluda2.db` (`zluda.db` before v6 stable) — with an empty cache the first SD 1.5 image took **~15 min**
(measured 2026-09-27); the Generate tab warns when the db is missing/small (`app._kernel_cache_note`).

### VAE decode
Both pipelines decode latents themselves (`output_type="latent"`), via `sd_pipeline._gpu_vae_decode()`.
SD 1.5: untiled ≤1024 px (tiling visibly shifts SD 1.5 colours) unless `force_tiled_decode` (Bridge).
SDXL: fp16 with 512 px tiles → on NaN **fp32 with 256 px tiles on the GPU** (~3 s; many checkpoints ship the
original SDXL VAE, which overflows in fp16) → CPU (~22 s) last. `SDXLPipeline._vae_needs_fp32` remembers the fp32
need per model (reset on unload) and is shared with img2img's `_encode_image`. DirectML still decodes on CPU (SD 1.5 only since 2026-11-03, on a CPU fp32 copy of the VAE: it used to decode on DirectML, see Fix history), and so does SmartSplit's DirectML split since the same day.

### HuggingFace repo IDs
`sd_pipeline._from_pretrained()` asks for `variant="fp16"` (half the download) and falls back to full weights.
Fallback choices when no checkpoint is installed: `stable-diffusion-v1-5/stable-diffusion-v1-5` (runwayml/ is a redirect)
and SDXL base; `stabilityai/stable-diffusion-2-1` is no longer public.

### img2img
`from_pipe()` in diffusers 0.36 defaults to `torch_dtype=float32` and casts the **shared** UNet/TEs — always pass
`torch_dtype=self.dtype`. On ZLUDA, SDXL img2img encodes the init image itself (`_encode_image`: fp16 tiled,
fp32 retry on NaN, then `empty_cache()`) and passes 4-channel latents to the pipeline.

### VRAM over-commit (Windows)
WDDM does **not** raise OOM when VRAM is full — it pages into shared system RAM and runs ~20× slower.
`_vram_spill_note()` appends "⚠ VRAM over-committed" to the info line when `max_memory_reserved` exceeds the card.
When something "hangs", check Task Manager → GPU → Shared GPU memory for python.exe.

### Unloading must actually free VRAM
**Root cause (found 2026-09-27):** Compel parses prompts with pyparsing, and pyparsing's *packrat cache* (switched
on globally by some library in the app process) stores parse exceptions with their tracebacks — so the Compel call
frames, their callers' frames and everything in their locals (`pipe`, the Compel object → the text encoders) stayed
alive after `_unload()`. `prompt_tools.release_parser_cache()` (`ParserElement.reset_cache()`) runs after every
chunked encode and in both `_unload()`s; the older `finally: pipe = c = None` clears stay as a second line.
Measured (`VRAM … held`): SD 1.5 → SDXL left 8.6 GB held instead of 6.6 (the SD 1.5 inpaint pipe too — `_unload()`
now drops `_inpaint_pipe`), SDXL → SD 1.5 3.6 GB instead of 2.0 (the SDXL TEs, 1.6 GB); both fixed. To debug another
leak: weakref the module before unloading, then walk `gc.get_referrers` inside the app (a plain script won't
reproduce it) — frames under `pyparsing/core.py _parseCache` point here.

### Reproducible outputs & restore
`app._save_outputs(images, meta, pipe=…)` writes A1111 `parameters` text (Steps, Sampler, CFG scale, Seed,
`Size: WxH`, Model hash (AutoV2, once `model_hash` has it — hashing runs in the background, so the first image
of a new model may lack it), Model, VAE, Denoising strength, `LoRAs:` last) **and** an `imagegen` iTXt JSON
record: mode, prompts, scheduler, steps, cfg_scale, seed, width, height, strength, model {file, family,
sha256_10}, vae {file}|null, loras [{file, weight, sha256_10}]. Built by `_gen_record()` from the pipeline that
made the image. The Bridge saves stage 1 (txt2img, SD 1.5) and stage 2 (img2img, SDXL) with separate records.
`_restore_plan(read_png_info(img))` maps a record (or plain A1111 text) back to local files: exact file name →
stem → cached hash (renamed files). Used by PNG Info → Send to Generate and by `init_image.upload`
(**upload, not change** — the gallery's "Send to img2img" must not overwrite a prompt the user edited since).
Same seed + settings on this GPU differ by ~1–1.7/255 run to run (native convs aren't bit-exact); a restored
regeneration measured 0.63/255.

### LoRA
The Generate tab applies whatever the three slot dropdowns show on every Generate/Auto-Loop (`_sync_loras`, one
reload only on change); ✖/Clear reset the dropdowns. `model_manager.lora_arch()` reads the cross-attention width from
the safetensors header (768 SD1 / 1024 SD2 / 2048 SDXL) so mismatches are refused before loading.
`model_manager.checkpoint_arch()` does the same for checkpoints (SDXL files without "xl" in the name).
LyCORIS LoHa (`hada_w*`, incl. Tucker `hada_t*`) / LoKr (`lokr_*`) can't be loaded by diffusers 0.36: `backend/lycoris.py`
rebuilds ΔW per layer and adds it to the kohya-named Linear/Conv2d weight (undone by the usual snapshot restore).
SDXL LyCORIS files name UNet layers the original LDM/SGM way (`lora_unet_input_blocks_4_1_…`, `middle_block_…`,
`output_blocks_…`) — `lycoris._sgm_blocks()` derives those aliases from the UNet's own blocks. Before 2026-09-28 they
matched nothing and only the text-encoder part of an SDXL LoHa was applied (264 of 1052 layers, logged as "788 unmatched").
SDXL lineage: `app._sdxl_lineage()` reads `ss_sd_model_name` from a LoRA header ("290640" = Pony V6's Civitai id);
`_compat_line` warns for Pony ↔ Illustrious/NoobAI pairs — they load and run, but Illustrious character LoRAs on Pony
checkpoints gave a character another face and red horns.
A failed LoRA load drops that slot and reloads the rest; weights were verified bit-identical afterwards.
Dropdown labels come from `app._checkpoint_choices()` / `_lora_choices()` ("SDXL · file"); values stay full paths,
and code that matches models by filename must use `list_checkpoints()`, not the labels.
Fuse+unload via PEFT, restore from a snapshot (`backend/lora_snapshot.py`): only layers a LoRA touches are copied
(before the fuse; LyCORIS via `before_change`), then spilled to 512 MB safetensors chunks in
`%TEMP%\imagegen_lora_snapshots` (stale PIDs cleaned up). The old full in-RAM snapshot (6.8 GB for SDXL) plus
`from_single_file`'s copy-on-write mmap of the next checkpoint exhausted the Windows **commit limit** (RAM + pagefile)
and an SDXL→SDXL switch with a LoRA died with 0xC0000005 (`faulthandler` in app.py shows such crashes now).
Text encoders run in **fp32 for the encode only** (cast back to fp16 after): fp16 GPU text encoding under ZLUDA was
nondeterministic (Δ up to 0.03 in the embeddings → 7–12/255 in the image). A ~10/255 difference right after the first
fuse / a fresh load remains (GPU memory layout; the weights are byte-identical).
CUDA/ZLUDA fuses **on the GPU**: `Module.cpu()` on the 5 GB SDXL UNet crashes inside ZLUDA (access violation).
DirectML still round-trips to CPU. Same-seed output differs run-to-run by ~0.4–0.7/255 (native convs aren't
bit-deterministic), so compare LoRA restore results against that noise floor.

### DirectML — fallback & iGPU
`torch_directml.device(i)` → `"privateuseone:i"`; match on `"privateuseone"`, never `"directml"`. Always pass the adapter (`torch_directml.device(_dml_index(device))`): without one it is DirectML's default adapter, not the chosen GPU. Without a chosen GPU (`--dml` with no `--gpu`, a plain process) DirectML takes the discrete GPU by name (`config._dml_device_index`): the launchers' own pick is HIP's number, which they mark `IMAGEGEN_GPU_AUTO=1`, and torch-directml numbers the GPUs its own way (8700G bench: HIP RX 9070 XT 0, torch-directml 780M 0 and RX 9070 XT 1). `--gpu N` with `--dml` is torch-directml's N; Settings maps a GPU to it by name. Pipeline calls go through `sampling.grad_off` (no `inference_mode` on DirectML). An integrated GPU through DirectML (the 780M) drew NaN pictures now and then (torch-directml 0.2.5); native ROCm runs it clean.
SDXL on DML: UNet on GPU with device-guard hooks, scheduler math on CPU, TEs + VAE on CPU.

## Conventions

- A new message (error, note, progress) needs its Chinese in `backend/ui_messages.py`: EXACT for a fixed text, TEMPLATES for one with values. Tests fail without it. Measurements go to the log, not into the Help tab.
- Gradio 6: theme, css and js go to `launch()` (`app.page_options`), `Blocks.fns` is a dict, tabs render when opened (a page script can't find
  controls of a tab nobody opened), tab buttons are `[role="tab"]` (`.tab-nav` is gone). Nothing in `gradio/` is patched any more. Gradio prefixes every CSS rule with its container: never start one with `.gradio-container something`.
- `app.py` and every other script a user starts puts its own folder on `sys.path` before it imports anything of the app: the embeddable Python doesn't (log 78).
- `config.py` is the single source of truth for paths and device selection; import it before torch pipelines.
- A new control on the Generate tab that most people leave alone gets `elem_classes=["nd-more"]`; if it changes the picture, add it to `gen_view.hidden_on` too.
- Service singletons (`sd`, `_sdxl`, `upscaler`, `civitai`) are created once at module level in `app.py`.
- Gradio callbacks return `gr.update()` / values; only the Civitai tab globals (`_search_results`,
  `_search_all_results`, `_search_page`, `_current_model`) are mutated.
- Pipelines own their memory: `_unload()` before loading another model.
- Every `gr.Dropdown` needs an explicit `value`; with `allow_custom_value=True` a `None` value crashes the Gradio
  frontend and the page never leaves "Loading…". `run_tests.py` builds the UI and
  fails on such dropdowns.
- Gradio ignores server-side `gr.Accordion(open=...)` updates — open accordions with a `.then(js=...)` click.
- Never `sed -i` CRLF files in Git Bash: it rewrites them to LF. Edit with Python (bytes) or the Edit tool.
- `config.py` reconfigures stdout/stderr to UTF-8 with replacement: output is full of ✅/→ and redirected output
  (logs, pipes) uses cp1252, where `print` would raise.
- `.bat` files are **CP1252/ANSI**, not UTF-8, and literal `)` inside `if` blocks must be escaped `^)`.
  Edit them byte-wise; don't let an editor re-save them as UTF-8.
- Keep each file's existing line endings (`sdxl_pipeline.py` is CRLF, most others LF).
- The app is never open to others without a login: `app._login` (user `navi`) covers `--share`, `--lan` and any `--host` that isn't loopback. Its password is in
  `IMAGEGEN_PASSWORD`, which Studio Loop's child process inherits; anything else that talks to the app over HTTP must sign in too.
- Model files that are pickles go through `torch.load(weights_only=True)` only. On torch 2.4 that is safe only with `torch_compat.harden_load` (log 75).
- API keys live only in `ImageGenApp/settings/api_keys.json` (gitignored).
  Never hardcode keys in launchers or scripts.
- Git: commit messages `type: short imperative summary`; runtimes/models/outputs are .gitignored.

## Package versions

One set for both backends: `ImageGenApp/requirements-common.txt`. `requirements.txt` adds torch 2.4.1+cu118 and torch-directml (ZLUDA, DirectML);
`install_rocm.bat` adds torch 2.14.0+rocm10.1.0 (`python-rocm\`). Python 3.12 in both.

**Held back on purpose.** Test these before raising them, because pip installs them without complaint and the app breaks later:
- `diffusers` 0.39+, `accelerate` 1.16+ and `transformers` 5.20+ switch PyTorch off when torch is older than 2.6.
- `transformers` 5.6+ flattens `CLIPTextModel` (no `.text_model`): a LoRA with text-encoder weights then fails to load through diffusers 0.38, and the trainer breaks.
- `diffusers` 0.37+ doesn't import on torch 2.4 without `backend/torch_compat.py` (applied by `config.py`).
- `opencv` 5 has no `CascadeClassifier`; `peft` 0.22 warns at every start.
- An installed `kernels` package newer than transformers expects stops transformers from importing.
- Only `onnxruntime-directml`, never plain `onnxruntime` as well: they share a folder.

## Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| Batch file flashes and closes | CP1252/paren issue — run it from `cmd` to see the error |
| `CUDA not available` / device is cpu | Not launched via `launch.bat` / `run_zluda.bat`, or HIP runtime missing |
| Black / noisy images, NaN | Run `run_zluda.bat selftest_zluda.py`; check `IMAGEGEN_CUDNN` isn't set; LoRA/base mismatch |
| Generation suddenly very slow | VRAM spilled to shared memory — look for "⚠ VRAM over-committed", lower size/batch |
| Colours of the background flood the character | Weighted scene/colour tags under Compel weighting — Settings → Prompt weights = Norm-keep (default since 2026-11-03; A1111's maths before); lower the scene tags' weights |
| Garbage / psychedelic colours on one model family | A VAE of the other family selected — the load status warns and uses the checkpoint's own VAE |
| App dies (0xC0000005 in `safetensors.load_file`) while loading an SDXL checkpoint, or "Not enough free memory to load …" | Windows *commit* (RAM + page file) is full: a load needs ~2× the file size for a moment (native ROCm: 1.4×, 1.8× the first time in a process) and GPU allocations count too. Close big programs or enlarge the page file (System → Advanced → Performance → Virtual memory) |
| The laptop switches itself off during long generations (EventLog 6008 only, no bluescreen) | Sustained GPU load trips the laptop's protection → Settings → 🌡 Cool mode 1.5; a less aggressive power plan; a cooling stand |
| First generation of a session is slow | Normal: ZLUDA loads kernels per process (~1 min); on a new PC ~15 min once (empty zluda2.db) |
| Process won't exit | ZLUDA shutdown hang — close the window / `taskkill /F /T` the zluda.exe tree |
| "… is incomplete" / "isn't a valid .safetensors file" | Truncated/corrupt file (`model_manager.safetensors_problem()`) — re-download |
| Prompt weights seem ignored | Must go through `prompt_syntax.a1111_to_compel()`; Compel reads raw `(x:1.2)` as text |
| HF models land in `~/.cache/huggingface` | Something imported huggingface_hub before `config` set `HF_HOME` (app.py imports config before gradio) |
| Page stuck on "Loading…" | A Dropdown with `value=None` (see Conventions), or browser auto-translate |
| Accel-TE "Session creation failed" | No iGPU found or DML EP missing (`onnxruntime-directml`) |
| NPU tests skipped | Expected without the Ryzen AI SDK environment |
| `SyntaxError: source code string cannot contain null bytes` on start or in pip | A hard reset during an install left files full of zero bytes. Delete `python-rocm\` (or `python-3.12\Lib\site-packages`) and run the installer again |
