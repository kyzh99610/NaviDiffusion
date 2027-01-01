# Engineering log

Measurements, dead ends and the fix history behind the code. [`AGENTS.md`](../AGENTS.md) has the rules; this file has the reasons.
Entries describe the versions of their date: until December 2026 the app ran on Python 3.10 and Gradio 4.19.

## RX 9070 XT (gfx1201) on ZLUDA and HIP SDK 7.1 (2026-11-01)
therock_sdk has no gfx120x kernels, so `rocm_env.py` picks the system SDK 7.1 (56 gfx1201 rocBLAS kernel files; 6.4 not tried). ZLUDA v6 on it,
driver 26.10.1: `selftest_zluda.py` all checks pass, `smoke_gpu.py --sdxl` 11/11. The first picture of a cold ZLUDA cache took 688 s
(kernels compile), then an SD 1.5 384×512 10-step picture 1.2 s; SDXL 768×768 8 steps 6.7 s. `read_temp()` returns None on that desktop (no Windows
thermal zone), so pause-while-hot never waits. HIP lists the iGPU as device 1 ("Radeon 7", 12 GB shared); DirectML lists it first (0).
Under ZLUDA the checkpoint loads go over the read-only mapping too (2026-11-02, fresh processes): an SDXL load took 1.16× the file in commit against 2.15× for safetensors' own load, and the same picture with two LoRAs fused came out identical (max difference 0). Its first picture after a load takes ~5.5 GB more (load + picture ~2.0× the file either way), so ZLUDA keeps the 2.05 / 2.4 preflight factors; the lowest free commit of an SD 1.5 → SDXL switch went from 1.7 to 8.4 GB, of the Bridge from 1.0 to 3.4-4.4 GB. Every GPU handler of the native list ran through the real app under ZLUDA too (three fresh app runs, each job with its pictures), and an SDXL LoRA trains (6 pictures, 6 steps in 0.3-0.8 min, 8.5 GB allocated, lowest free commit 6.4 GB). After SmartSplit plus an SD 1.5 training, or after an SDXL training, the process keeps ~5 GB more and an SDXL load is refused until a restart (the message says so). That is a one-time cost of the first training in a process, not a leak: three SDXL trainings in one process (2026-11-03, after `cleanup()`, no live tensor left) kept +4.69, +4.64 and +4.68 GB of commit, about 2 GB of it the process's own heap and the rest outside torch's cache in the HIP runtime; clearing the cuBLAS workspaces and trimming the C heap gave back only 0.4 GB. It mattered under the old 35.5 GB commit limit, not with a larger page file.
AMD's HIP SDK bundle (AMD Software: PRO Edition 25.30.02.01) holds HIP SDK **7.1.0**, not 6.4, plus a 25.30 display driver. To keep a newer driver,
unpack it (`tar -xf`) and install only `Packages\Apps\ROCmSDKPackages\{SDKCore,RTCRuntime,LibrariesRuntime}\*.msi`.

## SDXL text encoders & progress
Under ZLUDA the TEs sit on the GPU and are encoded in fp16 (identical embeddings; the old per-prompt fp32 cast cost
~2.8 GB of VRAM and ~3 s on the first run). The fp32 cast is kept only for TEs on the CPU (DirectML backend).
SDXL step callbacks call `torch.cuda.synchronize()` so the progress bar and Stop track the real GPU position
(without it batch-2 832x1216 showed 20/20 at 24 s and finished at 55 s); SD 1.5 skips it (would cost ~4 %).

## Inpaint, face detail, checkpoint grid axis (`backend/detail_tools.py`)
- `inpaint_region()`: "only masked" inpainting — crop = mask bbox + padding (≥ native/2 unless `min_context=0`),
  scaled so the long side is 512 (SD 1.5) / 1024 (SDXL), the concrete `StableDiffusion(XL)InpaintPipeline.from_pipe`
  (cached as `sdp._inpaint_pipe`, shares the LoRA-fused UNet; `torch_dtype` passed), prompt embeds from the same
  builders as txt2img (Compel, chunks, CLIP skip / SDXL pooled), feathered paste-back. Measured: pixels outside the
  mask identical (Δ 0.00).
- `detect_faces()`: nagadomi lbpcascade_animeface (MIT, downloaded once to models/detectors/, SHA-256 pinned) +
  OpenCV's bundled Haar frontal-face cascade; overlapping boxes (IoU ≥ 0.3 or centre inside) → bigger one; boxes
  < 45 % of the main face's width are dropped (windows/buttons were detected as faces on an SDXL ship scene).
  Every box is **confirmed** (`_confirm_hits`: raw minNeighbors=0 hits on a crop enlarged to a ~160 px face; faces
  6–49, false 0–3 on 15 SDXL outputs; ≥ 4 kept). Auto mode confirms all boxes with the *anime* cascade — Haar found
  hands/chairs/bodies in anime images and confirmed them itself — and uses Haar-confirmed boxes only when nothing is
  anime-confirmed (photos). A 505 px false box used to set the size bar and hide 4 real grid faces. Turned heads are
  often missed.
- **YOLO anime face detector (2026-09-28)**: `deepghs/anime_face_detection` `face_detect_v1.4_n/model.onnx` (MIT,
  12 MB, SHA-256 pinned, ORT CPU ~50 ms). Output `(1, 5, anchors)` (cx, cy, w, h, score) → transpose, conf ≥ 0.55,
  cv2 NMS 0.5, same overlap / 45 % size rules. In auto / anime mode it is the only detector when available (no
  cascade fallback: that found lighthouses, water and leaves in pictures without people); photo mode and a missing
  model use the cascades above. Why: the LBP cascade found a test character's face (bangs over one eye) in 16 of 28
  generations (minNeighbors 2 → 27/28 but 8 false boxes that the hit-count confirmation couldn't separate); YOLO:
  28/28, both 4-face grids, no false boxes on 100 other outputs; anime faces score 0.81–0.88, fox photos 0.38–0.51
  (hence 0.55, not the model's own 0.278).
- **SDXL inpaint VAE encode (2026-09-28):** `StableDiffusionXLInpaintPipeline` encodes the crop itself and, since the
  SDXL VAE config has `force_upcast`, casts the *shared* VAE to fp32 first — with native convs a 512 px fp32 tile
  wanted a 1.12 GiB scratch buffer and **every face-detail pass failed with OOM** (3 GB free) once the YOLO detector
  made it run on every image. `inpaint_region` sets `force_upcast` to `sdp._vae_needs_fp32` for the call (fp32 VAEs
  get 256 px tiles) and restores config + tile sizes in `finally`. `_face_pass` used to report such a failure as
  "no faces found": it now prints the traceback and shows "Face detail failed on N image(s): …".
- **Hand detail (2026-09-30)**: `detect_hands()` = `deepghs/anime_hand_detection` `hand_detect_v1.0_s/model.onnx`
  (OpenRAIL, 44 MB, SHA-256 pinned, ORT CPU ~0.1 s), conf 0.45, overlap rule as faces, no size-vs-main rule (hands
  vary). On 32 outputs ~90 % of boxes were hands (gloved ones too); **ship turrets scored 0.78** — neither the distance
  to the face (real hands reach 4.6 face heights; the turrets were at 1.4) nor a zoomed second look (turrets 0.67–0.83,
  some gloved hands 0.0) separates them, so the pass relies on low denoise: on a battleship-deck scene and a
  no-humans battleship scene no turret was boxed/changed. `hand_detail()`: rounded-box mask (+12 %, an ellipse clips
  fingertips), crop ≈ 2.2× the hand, seed + 101 + n, runs **before** the face pass. SDXL ~25 s per hand, SD 1.5 ~5 s. UI: "✋ Also re-draw hands" + "Hand denoise" (default 0.35) in the face accordion;
  extra keys `hd_on` / `hd_denoise` appended after `cfg_rescale` everywhere (positional API: 38 args); record
  `hand_detail {denoise}`, A1111 "Hand detail: denoise X". It cleans up fingers; it can't reliably fix a finger count.
- **Follow-ups (2026-10-03):** `face_detail(size_aware=True)` → `size_aware_denoise()`: faces ≤ 60 px get ≥ 0.55,
  ≥ 110 px the slider's value, linear between, never above max(slider, 0.65) (measured: a ~50 px face gained more at 0.65
  than at 0.35, a ~115 px face the same; 0.8 can change who the face is). 🖌 Inpaint runs the Steps value at every denoise
  (`app._inpaint_steps`, A1111's way; before, 0.75 ≡ 0.8 at 12 steps). `ImageFile.LOAD_TRUNCATED_IMAGES` is now **False**:
  a truncated upload errors instead of decoding to a half-black input; `read_image_metadata` falls back to the text chunks.
  Card profiles carry `eye_detail`.
- **Eye detail (2026-10-03)**: `detect_eyes()` = `deepghs/anime_eye_detection` `eye_detect_v1.0_s/model.onnx` (OpenRAIL,
  44.6 MB, SHA-256 pinned; a hand-placed copy `models/detectors/anime_eye_detect_v1.0_s.onnx` is used first), conf 0.4, run
  on each **face crop** (+25 %): on a 2× full-body picture the whole-image run found 1 eye of 2, the crop both. Boxes kept:
  width 6–50 % of the face, centre in the face above 80 % of its height, ≤ 2. `eye_detail()`: one inpaint per face over both
  eyes, seed + 211 + n, evenly spaced sampler, runs **after** the face pass. **`colour_guard()`**: brightness from the redraw
  everywhere, Lab colour only inside the eye boxes on pixels that were already colourful — grey bangs over an eye, lids and
  skin keep their colour (grey pixels around the eyes that gained colour: 1.0–1.2 % without the guard, 0.2–0.8 % with it,
  on 5 anime test pictures). 0.25 fixes a malformed eye under bangs, 0.45 adds stray sparkles → default **0.3**. At
  832×1216 an eye is ~45 px, so the pass fixes shape; after a 2× upscale it draws pupils. SDXL ~12 s per face. Extra keys
  `ed_on` / `ed_denoise` after `hd_denoise` (positional API: 40 args); record `eye_detail {denoise}`.
- **Detail passes use the evenly spaced sampler** (`sampling.uniform_variant`: DPM++ 2M Karras/AYS → DPM++ 2M, Euler
  AYS → Euler, DPM++ SDE Karras → DPM++ SDE). With the real Karras / AYS schedules (since the sampler fix) img2img
  starts at much lower noise, so face detail at 0.35 hardly changed a face: SDXL, same image, face 9.7/255 and hand
  9.0 (AYS) vs 16.3 / 21.3 (plain DPM++ 2M); after the change AYS gives 14.1. Pixels outside the face/hand zones:
  exactly 0 (SDXL is deterministic now). Face-detail images made before 2026-09-30 re-generate slightly differently.
- Face detection audit (2026-09-30): 400 outputs → 391 one face, 3 real two-face images, 6 none (blurred / faceless
  / turned away); boxes tight on 24 sampled. Hard cases (SD 1.5): back view, profile, hand over face, upside-down
  (refined upside-down, correct), extreme close-up, tiny far figure, 2girls (2), head out of frame (the visible chin
  is boxed — harmless), sunglasses, eyes closed, mirror selfie: all correct; no-humans scenery 0 faces / 0 hands.
- **CPU VAE decode is always tiled (SDXL):** the untiled fallback of 832×1216 needed several GB of extra RAM next to
  the ~10 GB the app holds with a LoRA snapshot and crashed the process (0xC0000005 in `alloc_cpu`).
- `face_detail()`: per face an elliptical mask (face + 15–20 % margin), crop ≈ 2× the face, denoise 0.4 →
  small faces redrawn at ~native/2 px. SD 1.5 full-body 512×768: 1 face in 5.9 s, 1.8 % of pixels changed.
- Generate tab: "✨ Face detail" runs after hires fix on txt2img *and* img2img results; "🖌 Inpaint" accordion
  (gr.ImageEditor, `app._editor_parts()`), record mode "inpaint" + `inpaint_padding` (not recreatable without the
  source + mask). X/Y grid "Checkpoint" axis: values matched to local file names; each switch goes through
  `_ensure_model` and re-syncs LoRAs.

## Samplers, AYS, PAG, FreeU, v-prediction (`backend/sampling.py`)
- **"Karras" is real now.** Until 2026-09-28 `_load_scheduler` built `DPMSolverMultistepScheduler` without
  `use_karras_sigmas`, so "DPM++ 2M Karras" (the default) and "DPM++ SDE Karras" were the plain samplers — not what
  A1111 / Civitai metadata means. `SCHEDULERS` maps each name to (class, options); `make_scheduler()` drops options a
  previous scheduler left in the config (`use_karras_sigmas`, `algorithm_type`). Records are `format: 2` since; a
  format-1 record's "DPM++ 2M Karras" / "DPM++ SDE Karras" restores as "DPM++ 2M" / "DPM++ SDE" (`LEGACY_NAMES`),
  A1111 text keeps meaning real Karras. New: DPM++ 2M, DPM++ 2M SDE Karras, DPM++ 2M AYS, DPM++ SDE, Euler AYS.
- **AYS** (NVIDIA Align Your Steps, diffusers `AysSchedules`): exact 10-step tables for SD 1.5 / SDXL, other counts
  interpolated log-linearly in sigma and mapped back to strictly decreasing timesteps. Implemented by wrapping the
  scheduler instance's `set_timesteps`, so img2img / hires / inpaint (strength slicing) need nothing else. Character
  grid (illustriousA, 832×1216): AYS 10 steps ≈ the 25-step images, plain DPM++ 2M at 10 is soft; 12 AYS steps = 17 s
  denoise vs ~35 s for 25 Karras steps.
- **`run_pipe(sdp, pipe, kind, **call)`** — every txt2img / img2img / inpaint call of both pipelines goes through it:
  `sdp.boosters` (set by `do_generate`, reset to `{}` in its `finally`, so Bridge / Inpaint buttons don't inherit
  them) → PAG (`StableDiffusion[XL]PAG[Img2Img]Pipeline.from_pipe(pag_applied_layers=["mid"])`, cached per UNet in
  `sdp._pag_pipes`, dropped in `_unload`), FreeU (`unet.enable_freeu`, off again in `finally`), CFG rescale
  (`guidance_rescale`, only passed when the pipeline class accepts it — SD 1.5 img2img / inpaint don't). PAG swaps
  attention processors on the shared UNet and diffusers restores them only at the end of a run: `run_pipe` restores
  them in `finally` (a Stop mid-PAG left the next plain run broken otherwise; measured Δ 0.00 after the fix).
  Timings (12 AYS steps, 832×1216): plain 17 s, PAG 2.5 29–34 s (batch 3 instead of 2), FreeU 22 s.
- **FreeU under ZLUDA:** its Fourier filter needs cuFFT → `CUFFT_NOT_SUPPORTED`. `_patch_fourier_filter()` wraps
  diffusers' `fourier_filter` (looked up as a module global by `apply_freeu`): after the first failure the FFT runs
  on the CPU (small skip tensors, +30 % time).
- **FreeU factors are tuned for anime checkpoints**, not the paper's: SDXL b1 1.05 / b2 1.1 / s1 0.95 / s2 0.8,
  SD 1.5 b1 1.1 / b2 1.2 / s1 0.9 / s2 0.6. Measured on illustriousA (same seeds, 12 AYS steps): the paper's SDXL values
  (1.3/1.4/0.9/0.2) took mean saturation 63 → 135, clipped 10 % of pixels (vs 2 %) and bent the composition; the
  chosen ones 83 / 5.5 % and 92 / 2.0 % on two seeds. Stacking paper-FreeU + PAG + hires gave burned images.
- **Hires fix runs its second pass without PAG** (`do_generate` sets `pag=0` around `_hires_pass`): PAG shapes the
  composition in the first pass; in the 1248×1824 pass it cost ~130 s instead of ~80 s and peaked at 10.9 of 12 GB
  (batch 3). The record still lists the PAG scale (it describes the first pass).
- **V-prediction:** `detect_prediction()` reads the safetensors header — `v_pred` / `ztsnr` marker keys (NoobAI),
  `modelspec.prediction_type`, or "vpred" in the file name — and `configure_prediction()` sets
  `prediction_type=v_prediction`, `rescale_betas_zero_snr`, `timestep_spacing=trailing`. Pass them to `from_config`
  as **keyword arguments**: overrides inside the dict are reset by the config's hidden `_use_default_values`. With
  zero-terminal SNR, Karras / AYS are skipped (sigma_max is infinite). CFG rescale 0 = auto → 0.7 for v-pred. No
  v-pred checkpoint is installed here, so this path had unit tests only until 2026-11-03, when it ran end to end on the GPU through a hard link named `*_vpred.safetensors` to an ordinary SDXL checkpoint: detection, `v_prediction` / zero-terminal SNR / `trailing`, CFG rescale auto 0.7, Karras and AYS dropped, five samplers finish. A model that isn't v-pred draws meaningless pictures that way, so picture quality is still unchecked.
- UI: "🎚 Quality boosters" accordion; X/Y axes "PAG scale", "CFG rescale"; A1111 text "PAG scale: …",
  "FreeU: on", "CFG rescale: …"; restore sets them (off when the record has none). The grid title leaves out the
  base seed / checkpoint when that is an axis.

## Danbooru tags (`backend/danbooru_tags.py`)
WD14's `selected_tags.csv` (~8,100 general + ~2,750 character tags with post counts; ~300 KB via hf_hub_download —
fetched in the background the first time someone types, never from the token counter). Autocomplete chips under the
prompt for the tag being typed (text after the last comma; `prompt_txt.input`, `trigger_mode="always_last"`),
brackets escaped on insert. "Did you mean": `difflib` cutoff 0.88 against general tags with the same first letter
(~9 ms for 13 tags, lru-cached) — only near misses ("long haired" → long hair, "thigh highs" → thighhighs); the tag
still being typed, quality tags, names and free text are left alone. Shown in the token counter;
"💡 Fix Danbooru spellings" applies them keeping weight syntax. Danbooru calls silver hair "blonde hair" (alias),
the list has no aliases.

## Anime helpers: wildcards, character cards, WD14 tagger, family quality tags
- **Wildcards** (`backend/wildcards.py`): `{a|b}`, `{2$$a|b|c}`, `{3::a|b}` (weight), `__name__` = random line of
  `ImageGenApp/wildcards/name.txt` (shipped SFW starters: outfit, pose, expression, background, hair, eyes, lighting,
  camera) or `models/wildcards/` (user; first dir wins; sub-folders `__a/b__`). Innermost group first, ≤ 20 rounds (a
  self-referencing file stops there), `{tag}` without `|` and `\{…\}` stay literal, unknown `__x__` stay and are
  reported. RNG = `random.Random(f"wildcards:{seed}")` per image. `do_generate` (so Auto-Loop and the X/Y grid too)
  splits a dynamic prompt into batch-1 calls with seed, seed+1, … and records `prompt_template` /
  `negative_template` next to the resolved prompt (restore uses the resolved one). `split_tags` treats `{}` as
  brackets. The Bridge doesn't resolve them.
- **Character cards** (`backend/character_cards.py`, `settings/characters/<name>.json`, gitignored): checkpoint / VAE
  / ≤ 3 LoRAs by **file name** (found again with `list_checkpoints()` etc.), `tags`, named `outfits`, optional
  negative, size, CFG, steps, sampler, CLIP skip; `clean_card()` drops anything else. `card_from_lora()`: Civitai
  triggers + 🗝 likely triggers + body tags (hair/eyes/… ≥ 60 % coverage) + `1girl`/`solo` when ≥ 60 %; every
  multi-tag Civitai trigger prompt minus those tags = one outfit, named after its clothing tags. Build refuses to
  overwrite an existing card; Save keeps the card's outfits and stores the whole prompt as its tags.
- **WD14 tagger** (`backend/wd_tagger.py`): SmilingWolf/wd-vit-tagger-v3 (Apache-2.0, `model.onnx` 378 MB via
  hf_hub_download into `.hf_cache`), ORT **CPU** (0.8 s warm, doesn't touch VRAM). Input: RGBA on white, padded
  square, bicubic 448, **BGR** float32 0–255 NHWC. General ≥ 0.35, character ≥ 0.85, rating kept apart; `_` → space
  except kaomoji, brackets escaped. Used by 🏷 Interrogate (img2img accordion, PNG Info) and Train LoRA "Auto-Tag
  All (WD14)" (trigger first). Gradio 4.19's `gr.Progress` raised "list index out of range" when called from an API
  request before the first step — progress calls are wrapped (`_say`).
- **Family quality tags** (`app._family_quality`): Illustrious/NoobAI get `masterpiece, best quality, amazing
  quality, very aesthetic, absurdres` + `worst quality, low quality, bad quality, lowres, bad anatomy, jpeg
  artifacts, signature, watermark`; Pony `score_9, score_8_up, score_7_up` + `score_4, score_5, score_6`; each side
  only when none of that family's markers is there.
- Face detail runs ~half the main steps (`ceil(max(10, steps × 0.5) / denoise)`): SDXL A/B at 1024² — 0.8× (~22
  effective steps) ~45 s per face, 0.5× (~14) ~28 s, faces no worse.

## Saved settings, format 2
`_save_generation_settings(…, model, vae, lora_slots, auto_quality, extra, example)` stores what the UI shows (not the
loaded model): checkpoint, VAE, the 3 LoRA slots with weights, auto-quality, every `_clean_extra` key, and the file
name of the selected gallery image (`example_image`). Load restores all of it (LoRAs matched by file stem; old files'
`loras` names + optional `lora_weights` still fill the slots) and `settings_dd.change` shows the example image. The
`_EXTRA_KEYS` order must match `_settings_extra` (the 17 extra controls).

## Outfit batch, History tab, SD detail pass, trainer CLIP skip (2026-09-30, from the audit's suggestions)
- **🎴 Generate every outfit** (`do_card_batch`, a `gpu_job` generator): card outfits × N seeds with the *current*
  UI settings (press 🎴 Load first), `card_prompt(card, outfit, scene)` per row, the same seeds per outfit, contact
  sheet via `_xy_grid`. Resume index `outputs/card_batches/<card>.json`: sha1(settings + prompt + seed) → file;
  reused when the file still exists. Measured: 2 outfits × 2 seeds 78 s, rerun 1 s.
- **🗂 History** (`backend/history.py`, `_build_history_tab`): index `settings/_history_index.json` keyed by name +
  mtime from an *unloaded* `Image.open` (decoding every PNG took 61 s for 2155 files, text chunks 7.7 s), favourites
  `settings/_favourites.json`, JPEG thumbnails `outputs/.thumbs/`. "Open in PNG Info" sets `png_input` and switches
  to the `pnginfo` tab (its Send to Generate does the restore; programmatic image sets don't fire `.upload`).
- **✨ SD detail pass** (`detail_tools.tiled_detail`, Upscale tab): tiles of native size (512 / 1024), overlap ≤ 96 px,
  shifted inwards at the edges, per-tile seed + k, linear blend ramps only on inner edges, plain sampler variant.
  Uses the image's own prompt / seed / CLIP skip from its metadata. SD 1.5 512×768 → 1024×1536 (6 tiles): 25 s, no
  seams, no extra faces at 0.3.
- **Trainer:** `TrainingConfig.clip_skip` (default 2, SD 1.5 only) trains on `final_layer_norm(hidden_states[-2])`
  — the tensor Compel's PENULTIMATE_HIDDEN_STATES_NORMALIZED gives at generation; LoRA metadata now carries
  `ss_tag_frequency`, `ss_dataset_dirs`, `ss_num_train_images`, `ss_sd_model_name`, `ss_clip_skip`, so the app's
  own LoRAs get keyword chips and coverage.

## Hires fix, variations, CLIP skip, X/Y grid, batch folders
- **Hires fix** (`app._hires_pass`): txt2img at the entered size → `_upscale_to()` (Lanczos, or Real-ESRGAN ×2/×4 then
  Lanczos) → `sd.img2img(strength=denoise, steps=ceil(hires_steps/denoise))` with each image's own seed. Long side capped
  at 1536 (SD 1.5) / 2048 (SDXL). SDXL 832×1216 → 1248×1824 peaks at 10.1 of 12 GB, ~60 s for 12 steps. The img2img
  passes overwrite `sd.last_seeds` — restored afterwards. Record: `width/height` = first pass + `hires{scale,denoise,
  steps,upscaler}`; A1111 text "Hires upscale/steps/upscaler" + "Denoising strength" (= hires denoise, which
  png_info moves out of `strength`).
- **Variations** (`sd_pipeline.variation_latents`): the pipeline's own first noise (same generator → strength 0 is
  bit-identical) slerped toward `var_seed`'s noise, passed as `latents=`. The slerp runs on the **CPU**: acos/sin on
  the GPU made ZLUDA compile new kernels (a batch of 3 took 154 s instead of ~25 s).
- **CLIP skip** (SD 1.5): Compel `PENULTIMATE_HIDDEN_STATES_NORMALIZED`; the string fallback passes diffusers
  `clip_skip=1` (diffusers counts from 0). SDXL already uses the penultimate layer.
- `app._clean_extra()` sanitises all of these; `_plan_extra_updates()` restores them (drop into img2img / PNG Info).
- **X/Y grid** (`do_xy_grid`, `_xy_values`, `_xy_grid`): ≤ 48 cells, fixed seed, each cell via `do_generate` (saved
  with its record) + a labelled grid PNG. LoRA-weight axis re-syncs LoRAs per value and restores slot 1 afterwards.
- **Batch folders**: Upscale tab (`do_upscale_folder` → outputs/upscaled_<folder>/) and Watermark tab
  (`do_remove_folder`: auto-detect + chosen method; images with nothing found are copied → outputs/cleaned_<folder>/).
  `_carry_params()` keeps the source's parameters + imagegen record in both, and in the single-image remover.
- **LaMa** (`watermark_remover.inpaint_lama`): one 512² ONNX run per separate region, square context crops
  (mirror-padded, never stretched — a wide bottom caption squeezed into a square came back as a grey smear),
  feathered blend where the mask touches the crop/image edge (seamlessClone washes to grey there). OCR boxes are
  widened by ~1 character so "©"/"@" next to the text are removed too.

## Prompt weights & colour bleeding (2026-09-30)
Report: on another (NVIDIA) PC, background colours bled hard into the character on every model. Measured here with a
bleed metric (scratch `bleach_metric.py`: YOLO face box → hair band; projection of the hair's Lab a/b onto the image
border's colour direction), a grey-haired test character in a white dress, 5 strongly coloured scenes, same seeds:
- **App features are not the cause** (an SD 1.5 anime checkpoint, vs base): PAG 2, FreeU, CFG rescale 0.7, AYS 12, hires
  1.5×/0.45, face detail 0.4 all within ±1; auto-quality tags off: background chroma +7, hair +0.9.
- **Prompt weights were.** Compel applies `(tag:w)` as `empty + (z − empty)·w` with no renormalisation; A1111's
  default "Original" emphasis multiplies the token embeddings by w and rescales the chunk to its unweighted mean.
  Scene tags at 1.3 / 1.5: hair bleed +15.3 / +24.7 (face +8.7) with Compel vs **+2.9 / +5.6 (face +0.3)** with A1111
  maths on SD 1.5; SDXL (wai) +5.9 vs +2.7. Civitai prompts are written for A1111, so weighted colour / lighting /
  background tags hit ~2–5× too hard. `prompt_syntax.EMPHASIS` (default **"a1111"** until 2026-11-03, **"a1111_normkeep"** since: see below) patches Compel's
  `EmbeddingsProvider.get_embeddings_for_weighted_prompt_fragments` (per 77-token chunk, per text encoder; unit
  weights fall through to Compel unchanged); Settings → "Prompt weights" switches to "compel" (saved in
  `settings/_prefs.json`, applied at start). Records carry `emphasis`; A1111 text says `Emphasis: Compel` only for
  Compel; restore notes a mismatch when the prompt has weights (records without the field = Compel, the old behaviour).
  The SDXL embedding cache key includes the mode (it served the other mode's embeddings once).
- **Norm-keep (2026-11-03, the laptop's finding, redone on the RX 9070 XT bench):** A1111's rescale keeps the chunk's mean *value*,
  and on SDXL's first encoder (CLIP-L) that mean sits near zero, so the factor swings with the content: on a lab preset (laptop,
  CPU) the weighted tokens of one chunk came out ×0.57 and the plain ones beside them ×0.38, a whole other chunk ×1.55–1.76, while
  CLIP-G stayed at ×1.1–1.3 / ×0.74–0.85. A1111 rescales each encoder alone too, so this is A1111's own behaviour, not a port error.
  In a GPU A/B on the laptop (60 pictures, 4 seeds, SFW, rated blind) a chunk of five rain phrases at 1.48–1.56 with
  `(wet hair strands clinging to cheeks:1.54)` drew blobs growing out of both cheeks in 7 of 8 pictures with A1111's maths and in 1 of
  8 with Norm-keep, and a probe tag's WD14 score rose +0.48 from 1.0 to 1.5 under Norm-keep against +0.15 (not significant) under
  A1111. **Norm-keep** (`a1111_normkeep`, `prompt_syntax.rescale_chunk`) multiplies the same way and rescales the chunk so its
  tokens keep their mean L2 norm: a weight lifts its tag over the tags beside it (in the suite's toy encoder a tag at 1.4 comes out 1.4× the rest of
  its chunk) and the chunk keeps its strength on both encoders. Settings → Prompt weights: Norm-keep (default) / A1111 (old) /
  Compel; `emphasis_mode()` maps names, labels and saved prefs (`"a1111"` stays the old maths, so old prefs and records mean what
  they did; an unknown value is the default). The record carries `emphasis`, the A1111 text says `Emphasis: Norm-keep` (or
  `Compel`; no line = A1111's maths, as for A1111 / Forge pictures) and PNG Info reads both back; restore names the mode when the
  prompt has weights. The saved pref is not applied under `IMAGEGEN_TESTS` (the suite runs on the default). A user whose
  `_prefs.json` already says `"a1111"` (the old default, saved by the Settings radio) keeps the old maths until they switch.
  **Measured on the RX 9070 XT (native ROCm, 2026-11-04):** an Illustrious checkpoint with two character LoRAs at 0.5, base pictures
  only, the same seeds through the real app in each mode (116 pictures; each record names its mode). On 12 saved settings × 3 seeds
  (most weights 1.1–1.2) the two modes draw the same picture with small changes in the details (mean 19.6/255), identity equal (CCIP
  paired 0.000 ± 0.003), and rated blind 33 of 36 pairs were ties. Three of those settings carry two tags at 1.7: there A1111 left the
  weighted tokens at ×1.76 on CLIP-L against ×1.57 with Norm-keep, and those tags came out a little weaker with Norm-keep (WD14 0.79 →
  0.66, lower in 8 of 9 pairs). The laptop's failure did not reproduce: a chunk of five phrases at 1.48–1.56 with one on the cheeks drew
  no blob in 32 pictures in either mode, and a probe tag rose about as much from 1.0 to 1.5 in both (WD14 +0.17 with A1111, +0.14 with
  Norm-keep, 8 of 8 seeds each), although the rescale differed as on the laptop (that chunk's weighted tokens ×1.61 on CLIP-L with
  A1111, ×1.19 with Norm-keep; its tags came out stronger with A1111, WD14 rain 0.87 against 0.76). A first chunk with most tags at
  1.2–1.4 was not shrunk here (×0.84 plain / ×1.12 weighted with A1111, ×0.85 / ×1.13 with Norm-keep; identity +0.013 with Norm-keep,
  6 of 6). So the swing is real but drew no defect on this checkpoint; Norm-keep mainly applies very high weights less hard.
  **The same day, heavily weighted settings through the full chain** (eight saved settings with most tags at 1.1–1.45 and a few at
  1.58–1.8, two Illustrious-family anime checkpoints, each with its own hires 1.5× + face + hand + eye passes, 3 seeds, 48 pictures):
  with A1111's maths two of the eight drew no picture at all in any seed (a grey wash, or a red field with a yellow blob; no face
  found), with Norm-keep all 24 were the character (CCIP 0.905–0.933). On the other six the modes were alike: identity equal (0.919
  against 0.922), rated blind 11 of 18 ties, Norm-keep better in 5, A1111 in 2. A text-encoder scan of 238 saved settings put every
  Norm-keep chunk factor between ×0.63 and ×1.0, while A1111's ranged from −9.3 to ×108 (25 settings had a chunk below 0.5, above 2
  or negative). The scan shows the risk but does not predict a broken picture: it flagged one of the two that broke and three that
  drew fine. A tag pair written at 1.7 for A1111 got its old strength back at 1.8 under Norm-keep (WD14 0.79 at A1111 1.7; 0.66 /
  0.81 / 0.82 / 0.85 at Norm-keep 1.7 / 1.8 / 1.9 / 2.0, 9 pictures each; 1.9 and 2.0 went past the old look). A base picture of
  each of 122 saved settings on four Illustrious-family checkpoints then drew normally under Norm-keep (no blank, flat or abstract
  frame; the only two-face pictures came from two-view sheets that ask for two).
- **BREAK** between the subject and the scene tags: my hair-band metric said SDXL −19 %, but the second session's
  subject-only metric (U2-Net mask + WD14) found the hair tint unchanged (+0.2) and background chroma −12 % — BREAK
  mostly tones the scene down; it is not a bleed fix. Same metric confirmed the weights result: tags at 1.5 under
  Compel took P(blonde hair) 0.76 → 0.27 and P(green eyes) → 0.55; A1111 maths 0.68 / 0.73.
- **VAE family** (`model_manager.vae_family`): SD 1.5 and SDXL VAEs have identical shapes, so an SD 1.5 VAE on SDXL
  loaded silently and decoded garbage. `quant_conv.bias` norm ≈ 43.8 for every SDXL VAE (base/Pony/IL/NoobAI), 4.4–6.4
  for SD 1.x — read from the header offsets only (mmapping a 6 GB checkpoint hit the commit limit with the app up).
  `app._effective_vae()` uses the checkpoint's own VAE for a mismatch and warns in the load status.

## Stop in multi-image jobs, UniPC, SDXL samplers, identity check (2026-10-01)
- **Stop in multi-image jobs:** `do_generate`'s `finally` no longer clears `_generation_abort` — a Stop during a
  hires / hand / face pass was cleared with that image and the outfit batch / X/Y grid carried on. Every top-level
  run (`do_generate_ui`, Auto-Loop, X/Y, outfit batch, Inpaint, Bridge, Upscale) clears it when it starts. Auto-Loop
  ends on Stop instead of reporting "no images".
- **Outfit batch:** with seed −1 and "Skip pairs" the random base seed is kept in the resume index (`__pending__`,
  keyed by settings + card + scene + seeds) until the batch completes, so a rerun after a Stop finds its pairs; an
  image whose post pass was stopped ("saved the images from before it") is shown but not recorded as done.
  Afterwards `backend/identity_check.py` (WD14, CPU, only when the model is already cached) flags images whose hair /
  eye colour from the card's tags scores < 0.35 (curated images average 0.85 / 0.87).
- **History:** missing / damaged files get a placeholder tile (`_unreadable.jpg`) — skipping them shifted every later
  tile's click target.
- **UniPC** failed on every model: `torch.linalg.solve` needs `cublasSgetrsBatched` (NOT_SUPPORTED under ZLUDA);
  `sampling._patch_linalg_solve()` moves the tiny solve to the CPU after the first failure.
- **LMS / PNDM / Heun garble SDXL** (iridescent noise on faces / fabrics; SD 1.5 fine) — cause found and fixed
  2026-10-02 (see "LMS / PNDM on SDXL …" below); Heun was only grainy.
- `danbooru_tags.did_you_mean` leaves qualified tags alone ("gold star hair ornament" isn't a typo of the
  bare tag); `card_from_lora` keeps hair accessories from 50 % coverage (a character LoRA's star hair ornament: 58 %);
  img2img ticked without an image says so.
- Restore round trips: SDXL 832×1216 max 1/255, SDXL hires ~0.26/255 between runs, SD 1.5 ~1/255.

## LMS / PNDM on SDXL, commit preflight, card profiles, ⭐ rating, inpaint sampler (2026-10-02)
- **LMS / PNDM garbled SDXL pictures** (iridescent speckles on eyes, hair, fabrics). Both are 4th-order Adams–Bashforth
  methods, stable only while a step shrinks sigma by < ~30 %; every schedule ends with bigger steps, where model noise is
  amplified ~20× (latents ±6 instead of ±3.6, identical with the fp32 VAE — the decoder was never the cause), and on some
  SDXL-family checkpoints (a NoobAI merge) the order-3/4 steps in the middle left hue noise with latents of normal size.
  `sampling._lms_lower_order` / `_plms_lower_order`: the last steps drop to order 3, 2, 1, img2img starts at order 1, and
  SDXL-family pipelines never go above order 2 (SD 1.5 keeps 4). Checked on Illustrious, NoobAI and Pony checkpoints. Heun was
  never garbled, only grainier; PNDM stays the grainiest — the Generate note says "more grain" for PNDM / Heun on SDXL.
- **Commit preflight:** a checkpoint load needs ~2.05× the file size in Windows commit (RAM + page file) for a moment, 2.25×
  the first time in a process, and under ZLUDA GPU allocations count too. With too little free the process died with an
  access violation in safetensors' `load_file`; `model_manager.commit_problem()` now refuses the load with a message (close
  big programs or enlarge the page file).
- **Per-checkpoint profiles in character cards:** `profiles` = {checkpoint file → LoRAs + weights, CFG, steps, sampler,
  CLIP skip, negative, size, VAE, PAG, FreeU, CFG rescale, face / hand detail}. 🎴 Load applies the profile of the checkpoint
  selected in the Generate tab (and keeps that checkpoint); "📌 Save as this checkpoint's profile" stores the current setup.
- **⭐ rating for the outfit batch** (`backend/image_score.py`, CPU, cached models only): one face / ≤ 2 hands (YOLO, the boxes its second look confirms), the
  card's hair / eye colours and hair accessory on the 2.4× head crop (WD14), colour specks; n/5 on each contact-sheet tile.
  On hand-labelled test pictures the accessory check separated the right hair ornament from a look-alike clip with AUC 0.99.
- **Upscale tab** keeps the source's `imagegen` record (`_carry_params`), so upscaled / SD-detail pictures restore with
  their boosters.
- **Inpaint runs the evenly spaced variant of the sampler** (like the face / hand / tiled passes): AYS 12 at denoise 0.95
  started at σ 7.4 (evenly spaced 9.1), at 0.75 at 2.9 (4.1), so big flat colours couldn't change. Small things (a hair
  ornament ~0.9, an expression ~0.5) work; a whole-outfit recolour works better as same seed + edited prompt, and 1.0 over a
  body-sized area draws a new person. The Bridge names the SDXL LoRAs its stage 2 used (whatever the Generate tab applied).
- Measured on a character card (four SDXL checkpoints, ~480 pictures, scored): the recipe sat on a plateau — CFG 5 vs 6, LoRA
  weight 0.9 vs 0.75 and Euler a vs AYS 12 were not better on fresh paired seeds. Costs: weights ≥ 1.3 on eye tags, a
  non-native aspect (768×1344), CFG rescale ≥ 0.5, PAG 3. Variation strength 0.1 already moves the picture (|diff| ~25/255).

## LoRA re-apply after a switch, offline LoRAs, commit factor, inpaint sweet spots (2026-10-02)
- **LoRAs were not re-applied after a checkpoint switch** (since 2026-09-28): `app._ensure_model` puts the old LoRAs back with
  `_reload_all_loras()` directly, but on a freshly loaded model the restore snapshot had never been started, so the call failed
  (`'NoneType' object has no attribute 'has'`) and left unfused PEFT layers in the UNet; the next Generate's `_sync_loras`
  papered over it. Both pipelines now start the snapshot there when it is missing.
- **No LoRA loaded with `HF_HUB_OFFLINE=1`**: diffusers refuses to guess the `weight_name` of a local file offline; both
  pipelines pass `weight_name=Path(path).name` (works online too).
- **Commit factor for the first load of a process** 2.25 → **2.4** (measured 2.13–2.30× on 6.62 GB SDXL files; 2.25 let a
  15.2–15.6 GB load start with 14.9 GB free). Later loads 1.17–1.95× (factor 2.05 stays). Same checkpoint + seed through every
  route (Generate, cold load, switch, X/Y cell, batch): bit-identical (max 1/255).
- **Inpaint sweet spots** (evenly spaced sampler): swapping a small object (a hair ornament) ~0.95 (0.9 can leave the old
  outline), an expression 0.5 deepens a smile / 0.8 opens a mouth, a garment recolour can't be done (same seed + edited prompt).
  Only `int(steps × denoise)` steps run, so at 12 steps 0.75 ≡ 0.8 and 0.85 ≡ 0.9. Pixels > 48 px outside the mask unchanged.
- **Hard scenes:** the face pass helps in proportion to how small the face is — none at ≥ 25 % of the picture width, 0.35 is
  enough for full body, 0.5–0.65 for a tiny figure in a wide shot; the hand pass only sharpens texture. Two character LoRAs in
  one picture merge the characters (BREAK makes it worse); use the LoRA for one character and tags for the other.

## Eye recipe, ✨ Polish, card identity (CCIP), 🌡 cool mode (2026-10-03)
- **Eye pass:** redraws with its own eye-only prompt (quality + subject + eye / gaze / expression tags + "detailed eyes, beautiful
  detailed eyes, eyelashes, detailed pupils, iris detail, round pupils"; "slit pupils, cat eyes" in its negative unless the prompt
  names a pupil shape), default denoise 0.4. Measured on six SDXL-family checkpoints (42 pictures): eye detail ×1.11 over the old
  pass, neutral to +12 % over the untouched picture, colour bleed ~0, closed eyes stay closed. "Sparkling eyes / eye highlights /
  limbal ring" drew star sparkles, "detailed pupils" alone drew slit pupils — both left out. **Skipped on Pony-family checkpoints**
  (it softened one by 28 % at every denoise; the result line says so). Real pupil detail needs more pixels (a 2× upscale: +24…54 %).
  `detect_eyes` accepts a second eye from score 0.25 (the far eye of a three-quarter view).
- **NaN guard:** a VAE stored in bf16 (a NoobAI checkpoint) overflowed the fp16 encode of the face / eye / inpaint pass → every latent
  NaN → black patches; `inpaint_region` retries once in fp32, remembers it, and never pastes NaN.
- **Face rule re-measured:** faces ≤ 100 px get ≥ 0.55, ≥ 150 px the slider, linear between (90–130 px faces: +0.21 identity at 0.55).
- **✨ Polish** (`backend/polish.py`, dropdown above Hires fix): Portrait / Cowboy shot = eyes only, Full body = hires 1.5× + eyes,
  Wide shot = hires 1.5× + face + eyes; Auto reads the framing tags. Measured: at full body, hires + eyes beat the face pass
  (identity 0.937 → 0.967) and the face pass on top of hires added nothing; at cowboy framing nothing in the chain moved identity.
- **Card identity** (`backend/ccip.py`, `backend/identity_score.py`): "🧬 Learn the look" stores the centroid of CCIP features
  (anime character re-identification, 150 MB, OpenRAIL, downloaded on first use) of ≥ 3 reference head crops (faces ≥ 100 px)
  plus their own spread; the outfit batch's ⭐ rating flags a face more than 2 spreads below. Scene-invariant (night / neon /
  sunset / poses as close as daylight portraits); a different girl is always flagged, a look-alike with the same tags in up to
  ~1 of 5, another character with the same tags up to ~1 of 3 — a warning, not a verdict. WD14's tagger feature was tried first
  and dropped (outfit / scene dominated it).
- **🌡 Cool mode** (Settings, `settings/_prefs.json` `cool`, off by default): `run_pipe` wraps `callback_on_step_end` and pauses
  factor × the step's real GPU time after every step (≤ 0.25 s slices, Stop ends a pause). A laptop RX 6800M (no power limit in
  Adrenalin) powered off under minutes of full load; 1.5 kept long runs alive. Check: same picture (max 1/255), 22.4 → 37.6 s,
  run mean thermal zone 92.4 → 89.1 °C.
- X/Y axes "Face denoise" / "Hand denoise" / "Eye denoise"; `TEST_ONLY=<regex>` runs part of the suite.

## Laptop heat: pause while hot, cool-mode measurements, smaller fixes (2026-10-04)
- **🌡 Pause while hot** (`backend/thermal.py`, Settings, pref `thermal_limit`, 0 = off): `read_temp()` reads the hottest
  `\Thermal Zone Information(*)\Temperature` via PDH (ctypes, ~1 s, None off Windows). Before every picture (so every X/Y
  cell, outfit-batch picture, Auto-Loop batch) and every hires / hand / face / eye pass, `wait_cool()` waits at ≥ limit until
  ≤ limit − 8 (2 s polls, Stop ends it, max 15 min); inside a sampling pass the step callback acts only as an emergency brake
  (≥ limit + 6, resume at the limit). An in-pass check at the limit itself turned every hires pass stop-go (8.7 instead of
  3.9 min per picture) without lowering the peaks, and pausing big passes longer made them slower and no cooler — both tried
  and dropped; the cool-mode pause is uniform.
- **Measured on a laptop RX 6800M** (Polish Full body = hires 1.5× + eyes, 832×1216 → 1248×1824, thermal zone every 5 s):
  cool mode alone is not enough (3.0: median 91 °C, 12 % of readings ≥ 94); **cool 1.5 + pause above 88: 3.9–4.8 min per
  picture, longest stretch ≥ 94 °C 12–36 s** (the laptop had switched off after 3–4 min pinned at 96); 2.0 is slower, not
  cooler, once the chassis is heat-soaked. Never below 1.5 there. A less aggressive power plan helps more than any setting.
- Tests no longer read the user's saved cool / pause preferences (`thermal.apply_saved` skips them under `IMAGEGEN_TESTS=1`).
- Face detail: faces ≤ 60 px get 0.65 (0.65 over 0.55: +0.50 ± 0.24 identity on four ≤ 62 px faces), 0.55 at 100 px,
  the slider at 150 px.
- The outfit batch's "not her?" flag says "check by eye" when the outfit changes the hair or head (hat, ponytail, buns…): CCIP
  reads hair and headwear as part of the character.

## 🦋 Swap a hair accessory, what the hand pass can and can't do (2026-10-04)
- **🦋 Swap** (Inpaint accordion; `detail_tools.swap_item` / `swap_prompt_from`): paint over the whole old accessory, name the new
  one → one inpaint at denoise **1.0** with a prompt of only the quality, subject and hair tags (never the tags naming the old
  accessory, the outfit or the scene) + the item at 1.2, padding ≥ 64 px. Inpainting over an old ornament at 0.9–0.95 left its
  shape showing through as lace on every seed; 1.0 with the full prompt drew the prompt's own scene into the crop; erasing first
  and drawing at 0.9 was never better. Measured on an anime SDXL checkpoint: a clean replacement on 4 of 4 seeds; other items
  (ribbon, bow, flower, hairpin) shown in 14 of 15 draws, but colour words are often ignored.
- **Hand detail can't repair a broken hand:** on 11 genuinely broken hands (mostly SD 1.5 — an SDXL checkpoint drew 1 broken hand
  in 48) the pass at 0.35–0.55 never fixed a finger count or a tangle (it turned blobs into fists in about half); hires first fixed
  1 of 10, a hand-only re-draw at 0.8 2 of 10 (+4 plausible but changed), 1.0 invents objects. Re-roll the seed or inpaint the
  hand by hand. Help and the hint say so.

## 🖐 Re-draw a hand, cheaper Polish, a shorter heat pause (2026-10-07)
- **🖐 Re-draw hand** (Inpaint accordion, "tries" 1–8, default 4; `detail_tools.redraw_hand`): the painted mask, or the biggest
  detected hand, re-drawn N times at denoise 0.8 with a hand-only prompt (quality / subject / hand and held-object tags +
  "detailed hands, five fingers…"), seeds seed, seed + 1, …; the gallery shows the original first, then every try (all saved;
  tries finished before a Stop are kept). Measured on 11 broken hands: half of all tries correct, at least one correct hand
  within 4 tries for 10 of 11; ~10 s per try on SD 1.5, ~37 s on SDXL (laptop RX 6800M).
- **✨ Polish** runs 8 hires steps (Full body / Wide shot) and the eye pass 8 steps: the same picture, the chain about a quarter
  cheaper (measured on Full body; Wide shot by analogy). Time notes: Portrait / Cowboy 1.3×, Full body 3.0×, Wide 3.6×.
- **Pause while hot** also goes on once the zone is under the limit and has stopped falling for 20 s (the laptop's idle level):
  with a hot idle floor the wait for limit − 8 took a third of a run. The in-pass emergency brake is unchanged.
- **🦋 Swap** also handles earrings, a choker and hats (paint the whole hat).

## Rating pause, 🖐 face guard, lighting warning, records.py (2026-10-08)
- The outfit batch's ⭐ rating (CPU: WD14, detectors, CCIP) also waits while the laptop is hot (before the first picture, then
  every 10 s). Capping ONNX Runtime at 2 threads halved the CPU seconds but ran slower and *hotter* at its peak — reverted.
- **🖐 Re-draw hand:** a face that reaches into the crop is taken out of the mask, so a hand on a cheek or chin no longer
  repaints the face (4.7–7.4 → 0.5–0.7/255 on the face), with hands as good as before. Adding "face, head" to the negative
  changed nothing; dropping "1girl, solo" from the hand prompt lowered the correct rate — neither shipped. Ranking the tries
  by detector confidence / sharpness didn't predict the correct ones (AUC ~0.5), so the gallery stays in try order.
- **✨ Polish:** Full body keeps 8 hires steps (identity unchanged on three checkpoints, ×0.71 time); the Wide shot goes back to
  14 (at 8 its small faces' eyes came out ~25 % softer); the eye pass's 8 steps were free in both.
- Prompt warning when daylight and night lighting tags meet ("golden hour" turned a night city into a sunset).
- The imagegen record and the restore plan moved from app.py to `backend/records.py` (re-exported).
- SDXL text encoders encode in fp32 (since 2026-09-28): fp16 encodes under ZLUDA scatter by up to 0.03–0.05, i.e. ~6/255 in
  the picture — records made before that regenerate the same picture with that much scatter.

## Eye style, 🖐 at 0.7, cool mode on a weaker charger (2026-10-08)
- **👁 Eye style** (Settings; a character card / profile can carry `eye_style`; recorded): Round (default — "round pupils" in
  the eye prompt, "slit pupils, cat eyes" in its negative) or Natural (no pupil words, the slit negative kept: smaller, quieter
  pupils). Just dropping "round pupils" drew vertical slit pupils in 5 of 6 pictures. Identity (CCIP) is the same for both —
  a matter of taste.
- **🖐 Re-draw hand** runs at denoise 0.7 instead of 0.8: on six new broken SD 1.5 hands 21 of 48 tries correct against 4 of
  48, no whole face drawn onto a hand next to the face (4 of 24 at 0.8), control hands equal. A bigger crop was worse.
- **Cool mode on a power-limited laptop** (RX 6800M on a USB-C charger, raw SDXL hires step 8–9 s instead of ~3.9 s): one Polish
  Full body picture took 388 s at cool 1.5 and 202 s at cool 0, no hotter with pause-while-hot at 88; 8 pictures back to back at
  cool 0 never reached 94 °C (median 90). Cool 1.0 was the worst of the three (more pause-while-hot waits). The charger's
  wattage can't be read from Windows; the measured step time can tell the two regimes apart. Nothing automatic yet.
- 14 unused helpers removed.

## Power profile (2026-10-08, evening)
- **🌡 Settings → Power profile:** Full power (cool 1.5 + pause above 88 — the default) / Power-limited (cool 0 + pause above 88,
  for a slow charger only: on a USB-C charger it measured 0 % of readings at or above 94 °C over 8 pictures and ~1.6× faster) /
  Custom. On the full-power charger cool 0 failed (8 % of readings at or above 94 °C, max 95.9) — keep Full power there.
- A result-line hint (advice only, never changes a setting) when the sampling steps look power-limited (≥ 3 s per megapixel
  and image while cool mode is on; full power measures ~2).
- A console audit of every tab (SD 1.5 and SDXL) found no app error. Star ratings for plain Generate batches were checked and
  not built: they didn't separate the pictures that looked wrong by eye.

## Soak test, Settings module (2026-10-09)
- A 97-minute soak of the real app on a laptop RX 6800M (Full power profile; 17 pictures of Polish / X/Y / outfit batches /
  Auto-Loop, a Stop inside a hires pass, four checkpoint switches with LoRAs fused): no crash or error line, process memory
  flat after a one-time +0.5 GB (the star rating keeps its CPU models loaded), no VRAM spill, no slowdown over time, the same
  recipe made four times agrees to < 0.5/255, the stopped job kept its first-stage picture and the next job ran clean.
- A best-try-first order for 🖐 Re-draw hand was tested on 384 rated tries and not built: no score (hand detector, WD14 tags
  or features) predicted the correct hands well enough (best AUC ~0.6).
- The Settings tab's preference block moved to `backend/ui_settings.py` (no behaviour change).

## UI cleanup, faster start-up, fewer false star flags (2026-10-09)
- Generate tab regrouped without behaviour changes (every API endpoint and argument order identical): LoRA slots 2–3 fold
  away, Sampler / Size / Hires rows no longer wrap, Variations below the boosters, stale hints replaced, the output column
  stays in view while scrolling.
- Start-up 21.4 → 14.3 s warm (launch.bat to ready 27 → 21 s): the CPU name comes from the registry instead of three
  PowerShell calls, and the OCR check no longer imports easyocr.
- Outfit batch ⭐: the "not her?" flag needs a bigger margin (5 spreads) on outfits with a hat or a distinctive hairstyle —
  46 % of the character's own pictures in such outfits were flagged, 13 % now. The colour-noise check is the weakest one
  (it finds 4 of 10 garbled pictures and flags 13 of 37 clean ones) and is left as it is.

## Max detail for full-body eyes, specks as a note (2026-10-09)
- **✨ Polish → "Full body — max detail"** (and a 🔬 Max detail checkbox under the eye controls; trailing extra key
  `md_on`): Real-ESRGAN 2× of the finished picture right before the eye pass, so a full-body picture ends at 2× size
  (2496 × 3648 from 832 × 1216). Measured on two Illustrious checkpoints, 3 seeds each, against the plain Full body chain:
  eye detail ×6.95 at the same display size, face sharpness ×1.71, identity unchanged, +49 % time; a Lanczos 2× gives only
  ×2.1 and a 2× tiled SD detail pass was slower and softer. Eye quality on a full body is a pixel problem: the eye pass
  can only draw what the picture has room for.
- The outfit batch's colour-speck check is a note now, not a lost star (it caught 4 of 10 garbled pictures and flagged
  lace and fur on clean ones).
- UI: the Size preset shows the current size, the Generate row sits above Wildcards, a short intro line and Power-profile
  hint; the Settings Guide's examples are SFW and point to the Help tab.

## Sharpen eyes for existing pictures, Wide shot max detail (2026-10-09)
- **🔬 Sharpen eyes** (Upscale tab; a new endpoint, existing ones unchanged): Real-ESRGAN 2× + the eye pass for a
  picture you already have, using its own record (checkpoint and LoRAs when installed — otherwise the loaded model with a
  warning —, prompt, seed, eye style); saved with the source's parameters plus `max_detail` / `eye_detail`. Refuses
  pictures over 64 MP and pictures with no face. On six existing full-body pictures: eye detail ×6.2 at the same display
  size, identity unchanged.
- **✨ Polish → "Wide shot — max detail"**: the Wide chain + Real-ESRGAN 2× before the eye pass — eye detail ×8.5, face
  sharpness ×3, ×1.29 time.
- Max detail on a full-power laptop RX 6800M: a Full body picture 175 s → 282 s (×1.62; the Real-ESRGAN stage ~110 s).

## Entry points checked, measured recipe, folder sharpening (2026-10-10)
- The desktop window, `launch.bat` (busy port, `--no-browser`) and the package imports / SHA-256 pins were checked end to
  end: no bug. `make_zip.ps1` (not in this repo) would have shipped scripts, user wildcards, detector models and logs:
  fixed in the private build.
- **⚡ Use the measured recipe** (under Steps / CFG; a new endpoint): for an Illustrious / NoobAI checkpoint it sets
  DPM++ 2M AYS, 12 steps, CFG 6, PAG 2 — measured on five Illustrious / NoobAI checkpoints with a character LoRA (a
  plateau: lower CFG, a stronger LoRA, Euler a 20, a larger size, CFG rescale, PAG 3 were not better). Other families: a
  message, nothing changed. Prompt, size, LoRAs and seed are never touched.
- **🔬 Sharpen eyes for a folder** (Upscale tab; a new endpoint): every picture → `outputs/sharpened_<folder>/`, pictures
  with no face / over 64 MP skipped with a note, Stop and the heat pause between pictures.
- The Inpaint accordion's handlers (inpaint / 🦋 swap / 🖐 re-draw) moved to `backend/ui_inpaint.py`; tests that read
  app.py's source text became behaviour checks.

## Power profile after a cooling service; corrected thermal figures (2026-10-14)
- After a cooling service (fresh paste, VRAM / VRM putty redone, heatsinks cleaned, new fans) the laptop RX 6800M in a
  Manual mode with the CPU limited to 25 W: idle 63–73 °C (before: 77–91), cool 1.5 + pause 88 never paused (157 s per
  Polish Full-body picture), **cool 0 + pause 88: 111 s per picture (−29 %), max 91.9 °C, no reading at or above 94 °C
  over 8 pictures back to back.** A full-power Turbo mode with an unlimited CPU failed the same test before the service
  and was not re-measured: keep Full power there.
- Settings → Power profile now reads "Full power (Turbo, unlimited CPU)" / "Power-limited (USB-C charger, or Manual with a
  CPU limit)"; Help and README carry the labelled numbers.
- Earlier thermal percentages in this file's history came from a helper that mixed earlier nights into each time window
  (the log keeps clock times only); they were recomputed per logging session.

## Long-session check of the Power-limited profile; a faster ×2 upscaler measured (2026-10-14)
- A 58-minute mixed session on the Power-limited profile (cool 0 + pause above 88; laptop RX 6800M after a cooling
  service, Manual mode with the CPU limited to 25 W): Polish Full body and Full body — max detail, an outfit batch with ⭐,
  Sharpen eyes for a folder, Auto-Loop and a checkpoint switch — max 92.9 °C, no reading at or above 94 °C, memory flat,
  every record right.
- A native ×2 Real-ESRGAN model (facefusion-assets models-3.0.0) makes the Max-detail upscale stage ×5.3 faster than the
  ×4 model + downscale, but the finished eyes come out softer (eye detail ×0.74): not used. The ×4 model with 384 px
  DirectML tiles crashes the GPU driver; 256 px tiles stay.

## Lab pictures in their own folder, Sharpen eyes on favourites (2026-10-14)
- `IMAGEGEN_OUTPUT_SUBDIR` (environment variable, relative folders only): every save goes to `outputs/<subdir>`; test
  harnesses use it so their pictures never reach the 🗂 History tab (which lists the top level of `outputs/` only).
- **🔬 Sharpen eyes for every ⭐ favourite** (History tab; a new endpoint): the folder logic over the favourites list →
  `outputs/sharpened_favourites/`; already-done favourites, missing files and pictures with no face are skipped with a
  reason; Stop and the heat pause between pictures; originals untouched.
- On a USB-C charger after the cooling service: a Polish Full-body picture in 165 s with the Power-limited profile, max
  90.9 °C, no reading at or above 94 °C (3 pictures).

## LoRA training: heat protection, a text-encoder bug, measured guidance (2026-10-14)
- **LoRA training honours cool mode and pause-while-hot** (it never went through the generation pipelines, so neither
  applied — the longest sustained GPU load in the app had no protection): a start wait, the cool-mode pause after every
  step, the in-loop emergency brake every ~10 s; Stop ends a wait. Timing only: the trained weights are bit-identical.
- **Bug fixed: the text-encoder half of a LoRA never trained** — every text-encoder `lora_up` stayed exactly 0 because
  reentrant gradient checkpointing blocked its gradient; `use_reentrant=False` fixes it (a test checks the gradient).
- Measured on a laptop RX 6800M (SD 1.5, a 16-picture character set): 1.4 s per step once ZLUDA has compiled the backward
  kernels (the first training on a PC spends ~6 more minutes on that), peak 6.8 GB. A trigger word alone did not bring the
  character back (WD14 captions tie the traits to their own tags): use the trigger + the character's core tags; the LoRA
  weight mattered more than the step count (weight 1.0 at 800 steps matched the reference identity). Help and the Train
  tab say so.
- **SDXL LoRA training does not fit in 12 GB** (the frozen base is loaded in fp32: it spilled ~6.7 GB into shared memory and
  took minutes per step); Prepare now warns below 20 GB of VRAM.
- The SD → SDXL Bridge driven again end to end: ~55 s warm, both stages' records right.

## SDXL LoRA training on a 12 GB card, a caption option (2026-10-14)
- **SDXL LoRA training fits in 12 GB now:** on a card under 20 GB the frozen base loads in fp16, the LoRA parameters stay
  fp32, with fp16 autocast and a dynamic loss scale. Measured on a laptop RX 6800M (an Illustrious checkpoint, 16 pictures,
  rank 16, 640 steps): peak 10.0 GB of VRAM with nothing in shared memory, ~6 s per step, loss finite throughout; at weight
  1.0 the trained LoRA reproduced the character better than a downloaded one (face similarity 0.95 vs 0.87, no LoRA 0.80).
- **Trainer safety:** Prepare honours Stop and pause-while-hot between images; the trainer's model load goes through the
  same free-memory check as the pipelines; the trainer releases its base model after training (it kept ~13 GB of RAM, and
  the next SDXL load was refused).
- **Train → Prepare: "Let the trigger carry the character"** (default off; drops tags present in ≥ N % of the captions at
  Prepare, caption files untouched): a trigger-only prompt went from 0.41 to 0.73 face similarity on SD 1.5, at a small
  cost when the full tags are used too. API: `/do_train_prepare` gained two trailing inputs.

## 🪄 Quick picture (一键出图) and the 中文 / English switch (2026-11-03; one endpoint added)
- **The brief (the user's, through the main session):** an app that feels like an "agentic GUI": good pictures from a few plain choices and buttons, without knowing the backend, saved settings selectable like any other; Chinese everywhere or a working 中文 / English switch; the UI's helper texts rewritten plainly in both languages. The user approved the proposal: a first tab plus a full switch, 中文 by default.
- **🪄 Quick picture** (`backend/simple_mode.py` pure, `backend/ui_simple.py` the tab, the FIRST tab of the page): *Start from* a saved setting (`_list_saved_settings()`, every group) / a character card (its checkpoint, or the chosen one with `card_for_checkpoint`'s profile; "random outfit" = a `{a|b|…}` group of the card's outfits, so each picture of a batch gets its own from its seed) / just a prompt (the family's ⚡ measured recipe, `recipes.recipe_for`); *What to draw* (appended; `backend/zh_tags.py` turns everyday Chinese words into tags, greedy longest match over ~300 SFW words, colour + clothing / hair / eyes combined, unknown words listed in the plan and never guessed); *Add variety* = `__name__` of a wildcard file; *Framing* Auto / Portrait / Cowboy shot / Full body / Wide shot (a fixed one strips the prompt's framing tags with `polish._FRAMES`, wildcards untouched, and adds `upper body` / `cowboy shot` / `full body` / `wide shot`); *Detail* As saved (a saved setting's own passes and Polish, untouched) / Fast (the plain picture + the eye pass 0.4) / Standard (Polish Auto or the framing's recipe: Portrait, Cowboy shot — hires, Full body, Wide shot) / Best (**`polish.AUTO_BEST` = "Auto — best"**, a new Polish choice: per picture `polish.BEST[shot_type]` = Portrait — hires (new entry, the cowboy-hires values: round 52's faces were 26 % of the width, Portrait's edge), Cowboy shot — hires, Full body — max detail, Wide shot — max detail; '— hands' picks stay); *Shape* as saved / tall / square / wide = the family's sizes (SDXL 832×1216 / 1024² / 1216×832, SD 1.5 512×768 / 512² / 768×512); *Colour* as saved / vivid 1.0 / natural 0.85 / soft 0.75 (colour strength); count 1–8, seed; "check every picture afterwards".
- **How it runs:** `simple_mode.plan(choices, env)` → `do_generate_ui`'s keyword arguments (the extras through `_clean_extra`), errors and notes as (en, zh) pairs, and the plan box ("What I'll do": model + LoRAs, content, framing → recipe words with the Auto mix over 20 seeds for a wildcard prompt, size / count / seed / colour, time, the stages). The run is `_GEN_HELPERS["generate_ui"]` = the Generate tab's own function (registered with `stop` and `gen_inputs`), called from `/do_simple_generate`, a GPU job: records, restore, History, ⭐ and `_last_session.json` behave as for any picture. `_save_outputs` appends to `_SAVE_LOG` while a run collects its files. The time shown is the median of the last 5 runs of that plan key (`settings/_simple_times.json`; a run that loads the model is slower, the median outvotes it), else `polish.TIME_FACTOR` × the plain picture. The choices are kept in `settings/_simple_last.json`. Afterwards the CPU check (`image_score.score_images`, cached models only, the card's identity for a card) gives stars and plain notes; the speck note is shown but not counted as a problem (it fires on lace). Follow-ups: 🔀 More like the picked one (its seed, batch-1 calls with var_strength 0.1: a wildcard prompt keeps its picks), ⬆ Redo it in more detail (its seed, Best, one picture), 🎲 New pictures, ⭐ (History favourite; a file in a sub-folder is refused, History does not list those), 🔧 Open in Generate (fills the 49 Generate inputs with the plan and the picked seed, img2img left alone). No prompt text is written by the tab: it uses the user's own settings, cards and wildcards plus the four framing tags; nothing is filtered.
- **API:** one endpoint added, `/do_simple_generate` (15 inputs then, 16 since the drawing style: source, setting, card, outfit, model, what, variety, framing, detail, shape, colour, look, count, seed, check, lang; outputs gallery, result HTML, plan HTML — the `gr.State` is not part of an HTTP answer, so a client reads the saved file names from the result's "Saved:" line). `lang` is filled by the page (`js=`); the messages carry both languages anyway. Everything else of the tab is `api_name=False`. No existing endpoint changed (the new Polish choice is a value, not an input).
- **中文 / English switch** (`backend/i18n.py`): the server keeps every label and button text in English (the API's names: gradio_client, the Studio Loop's overrides, the drivers, the tests); the page's script (`page_js()`, set as `app.js` at the end of `build_app`, so it holds every pair registered while the tabs were built) swaps text nodes, placeholders and titles from one dictionary, and a MutationObserver re-applies it after Gradio re-renders; the button in the header flips `localStorage.imagegen_lang` (default 中文) and puts the originals back for English (two switches of the whole page: 55 ms). Sources of the dictionary: `backend/ui_zh.ZH` (control names, 331), `T(en, zh)` where a hint / placeholder is written (the 141 hints and placeholders were rewritten plainly in both languages at their source; `info=T("…", "…")` returns the English), `backend/ui_messages.EXACT` (411 message / guide fragments) and `TEMPLATES` (134 messages with values, `{}` → a lazy regex group, applied only inside HTML / Markdown blocks (`.prose`)). HTML the server writes for this round uses `L(en, zh)` (two spans, CSS shows one), so a message already on screen follows the switch and an HTTP client still finds the English. Plain-text outputs (a checkbox's updated hint) use `both()` = "中文 / English". Tag chips carry `elem_classes=["ig-notr"]` and keep their tag. Dropdown choice lists are not translated (technical names, file names, the user's names); the tab's own sentinels are bilingual values ("（按设置）as saved"). `i18n.missing(blocks)` lists any visible label / hint / placeholder / button / tab / accordion text without Chinese: a test keeps it empty.
- **Help:** a new first section 🪄 Start here (plain words, both languages); the old side-by-side sections show one language: `_wrap` splits headings / paragraphs / list items at their `<span class="cn">`, `_note` / `_tip` likewise, `_table` marks an all-Chinese column `ig-zh` and the column right before it `ig-en`, unless that one is the row's name (the first column stays in both): the glossary's Chinese column is the term's Chinese name, so its English explanation stays shown in both languages; accordion titles go through the switch.
- **Not translated:** dropdown choices (technical names, file names, the user's own names) and technical names in general; the token counter line and the Help's first columns were done in the next round (see "中文 leftovers …" below).
- **Tests:** the old "中文 labels" test became "中文 / English switch" (missing() empty, API labels unchanged, chips, table / page JS / CSS / header button, message fragments and templates, every template's values placed, the Help split); new "🪄 Quick picture plan" (as saved, framing swap, Fast / Standard / Best, shape / colour, an adult saved setting planned like any other, card profile + random outfit, plain prompt + measured recipe + Chinese words, refusals, clean_choices, the words table, Auto — best through `_apply_polish_auto` and the restore list) and "🪄 Quick picture tab" (one endpoint, 15 inputs, GPU jobs; a run through a fake Generate, More / Redo / Open in Generate, the remembered choices and time). The accelerated-text-encoding test's "enabled" / "disabled" words are kept in the bilingual hint.
- **Pitfalls found:** Gradio 4.19's `Blocks.js` / `head` are read when `/config` is served, so `app.js` can be set after the tabs are built; a `js=` on a Python event receives the inputs and returns them (that is how the page's language reaches `/do_simple_generate`); the Bash tool halves `\\` in heredocs (a regex `\b` became a backspace and `\2` a control character in a file written that way: write such scripts with the Write tool and scan for control characters).
- **Checked through the real app on an RX 9070 XT (native ROCm), 2026-11-03,** over the HTTP API: 5 calls of `/do_simple_generate`, 8 pictures, 0 errors, 7–23 s a picture, every record matching its plan (Auto → Cowboy shot — hires at 1248×1824; Best on a full body → Full body — max detail at 2496×3648; a plain prompt with Chinese words, Fast, square → 1024×1024 with the words as tags; a character card's own colour strength kept); the page in 中文 and in English, a run from the tab in the browser. The follow-up buttons ran only through the tests' fake Generate.
- **Not translated yet:** the Inpaint handlers' own messages (`backend/ui_inpaint.py`) where they are not in `ui_messages`.
- **Bug check of the kit (same day, the user's request: a review of the new code, then a recheck in the real app):**
  - *Help tables:* a change of the column rule made during the round hid the explanation columns in 中文 (the default); back to "the column right before", and a test checks that the glossary keeps its English definitions.
  - *A saved setting's 2× stage* (`md_on`, Max detail) rode along under Fast, Standard and a fixed framing: `recipe_extra` starts from `md_on=False` and only the recipe turns it on (Best on a wide shot does).
  - *⬆ Redo / 🔧 Open in Generate on a picture made by 🔀* redrew the base picture: a run keeps each picture's `(var_seed, var_strength)` (`state["variations"]`) and both pass them on. 🔀 on a picture that is itself a variation varies the base picture again with new variation seeds (one batch shares one seed): by design, said in the docstring.
  - *Random outfit:* a card with one outfit gave `{x}` (a one-option group is literal text, not a wildcard) and an outfit with its own `{a|b}` or a bare `|` broke the group: one outfit goes in as it is, a `|` outside braces becomes ", ".
  - *Chinese words (`zh_tags`):* 红色的裙子 (的 between colour and noun), 黑色长发 (black hair + long hair), 猫耳 / 兽耳 (a one-character word counts only when it stands alone), 蓝眼睛, T恤, Chinese brackets and colons; tags without Chinese (wildcards, weights, emoticons such as `;)`) pass through, and groups / weights keep their structure (`{微笑|大笑}`, `(微笑:1.2)`).
  - *The page's dictionary* was a plain object (a text `toString` / `valueOf` matched a function; `Object.create(null)` now), and a `$` in a Chinese replacement was read as a group reference (a function replacement now).
  - *The page's language never reached `/do_simple_generate`:* Gradio 4.19 hands a `js=` more values than the inputs (the inputs twice, 30); the script now keeps the first 15 and sets the last. The first fix carried a stray `}` and the page refused it ("Could not parse custom js method"; the Generate button then did nothing): the test now runs `node --check` on the page script and on every event script (skipped without Node).
  - *The time shown* was the upper middle of the measured runs (with two runs [cold, warm] the cold one): the lower middle now.
  - *Wildcard files the parser can't resolve* (a dot, Chinese or a leading `_` in the name) were offered and stayed as a literal `__x__`: the lists show usable names only (`usable_wildcard`), and a typed one is left out with a note.
  - *Smaller:* a Stop before the first picture read like a success ("0 pictures saved"; now ⏹ Stopped …); the generic templates "Page {}" / "Saved: {}" shadowed specific ones (moved last); Gradio's own upload words (Drop Image Here, Click to Upload, Clear, Undo …) added; the A1111 text of an Auto — best picture said "(auto)", so a picture without its record restored as Auto (now "(auto — best)", read back by PNG Info); the Studio Loop showed no picks for Auto — best; the English advice names the buttons as they are labelled.
  - *By design:* a Quick picture run becomes Generate's last session (it runs Generate's own function, so after a restart the Generate tab shows that picture's settings).
  - *Recheck in the real app (RX 9070 XT, native ROCm, the browser):* a Fast run, 🔀, ⬆ on a variation (keeps its variation seed), Open in Generate, the empty-prompt message in both languages, Stop; after a reload every event script and the page script parse.

## Quick picture's after-picture check: false flags, a missed likeness check, an age guard (2026-11-04; no API change)
- **Measured on 162 good pictures of one character** (her card's learned face, `image_score.score_images`): 133 at 5 stars, 29 at 4. The colour-specks note fired on 93 (57 %: bokeh, lace, autumn leaves) and is now left out of Quick picture's lines. "Not her?" fired on 29, mostly an outfit with glasses (6 of 18 under z −2, none under −5): `glasses / eyewear / sunglasses / monocle` joined the hat-and-hairstyle pattern (`identity_score.HAIR_COVER`, `z_flag_for`; `app._HAIR_COVER` imports it), and Quick picture now gives each picture the margin of its own resolved prompt, as the outfit batch does.
- **A saved setting of a character had no likeness check** (only a card source passed an identity): `simple_mode.identity_card` lends the learned face of the card with an identity that shares the most LoRA files with the plan (its own LoRAs and its profiles'; two different faces tied → none), and the result names the card.
- **The Studio Loop's age guard runs on every Quick picture picture**, check box or not (`image_score.age_flags`: WD14 on the whole picture, `loop_plan.AGE_TAGS` at ≥ 0.35; nothing when WD14 isn't cached): a red line names the picture. The 162 pictures read ≤ 0.001 on those tags.
- **Real app** (RX 9070 XT): a saved setting with glasses → "Likeness compared with the face learned for the card …", no specks line; the check off → no line, no age warning.

## 中文 leftovers, Quick picture on another model family (2026-11-03; no API change)
- **A static check of what stays English in 中文 mode:** `i18n.text_nodes(html)` lists the text pieces of an HTML / Markdown block as the page's script sees them (each one is swapped as a whole; code, `.ig-en`, `.ig-notr` and the Help's `.hg-code` tags are left out) and `i18n.english_left(texts)` the ones with no entry, no template and no Chinese of their own. On a fresh build it found ~500: the Help's first columns (quick-start steps, troubleshooting, parameter names), the training table, the quality / negative / style / camera tag notes, the hardware lists and the glossary definitions; on the tabs the tag-panel and settings-guide headers, the radio choices (face detector, control type, ➕ / ➖, loop folders, prompt weights, eye style, power profile), the Settings section headings, the Bridge / Watermark / PNG Info / Civitai / Train / Studio Loop guide fragments, Gradio's editor words and footer.
- **Fixed:** an `EXACT` block in `ui_messages` (~300 entries; the names already in use are kept: 精修, 高清修复, 通配符 …) and templates for lines with values (minutes and rounds in the loop check, the iGPU memory note, the NPU bridge note, 🧹 Merged). Lines built from parts carry both languages at their source with `L()`: the token counter under the prompt (`prompt_tools.token_report_html`; `prompt_warnings` still returns the English list, `_warnings` the pairs), the LoRA keyword note (`lora_keywords.chips_for`), the pose box's file status (`ui_pose._files_status`) and the watermark tab's EasyOCR / LaMa status.
- **Left English on purpose:** technical names (samplers, model families, file / hardware / setting names, values), the tags you type, dropdown choices.
- **Quick picture on a model of another family** (found on the GPU): a LoRA made for the other size class (SD 1.5 vs SDXL, `model_manager.lora_arch`, `env.lora_arch`) is left out with a note: Generate refused the whole run before ("❌ LoRA problem: … is an SDXL LoRA"). An "as saved" size of the other size class is re-fitted to the model's size of the same shape, with a note (an SDXL setting's 832×1216 on an SD 1.5 model). A card on another family's model without a profile for it gets the "its LoRAs may not fit" note a setting already had (dropped when no LoRA is left). On a Pony checkpoint the plan box no longer promises the eye pass that Generate skips there (`app._eye_pass_skipped`) and says so (`steps_text` / `recipe_words` take `eyes`). A plain prompt that says `scenery` gets no `1girl, solo`.
- **Tests:** the switch test runs the check over every Help section, every one-line Markdown heading and every radio choice (technical names pass: fewer than two plain lowercase words once names and values are taken out), spot-checks the tabs' guide blocks and checks the token line in both languages; the plan test has the size re-fit, the card note, the dropped LoRA, the Pony note and the scenery prompt.
- **Real app on an RX 9070 XT (native ROCm), over the HTTP API:** six cases, 9 pictures. A saved SDXL setting with two LoRAs on an SD 1.5 checkpoint first returned no picture (the LoRA refusal), after the fix 512×768 without the SDXL LoRAs, with the size and LoRA notes; a Pony checkpoint + Fast 1024×1024 with no eye pass and the plan box saying so; a scenery prompt 1216×832 without `1girl`; a character card on another checkpoint used its profile, Portrait — hires at Best; a saved setting + a wildcard file, 3 pictures, each recorded its own Auto pick, colour 0.85, the plan box showing the measured time; a wide framing on a cowboy-shot setting ran Wide shot (hires + face + eyes) with the framing tag replaced. In the browser in 中文, every tab with its accordions open: no English left but technical names.

## Quick picture: a drawing style, and a note when the character's LoRA can't load (2026-11-03; API: `/do_simple_generate` +1 input)
- **What the user saw, measured** (CCIP of every Quick picture test picture against a character card's identity): the far-off ones had no LoRA of the character: plain-prompt tests without a card and a saved setting on an SD 1.5 model with its SDXL LoRAs left out (0.73 against 0.95 for the character's own pictures). Pictures with the character's LoRAs were within the character's spread.
- **Steps / sampler A/B** (RX 9070 XT, native ROCm; an Illustrious checkpoint with a two-LoRA character setup, 3 saved settings × 3 seeds, the same Cowboy shot — hires + eyes chain, only the main sampler changed): A AYS 12 / CFG 6 / PAG 2 (the recipe until now) CCIP 0.930, B AYS 24 0.925, C Karras 28 / CFG 6 / PAG 2 0.928, E Karras 28 / CFG 5 / PAG 1 0.929, F Karras 28 / CFG 5 / no PAG 0.927, D Euler a 28 / CFG 5 / no PAG 0.915; ~17 s a picture without PAG against ~19 s with it (PAG runs the model twice a step). By eye: PAG 2 + CFG 6 draw the thick black outlines and the hard light; more steps alone change little; F has thinner lines and gentler shading, D is the softest, painterly.
- **Drawing style** (`simple_mode.LOOKS` / `LOOK_RECIPE`; the user asked for both F and D): **As saved** (the setting's / card's own sampler, the family's measured recipe for a plain prompt), **Softer lines** (F) and **Painterly** (D). It sets the plan's scheduler / steps / CFG / PAG (the passes after the main one follow them, as in Generate) on Illustrious / NoobAI models only: other families keep theirs and the plan says so. The plan box has a "Drawing" row, the tab remembers the choice, a new user starts on Softer lines, and a plan's measured time carries the style in its key (As saved keeps the old key, so the times measured before still show).
- **API:** `/do_simple_generate` has 16 inputs: `look` (follow / soft / painterly) after `colour`.
- **A LoRA left out for the other size class:** when none is left (a setting or a card), the plan adds that the picture may not look like the character, and how to get the look back (the model 'as saved' or one of the same family).
- **Real app** (RX 9070 XT, `/do_simple_generate`): the three styles on one saved setting and seed recorded AYS 12 / 6 / PAG 2, Karras 28 / 5 / no PAG and Euler a 28 / 5 / no PAG; a Pony plain prompt with Softer lines kept its own sampler. In the browser in 中文 the radio reads 画风 / 按设置 / 线条柔和 / 手绘感 and the plan box's row follows a click.
- **More steps** (the same harness, 3 settings × seeds 101 / 303, the whole chain): Karras (CFG 5, no PAG) at 12 / 20 / 28 / 40 / 60 steps CCIP 0.924 / 0.924 / 0.920 / 0.927 / 0.921, mean |Δ| to the 60-step picture 31.5 / 22.0 / 18.0 / 11.1 per 255 (the details keep shifting, the picture does not get better by eye; 12 is rougher), 15.0 / 15.0 / 16.8 / 19.8 / 24.7 s; Euler a at 20 / 28 / 40 0.908 / 0.912 / 0.927, face sharpness 2794 / 3201 / 3624, 14.9 / 16.9 / 20.0 s (ancestral: each step count is another picture); AYS + PAG 2 at 12 / 20 / 30 0.924 / 0.917 / 0.921, no visible change. A 'hires 20 steps' arm was a no-op: Polish Auto sets its recipe's hires steps per picture. Nothing changed: 28 stays.
- **"Just a prompt" on a family without a measured recipe** took the last session's sampler (a Pony prompt drew with Euler a after a Painterly run, with AYS after another): it now gets the app's defaults, DPM++ 2M Karras, 20 steps, CFG 7.5 (`ui_simple._env`).
- **Not changed:** the Generate tab's ⚡ measured recipe, the user's saved settings and cards (As saved keeps their AYS 12 / PAG 2 look), and the ComfyUI kit's simple workflows (their sampler nodes are there to change).

## Prompts: merge, chunks, keywords
`prompt_tools.merge_prompts()` is used by presets, quick tags, img2img enhancer tags, keyword chips and the
auto-quality tags: each tag once (key = lower-case, `_`→space, weight syntax removed), strongest weight wins,
first position kept. Long prompts: `encode_chunked()` encodes ≤75-token chunks cut at tag boundaries (Compel alone
cut mid-tag every 75 tokens and BREAK became a comma) and concatenates them; SDXL pooled = first chunk;
`pad_to_same_chunks()` pads the shorter side with empty-prompt chunks. Keyword chips (`gr.Dataset`, `type="index"`,
tags in a `gr.State` as `[tag, goes_up_front]`): triggers / 📋 creator prompts go after the leading quality tags
(`insert_after_quality`), other tags merge at the end. Coverage = caption tag count / training images
(`ss_dataset_dirs` img_count). Civitai trainedWords that are whole prompts: the tags all of them share become the
trigger. Name-like tags in ≥90 % of images are 🗝 likely triggers (e.g. a caption typo of the name).

**Hand words put things into the hands** (2026-11-03, RX 9070 XT, an Illustrious checkpoint with a character LoRA, 9 saved settings x 8 seeds, the wildcards resolved from the same seed in both arms, rated blind): with `(relaxed open hands, natural hands, proportional fingers:1.1), detailed hands, five fingers` in the prompt she held or had at her hands something the prompt never asked for (a glowing orb, a star, a key, a pen, a playing card) in 12 of 72 pictures, without them in 4 of 72 (10 pairs only with the words, 2 only without: sign test p = 0.039). Every glowing orb, star and key came with the words; without them only playing cards in a casino scene and a pen were left. Broken hands 1 against 0, no third hand in either. Leave hand words out of a prompt; Studio Loop flags what WD14 can see of it (Fix history).

## Accelerated SDXL text encoding (iGPU, optional)
CLIP-L + OpenCLIP-G exported once to `onnx_cache/<model_stem>/` (OpenCLIP-G > 2 GB → external data files),
run with ORT `DmlExecutionProvider` on the **iGPU** (`_dml_igpu_id()`). ~115 ms on a 780M vs ~6.4 s CPU,
cosine >0.9998. Export needs `_force_eager_attention()` (SDPA breaks ONNX export); long prompts chunked by
`_tokenize_chunked()`. Under ZLUDA the TEs already run on the dGPU, so this mainly helps the DML backend.

## Olive — removed (2026-09-27)
The Olive converter was convert-only: no generation path ever loaded its output. The Settings UI,
`backend/olive_optimizer.py`, the `olive-ai` package and 4.9 GB of `olive_models/` were deleted.

## SD→SDXL Bridge
On <14 GB cards stage 2 frees SD 1.5 first (its LoRAs are restored at the start of the next run) and stage 1 uses a
tiled VAE decode while SDXL is resident — otherwise the pair plus SDXL activations exceed 12 GB and WDDM spills.
`[Bridge] …` lines in the console log allocated/reserved VRAM per stage. Runs take ~20 s warm.
Both models also count against Windows' commit limit: each stage checks free commit (`BRIDGE_COMMIT_SD15_GB` 7, `BRIDGE_COMMIT_SDXL_GB` 5) and, when short, holds one model at a time, puts the SDXL LoRAs back and says so in the result. Lowest free commit 1.9 GB, against 0.3 GB before, on a 32 GB PC with the default page file (RX 9070 XT, native ROCm).

## SmartSplit & NPU
SmartSplit is SD 1.5 only. XDNA1 NPU (8700G), measured on Ryzen AI 1.9.0: AMD's quantized test model runs on it (3.5 ms against 7.6 on
the CPU, driver submissions counted) with AMD's quicktest options only (`target` X1 + an `xclbin` key, whose file 1.9.0 does not ship; a
`config_file` session fails with `0xc01e0009`, `target` alone times out). SD's float CLIP opens no hardware context and takes the CPU's time
(29.1 ms against 28.7) after a 25 s session build, so `SmartSplitConfig.auto` gives XDNA1 the iGPU instead. The worker's reported provider
says VitisAI even then: judge by `xrt-smi examine --report aie-partitions`. The app's YOLO detectors get nothing either: a correctly quantized face detector keeps its boxes (241 of 241) but all 630 operators stay on the CPU, where it takes 13 ms anyway. AMD's `GenAI-SD` needs Strix / Krackan. So nothing in this pipeline runs on XDNA1 today, and SmartSplit reports a manual Text Encoder → NPU as CPU there (25 s for the session build on the first picture). NPU tests skip when the Ryzen AI environment is absent.

## Measured on RX 6800M (2026-09-26)
Warm (2nd+ generation in a session): SD 1.5 512×768 20 steps: ~36 s → **7.5 s** · SD 1.5 img2img 5.5 s ·
SDXL 832×1216 batch 2, 20 steps: ~55 s · SDXL img2img: 250 s (fp32 spill bug) → 15 s ·
SDXL VAE 21 s (CPU) → ~4 s (fp32-VAE checkpoints ~3 s on GPU) · Bridge 56–88 s → ~20 s ·
EasyOCR 0.74 s → 0.17 s · ESRGAN ONNX 14.5 s → 7.7 s (512 px; 2026-09-26 re-measure 12 s, 832×1216 → ~55 s —
it always runs the 4× model, so 2× costs the same as 4×; full-size edge tiles were tried and are *slower*).
On DML the upscaler now uses `real_esrgan_x4_fp16.onnx` (made once by `upscaler._fp16_model()`, Resize/Identity kept fp32):
832×1216 → ~35 s, PSNR ≈ 57 dB vs fp32. Needs `onnx` + `onnxconverter-common`, else it stays on fp32.
SDXL 832×1216 batch 1: ~26 s denoise + 4 s VAE · SDXL img2img 0.5 strength: ~17 s · no VRAM spill (peak 9.4 GiB).
The **first** generation of each session is slow (SD 1.5 ~55 s) while ZLUDA loads/JITs kernels; the very first
run on a PC (empty `zluda2.db`) is much slower — ~15 min for the first SD 1.5 image — while it compiles kernels.

---

## Civitai API

Base `https://civitai.com/api/v1`, header `Authorization: Bearer <key>` (needed for NSFW/downloads).
Filter params are **`types=`** and **`baseModels=`** (plural). This flipped: in early 2026 only `type=` worked, but
re-tested 2026-09-26 the singular `type=` / `baseModel=` are *silently ignored* (a LoRA search returned mostly
checkpoints) while the plural forms filter correctly. `do_search` also filters the results locally, so a future
flip can't leak other model types in. Some items now carry `null` stats — use `or 0`. `stats.rating` was removed:
use `thumbsUpCount` / `thumbsDownCount`. `limit=100` max; UI paginates 20/page.
Endpoints: `/models?query=&types=Checkpoint&baseModels=Pony&sort=Most+Downloaded&limit=100`, `/models/{id}`, `/model-versions/{id}`.

## Watermark remover

Detection: EasyOCR text boxes → corner edge-density heuristic → logo expansion (Canny + contours) →
merge boxes within 30 px → drop >50 % IoU duplicates. Inpainting: OpenCV TELEA/NS, LaMa ONNX (CPU only, ~2 s —
DML still fails on its FFC MatMul with onnxruntime-directml 1.23, re-checked 2026-09-26), SD inpainting (uses loaded checkpoint; from a LaMa fill, TELEA when LaMa can't run, at strength 0.6, because from noise it drew letters, clothes or a face over the band). On a band across a character, mean difference from the clean picture: mark 38, LaMa 17, TELEA 26, SD over TELEA 26-27, SD over LaMa 18-21 (4 seeds each). Blending: `cv2.seamlessClone`,
feathered Gaussian fallback at image borders.

---

## gfx1031 audit (2026-09-27) — each workaround toggled against the extended self-test

| Workaround | Verdict |
|---|---|
| gfx1031 rocBLAS Tensile library | **Required** — therock's own gfx1031 files fail every GEMM; HIP SDK 6.4 has none (crash). gfx1031-only, so `rocm_env.py` sets it only for gfx1031 |
| `DISABLE_ADDMM_CUDA_LT=1` | **Required** — without it every Linear+bias fails (`CUBLAS_STATUS_NOT_SUPPORTED`). The old self-test had no addmm case (false negative) |
| cuDNN/MIOpen off | **Required** (see above) |
| `HSA_OVERRIDE_GFX_VERSION=10.3.0` | **No effect on Windows** (bogus `9.0.0` passes) — removed |
| therock for every GPU | **Wrong for RDNA 3/4**: therock only has gfx101x/103x kernels. `rocm_env.py` picks the system HIP SDK for those (6.x first, then 7.x) |
| `HIP_VISIBLE_DEVICES` in `set_active_gpu` | v5-era; breaks ZLUDA v6 multi-GPU — removed |

`backend/rocm_env.py` (stdlib only) reads the arch from `hipInfo.exe`, chooses therock vs system ROCm by which rocBLAS
library has kernels for it, and emits `set` lines the launchers `call` from a per-launch temp file (a shared file once
went stale and made `launch.bat` pick a missing runtime). `run_tests.py` covers gfx1031/gfx1030/gfx1201/gfx1103.
Without `--gpu`/`IMAGEGEN_GPU` it picks the best HIP device itself (discrete before integrated, then most memory —
`hipInfo` reports `isIntegrated`/`totalGlobalMem`) and returns `ROCM_GPU_INDEX`, which the launchers pass on as
`IMAGEGEN_GPU`. Arguments are parsed **before** rocm_env runs (it used to run first and always decide for GPU 0,
and an explicit `--gpu 0` was overridden by auto-detection). `_gpu_detect.py` was removed.

## Where the runtime pieces come from (all verified byte-identical to the tested files)
| Piece | Source | SHA-256 of download |
|---|---|---|
| ZLUDA v6 | github.com/vosen/ZLUDA release `v6`, `zluda-windows-3fe1206.zip` | `fda8891c…7208a` |
| gfx1031 rocBLAS kernels | github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU release `v0.6.2.4`, `rocm.gfx1031.for.hip.sdk.6.2.4.littlewu.s.logic.7z` | `a1946df3…93b73` |
| Python 3.10.11 | python.org embeddable amd64 zip | `608619f8…7629d` |
| pip 26.2.1 | files.pythonhosted.org wheel | `71138adf…4ed3e` |
| HIP SDK 6.4 | amd.com (EULA; not redistributed) | — |
`installer/setup.ps1` downloads and checks the first four; `tar.exe` (Windows 10 1803+) extracts the .7z. `download_models.py` (the optional starter models) takes each file from a fixed Hugging Face commit into `<name>.part`, resumes there, and renames it only when the size and SHA-256 match (the four pins are the hashes of the copies on the test bench).
`install.bat` installs torch cu118 then `requirements.txt` (pins = the working env; three OpenCV builds had piled up
in the dev env — only `opencv-python-headless` 4.9 is what loads and what is pinned).

## The measurements behind the Help tab (moved here 2026-12-31)
The Help tab used to carry these numbers itself; it now says what each control does and when to use it. The texts below are the
old entries as they were, so where they differ from the Help tab or the code of today, the code is right.

**✨ Face detail.** Finds faces and re-draws each one at the model's native size — fixes small or messy faces. Measured: no gain once the face is ≥ ~25 % of the picture width, a clear one below ~20 % (denoise 0.35), and for small faces 0.55 beats 0.35 (+0.2 to +0.5 identity at 60–130 px, and the hair pin comes back more often; a wide shot, ~6 %, gains most), so faces ≤ ~100 px get at least 0.55 automatically, tiny ones ≤ ~60 px 0.65 (blended down to the slider's value at ~150 px; the slider is the value for big faces) — 0.8 can turn the face into somebody else; hires fix 1.5× + face detail was best for the smallest faces. The pass uses your whole prompt for every face, so with two character LoRAs in one picture it cannot keep the characters apart. Works after hires fix and in img2img too.

**✋ Hand detail.** Same idea for hands (anime hand detector, gloves count), run before the faces: 0.35 cleans up smudged fingers. Measured on 11 genuinely broken hands (10 on SD 1.5, 1 on SDXL): 0.35–0.55 turned blobs and mitten fists into hand-shaped fists in about half of them and **never fixed a finger count or an untangled pair** (a peace sign with three fingers stayed at three in all six passes), and at 0.45–0.55 it once drew a small figure into the hand's box; a hand-only prompt, more context and hires fix first changed little (hires first fixed 1 of 10). Re-drawing the hand at 0.8 gave a correct hand in 2 of 10 single tries (plus 4 plausible ones with another glove, prop or pose); at 1.0 it invents objects. For a broken hand: another seed first, or 🖐 Re-draw hand in the Inpaint box — it makes several 0.7 re-draws of the painted (or the biggest detected) hand with a hand-only prompt, each with its own seed, and shows them after the original so you can keep the one you like. Measured through the app on the same 11 hands (88 tries, by eye): about every other try is a correct hand (4 tries: at least one in 10 of 11 hands; 8 tries: all 11), a third are plausible but with another glove, prop or pose (heart hands often come back as a hand HOLDING a heart), one in ten is worse (a translucent hand; next to a face the box can draw a whole face — paint the hand only; a negative "face, head, extra face" and a prompt without “1girl, solo” did not stop it). The re-draw runs at 0.7 rather than 0.8 since round 10 compared them blind (SD 1.5, 7 of those hands, 8 tries per setting): on six more hands 21 of 48 tries were correct at 0.7 against 4 of 48 at 0.8 (every hand at least as good; worse tries 11 against 14 — 0.7 keeps more of the original glove and pose), on the hand at her cheek the whole face drawn into the box went from 4 of 24 tries to none, and three other hands tied; a bigger crop (0.9 × the hand) was worse. One rater with a strict “clean, same glove and pose” rule: trust the difference between the settings, not the percentages. A face that reaches into the hand's crop is left out of the mask, so a hand at her cheek or chin no longer repaints part of her face (mean change inside the face box 4.7–7.4 / 255 before, 0.5–0.7 now; the hands are as good). The pass may touch up hand-shaped things (a ship's turret) — at low denoise they stay what they were. Face and hand passes use the evenly spaced version of your sampler (Karras / AYS at the same denoise changed almost nothing). Round 29 (an SDXL Illustrious checkpoint with a character LoRA, 24 hand-heavy cowboy shots: peace sign, reaching toward the viewer, looking back, arms up; 9 broken hands by eye, rated blind): the hand pass now redraws with the same hand-only prompt as 🖐 (it used the whole scene before: from 0.5 up it drew stray objects into the hand's box — a hair-ornament star, drops, once a tiny girl — in 6 of 44 crops, with the hand-only prompt in none) and fixed 5 of 9 broken hands at 0.35, 6 of 9 at 0.7 (the whole prompt: 4 of 9 at 0.35, 0.5 and 0.7); 13 of 13 good hands stayed good. The usual SDXL failure is the second hand — a mitten fist or a glove blob while the gesturing hand is fine (peace sign 3 of 6 pictures, reaching 3 of 6, looking back 2 of 5) — and 🖐 Re-draw hand does the job there: a plausible hand in 20 of 27 single tries (74 %), at least one in three tries for 8 of 9 hands; gesture words (“v, peace sign, index and middle finger raised …”) did not help (71 % against 81 % on the same 7 hands), a hires pass first fixed 3 of 9. One rater, 9 hands: a direction, not a number. Round 30 (71 hands in the five worst poses, 18 broken, rated blind before / after; one pass at 0.7 with the hand-only prompt): 0 of 53 good hands made worse, 8 of 18 broken hands fixed. Every box is now confirmed before it is redrawn: the detector also boxes forearms, elbows, hips, noses and shoes (7 of 86 boxes in the round-29 survey, scores 0.52–0.77), which a score threshold cannot separate — a second look with the same detector on the box and its surroundings finds nothing in all 7 and a hand in 12 of 12 broken real hands of that survey (14 of 18 of the new sample; the rest are mitten fists the detector does not recognise in context, and a box the first look is very sure of — score ≥ 0.75, not tiny next to the face — is confirmed too): 0 of 7 non-hand boxes redrawn, 29 of 30 broken hands kept. The Polish dropdown has opt-in “— hands” entries.

**👁 Eye detail.** Finds the eyes (anime eye detector, on each face) and re-draws both eyes of a face in one pass at high resolution, after the face pass, with a prompt of only the eye tags (colour, gaze, expression, glasses…) plus “detailed eyes, detailed pupils, iris detail”: 0.3 tidies a malformed eye (one under bangs), the default 0.4 adds iris / pupil structure (Laplacian energy of the eyes +17 % over the old pass, no colour bleed; closed or half-closed eyes, glasses and bangs stay as they were), 0.5+ redraws the eye and can add stray marks. At ~45 px per eye (832×1216) it is a cleanup — pupil and iris rings need pixels: after hires fix or a 2× upscale the same pass draws them (about +12 % more detail again). The prompt also says “round pupils” and the negative “slit pupils, cat eyes” — without them “detailed pupils” drew bold outlined slit pupils on some checkpoints; if your own prompt names a pupil shape (slit pupils, heart-shaped pupils, @_@ …) the pass leaves the shape to it. Settings → Eye style: “Natural” drops every pupil word (the negative stays), so the pass cleans the eyes and leaves the pupil to the base picture — softer, less contrasty pupils than the round-pupil look (6 test pictures, CCIP identity unchanged either way: −0.003 / −0.003); a character card or profile can carry its own style (🎴 Load applies it, 📌 saves it). The same words minus “round pupils” alone (without the negative) drew vertical slit pupils in 5 of 6 pictures, so that is not offered. Pony models come out softer after any eye pass (about −27 % sharpness at 0.25–0.4): leave it off there. A colour guard keeps the new colour inside the iris: bangs over an eye, lids and skin keep their own colour and only get sharper, so a red iris can't tint the hair.

**🌡 Cool mode / pause while hot (Settings).** For laptops that switch themselves off under long GPU runs. Cool mode pauses after every sampling step (1.5 = the GPU works ~40 % of the time; same pictures, slower). Pause while hot waits before each picture and each hires / face / eye pass — and before the ⭐ rating of an outfit batch, which is CPU work and heats the same zone (checked again every 10 s of rating) — until the thermal zone is 8 °C under the limit you set — or, once it is under the limit, has stopped falling (the laptop's idle level) — (the Power profiles use 88; the RX 6800M laptop this was measured on switched off after minutes at 96 °C). Stop ends any wait. Both start off on a fresh install and are saved for the next start. Settings → Power profile sets the two at once: Full power (cool 1.5 + pause above 88 °C, the cautious choice for a laptop that has switched off: no power-off in any lab of rounds 6–17) or Power-limited (cool 0 + the pause above 88). Measured on a ✨ Polish Full-body picture (SDXL, 832×1216 → 1248×1824), the setup is what decides, not the charger's name: USB-C charger, Windows "Performance" scheme (a sampling step ~4 s per megapixel instead of ~2): 202 s instead of 388 s, 8 pictures back to back with no reading at 94 °C or more; after the laptop's service (new paste, clean fans), Manual mode with a 25 W CPU limit: cool 1.5 156 s per picture with no pause at all and the zone under 89 °C, cool 0 + pause 88 111 s (−29 %, the pause waiting 34 % of the time), zone median 86 °C, max 91.9, no reading at 94 °C or more over 8 pictures; Turbo with an unlimited CPU, before the service: cool 0 + pause 88 was not safe (8 % of the readings over 42 minutes at 94 °C or more, a 30 s run) — keep Full power there. LoRA training honours both settings too (Train tab): the same pause after every training step, and with Pause while hot on, a check every ~10 s that waits when the zone is 3 °C over the limit (a sampling pass waits at 6 °C over; a training brakes earlier because an hour of steady load rode 93–95 °C at the 6 °C rule) and goes on at the limit (it also waits for a cool laptop before the first step); Stop ends a wait. Prepare (loading the model and caching the latents / captions, 1–7 min of CPU work) waits between images the same way, and Stop ends it. Only timing changes — the saved LoRA is the same. A long training is the most sustained load the app has, so keep these on for a laptop that has switched off before. Moving a slider switches the profile to Custom. When cool mode is on and a sampling pass is that slow, the result line adds a hint (it never changes a setting).

**✨ Polish (Generate tab).** The dropdown above Hires fix — Portrait / Cowboy shot / Full body / Wide shot, or Auto (reads the framing tags in the prompt) — fills hires fix, face detail and eye detail with the recipe for that framing: eyes only for a portrait or cowboy shot (the face is ≥ ~24 % of the width, where face detail changes nothing), hires 1.5× + eyes for a full body, hires 1.5× + face + eyes for a wide shot. The note shows how many times the plain picture's time it costs (≈ 1.3× / 1.3× / 3.0× / 4.5×). Cowboy shot — hires (round 52) adds hires 1.5× with Real-ESRGAN (denoise 0.42, 12 steps) before the eyes: in a blind test of 16 scenes it was preferred over the eyes-only recipe in 15, with the face drawn on about 1.5× the pixels and identity unchanged, at about 4.3× the plain picture's time. Auto picks it for cowboy shots and for prompts with no framing tag; choose Cowboy shot for the fast eyes-only version. The eye pass runs 8 steps (against 10: no difference on identical pictures) and a Full body's hires fix 8 (against 14: identity unchanged, about a quarter cheaper; eye detail ×0.82–0.98 on three anime checkpoints, nothing visible by eye). The Wide shot keeps 14 hires steps: with 8 its small faces' eyes came out about 25 % softer, visibly so in 2 of 3 pictures (identity unchanged). Hires denoise 0.40 instead of 0.45 was slightly worse, a 10-step base instead of 12 or no PAG are not free (identity −0.02 / hair pin −0.09 resp. −0.19). Eye detail is skipped on Pony models (it blurs them). Remembered, and chosen per picture (round 50): the dropdown is saved with 💾 saved settings and in the last session, and restored when you load them. With Auto the recipe is chosen for each picture when it is made, from that picture's own prompt (wildcards already resolved: the framing tags, a gesture pose, 🧍 skeleton pose control) and replaces the hires / face / hand / eye settings — so one wildcard file can mix portrait, cowboy-shot and full-body lines. The recipe that ran is named under the picture, in its record and in the A1111 text (“Polish: Full body (auto)”); a picture made with Auto restores Auto, any other picture restores (off) so its own controls run. A fixed entry only fills the controls when you pick it; in an X/Y grid the Hires / Face / Hand / Eye denoise axes switch Auto off for their cells. Measured (2 seeds each): at a cowboy shot (face 24–28 %) nothing in the chain changes identity — it is insurance; for a full body the plain face is often damaged and hires 1.5× + eyes fixes it best (identity score 0.937 → 0.967, the hair pin .42 → .90, face ×1.3 sharper) — the face pass on top of hires adds nothing. Hands are left out of the framing recipes (the hand pass at 0.35 cleans texture but never fixed a finger count). The opt-in Cowboy shot — hands and Full body — hands entries add one hand pass at 0.7 with the hand-only prompt (round 30, SDXL, 71 hands in the worst poses — reaching toward the viewer, peace sign, arms up, sitting cross-legged, hand on cheek — rated blind before / after): 0 of 53 good hands made worse, 8 of 18 broken ones (mitten fists, blobs) fixed in one pass, +~15 s per hand; 🖐 Re-draw hand with several tries fixes more (74 % per try). Boxes that are not hands (a forearm, a hip, a nose) are skipped by a second look. Auto picks the “— hands” entry when a cowboy-shot / full-body prompt names a gesture pose (v / peace sign, reaching, outstretched hand, arms up, hands up, waving). Under 🧍 pose control Auto takes the “— hands” entry for every cowboy-shot / full-body picture (the checkbox is read when you pick Auto or tick it; a pose raises the broken-hand rate from ~12 % to ~26-28 %; measured on 3 starter poses × 2 outfits × 2 seeds, 22 hands rated blind: the pass fixed 4 of 9 broken hands and made 1 of 13 good ones worse). Change any control afterwards. Full body — max detail (round 14) is the Full body recipe plus 🔬 Max detail: a Real-ESRGAN 2× of the finished picture right before the eye pass, so a full-body face's eyes (~70 px) are drawn on twice the pixels; the picture comes out 2496×3648 instead of 1248×1824. Measured on two Illustrious checkpoints, 3 seeds each, at the same display size: eye detail ×7 (Laplacian energy of the eye boxes), face sharpness ×1.7, the whole picture's line energy ×1.9 (crisper), identity unchanged (CCIP +0.004), +49 % time, VRAM peak 10.3 of 12 GB with no spill; a plain Lanczos 2× before the eye pass is free but gives only ×2, a 2× + tiled SD detail pass 0.3 was 2.7× the time and softer. The checkbox is under the eye controls (Face & hand detail); the PNG is about 4× bigger (≈ 6 MB instead of 1.5 MB). Wide shot — max detail (round 15) is the Wide shot chain plus the same 2× pass (3648×2496, ≈ 10 MB): a wide shot's eyes are ~20 px each, so the plain chain leaves them blurred. Measured on illustriousA, 3 seeds, faces 107–129 px: eye detail ×8.5, face sharpness ×3, identity up (CCIP +0.02), the hair clip intact by eye, ×1.29 the time of the plain Wide shot.

**🧹 Negative hygiene.** Settings → Negative hygiene (on by default) cleans the negative against the prompt before each picture (after wildcards are resolved). A negative tag whose words are all in one prompt tag and that names that tag's head word is left out: "long hair" when the prompt says "very long hair", "hair ornament" against "star hair ornament". A qualified tag stays: "exposed …" when the prompt says "covered …", "black hair" against "black hair streak". A few aliases count too: "blurry" against "depth of field" / "bokeh", "see-through" against "sheer"; add your own in settings/neg_conflicts.json as {"negative tag": ["prompt tag", …]}. A tag written twice is kept once at its strongest weight, inside weighted groups too. The prompt's own repeats run once as well, where the tag first appears and at its strongest weight (the box keeps what you typed): a repeat is not emphasis, write one weight such as (tag:1.2). Prompt tags that negate anywhere ("no gloves", "nylon not rubber") and long prose phrases never drop anything; LoRA tags, BREAK and embeddings are left alone. The result line lists what was dropped and merged; the picture's record holds the prompt and negative that ran. Why: long negatives gather tags from presets, cards and pasted prompts, and a tag that names what the prompt asks for works against it — on 60 long community prompts "blurry" fought the prompt's own depth of field in 38. Merging repeats alone already changes the details of a picture (same pose and outfit): a picture saved before this, or with hygiene off, whose prompt or negative had repeats or a conflicting tag regenerates differently with it on — turn it off to repeat such a picture exactly (Send to Generate says so for a repeated prompt tag).

**⚖️ Prompt weights & colour bleeding.** Settings → Prompt weights decides how (tag:1.3) acts. Norm-keep (the default since 2026-11-03) multiplies the tag and keeps the rest of its 75-token chunk at its strength, on both of SDXL's text encoders. A1111 (old) is A1111 / Forge's own maths: on SDXL's first encoder it can weaken a chunk full of weighted tags or inflate it 1.5–1.8×, and five skin / hair phrases at 1.5 drew blobs on the cheeks in 7 of 8 pictures (Norm-keep 1 of 8). Compel applies weights 2–5× harder, so weighted background / lighting / colour tags flood their colour onto the character. Keep weights at 1.25 or below on a few tags: when most tags of a chunk are weighted, none stands out. Saved settings tuned under A1111 render a little differently now; a picture records its mode, and Send to Generate says when it differs.

**🎲 Samplers on SDXL.** LMS and PNDM used to fill SDXL pictures with colour noise (4th-order multistep methods are unstable on SDXL); on SDXL-family models (SDXL, Pony, Illustrious, NoobAI) they now run as 2nd-order methods and are clean. PNDM and Heun still leave a little more grain in skies and backgrounds than DPM++ 2M Karras / AYS or Euler — the result line says so on SDXL models.

**🔁 Studio Loop (unattended rounds).** The 🔁 Studio Loop tab (or studio_loop.bat ) renders your saved settings (the 💾 Saved Settings list) round after round without anyone at the computer — for example overnight — exactly as 💾 Load + ✨ Generate would, so Polish, the detail passes, colour strength and pose control all apply. Every picture is scored on the CPU (one face, hands that look off, the card's hair / eye colours and identity when the plan names a card, WD14 tags) and filed under outputs\loop\\ in best / ok / review / reject; a picture with an exposure tag or an artifact (text, watermark, border, several views, a second girl) is rejected; something in her hands that the prompt never asks for (WD14 sees pens and cards, not glowing orbs) keeps a picture out of best. Between rounds a setting that kept nothing for two rounds is parked (the report lists it under “needs a prompt fix”) and one whose pictures you ⭐ in the History tab gets more pictures. A plan is a JSON file in settings\loop\ (copy loop_example.json next to the app): the saved settings, pictures per round, a stop time (HH:MM) or an hour budget, an optional character card, and the tags that reject a picture. The loop starts its own app (close yours first: two apps on one GPU run out of memory) or uses a running one with --attach URL; the app's cool mode / pause while hot apply to every picture; a file named STOP in the run folder ends it after the current picture; your Generate tab's last session is put back at the end. In the tab: make or pick a plan (saved settings, pictures per round, stop time, hour budget, an optional card for the face check), ▶ Start runs it on this app (your own Generate waits its turn between its pictures), ⏹ Stop ends it after the current setting, 🔄 Status shows the log, the report and the best pictures. If the PC restarted in the night, ⏯ Resume goes on where the run stopped (only the picture being drawn is lost), and at the end the best pictures (yours with a ⭐ first) are enlarged 2× into the folder final. Read report.html in the run folder in the morning — or ask an assistant to read report.md and adjust the prompts.

**🧭 Before you press Start: what a setting / a plan will do.** Pick a saved setting in ⚙️ Save / Load Settings and a card under the list says, before you load it: the checkpoint and LoRAs (⚠ when one is not installed here), the sampler / steps / CFG / size, what ✨ Polish does — with Auto, each picture's own framing tag picks the recipe, so a wildcard set is counted over 40 sample draws (e.g. “Cowboy shot — hires 85 %, Full body 15 %”) and the passes shown are the ones that recipe runs —, the wildcards it uses (⚠ when a file is missing: the __name__ would stay as text), and the time per picture: measured, once a Studio Loop run has timed that setting, else a rough estimate at full speed (the pause while hot comes on top). In the 🔁 Studio Loop tab, 📋 Check plan (also shown when you pick a plan) lists every setting with its Polish pick and time, one round's length and how many rounds fit before the stop time / hour budget, and warns first about what would waste a night (a missing setting, model, LoRA, wildcard or card). 🧪 Test run renders ONE picture of each setting in one round — a quick check before you go to bed. ➕ Add folder puts every saved setting of a folder (portraits, scenes, …) into the plan. Saving a plan over an existing one keeps what the tab cannot show (a setting's own count or prompt suffix, the gate). In the morning, pick best / ok / review / reject above the gallery, click a picture and press ⭐: like a ⭐ in History, its setting gets one more picture next round. report.md lists seconds per picture per setting, and a loop ends by itself when three generates in a row fail (the app was closed). “Explore around the keepers” (per plan): from round 2 that share of each setting's pictures re-uses the seed of its best picture so far (the same wildcard picks) with a small variation (strength 0.1, like 🔀 More like this); report.md then also lists the prompt tags (wildcard picks included) seen more among kept pictures and more among review / reject — what to keep in a wildcard file and what to take out.

**📇 Pictures from another run: drag one in, get its recipe back.** Some generators (scripts, batch bots, other forks of this app) save plain PNGs and keep each picture's recipe in a manifest*.jsonl next to them. Put the folder that holds such run folders in Settings → 📇 Run manifest folders. Then drop one of their pictures into 🖼 Image-to-Image (or PNG Info): the app finds its record — by the file's name (names repeat across runs, so the pictures are compared to pick the right run), or, when the browser passes no name, by its pixels against the runs' best/ pictures — and fills the Generate tab with that run's txt2img settings: prompt, negative, checkpoint, the three strongest LoRAs, sampler, steps, CFG, size, seed, hires and the face / hand / eye passes. img2img goes on at 0.4 (close to the picture; 0.2–0.3 closer, 0.5+ looser; Batch Size N = N variations), 🔁 Recreate runs its txt2img settings with its seed (another GPU and runtime: close, not identical), and the Save Settings name is filled in (fork/) so 💾 keeps it as a base for txt2img and the Studio Loop. Warnings say what a 12 GB card should change: LoRAs beyond three (the weakest are left out), files not installed here (with local ones of a related name), a hires fix with as many steps as the base (12 is this app's measured recipe), and the time per picture. img2img itself: Batch Size N now gives N variations (seed, seed + 1, …), 🔬 Max detail runs on an img2img result, the strength goes down to 0.05 for a touch-up, and a ticked hires fix that img2img skips is said.

**🔓 Where content is filtered, and who controls it.** The app itself refuses no prompt: what a picture may show is decided by your prompts and NEGATIVE prompts. Long safety negatives that many presets share are easiest to keep in ONE wildcard file: put __mylist__ in each negative (a wildcard in a negative works like in the prompt; a one-line file is used whole) and edit models\wildcards\mylist.txt to change all of them at once — the settings card under the 💾 list shows which wildcard files a setting uses. The 🔁 Studio Loop sorts pictures, it does not stop the app: each plan has a switch “Reject pictures with exposure tags” (on by default; the plan check says which rule a plan uses), the artifact list (text, watermark, a second person …) is in the plan's gate. One rule is fixed and no plan or switch turns it off: the loop's age guard rejects every picture WD14 reads as a child (loli, child, aged down …, at a low threshold).

**🎴 Every outfit of a card.** Character cards → “🎴▶ Generate every outfit”: each outfit × N seeds (the same seeds for every outfit) with the current settings, then a labelled contact sheet. Pairs already made with the same settings are skipped, so a stopped run resumes. Every picture gets a ⭐ rating (n/5) on the sheet from CPU checks whose models are already cached: one face / at most two hands (a box the hand detector's second look doesn't confirm, such as a turret or a leaf, doesn't count), the card's hair and eye colours and its hair pin on the head crop — with the reasons for anything below 5. After “🧬 Learn her look” (3 or more pictures of her with a face ≥ 100 px — pose and lighting don't matter, but hair and headwear do: include the hats, ponytails and buns of the outfits you will judge; the first use downloads the 150 MB CCIP anime-character model) it also flags a face that is further from her than her own pictures are. Measured on 247 existing pictures: her own held-out pictures flagged ~3 %, a no-LoRA look-alike with her tags up to ~1 in 5, another character with her tags up to ~1 in 3 (tighter references catch more), another girl every time; faces under 100 px are not judged. A warning, not a verdict. With 12 plain daylight references 15 of the 33 outfits of the v3 card were flagged although every picture was her (a hat, ponytail or buns shifts CCIP's fingerprint; references that include such outfits flagged 11 %, and the message then says "check by eye"). Outfits with a hat or hairstyle are therefore flagged only when the face is far off (5 spreads below her references instead of 2: 46 % of her own pictures in such outfits fell under the old margin, 13 % under the new one; another girl is still flagged every time). The colour-specks check is only a note since round 14 (📝 "colour specks — lace, fur or noise? look", no star taken): white lace and fur set it off on good pictures (20 of 21 such flags in a 130-picture check) and it sees only 4 of 10 truly garbled pictures, so look at the picture. A second note, 📝 "a hand may be broken" (round 48, no star), comes from the hand detector's score on each hand's crop: below 0.7 it is right about 9 times in 10 on SDXL pictures (false alarms 3-10 %) but sees only about half of the broken hands.

**⚡ Use the measured recipe.** The button under Steps / CFG fills Sampler, Steps, CFG and PAG scale with the settings that were measured for the family of the checkpoint selected in the Generate tab (the loaded one when none is selected). Only Illustrious / NoobAI has one so far: DPM++ 2M AYS, 12 steps, CFG 6, PAG 2 — measured on five Illustrious / NoobAI checkpoints with one character LoRA: the recipe sits on a plateau (CFG 5, a stronger LoRA, Euler a at 20 steps, a bigger size, CFG rescale, PAG 3 were each no better), while 10-step bases, no PAG and Compel prompt weights cost something. For any other family (Pony, SDXL base, SD 1.5) it says there is no measured recipe yet and changes nothing. It never touches the prompt, size, LoRAs, seed or any default — a fresh install still starts at Steps 20 / CFG 7.5 / DPM++ 2M Karras until you press it. The recipe was measured with A1111 prompt weights (Settings → Prompt weights); the note warns when it is set to Compel.

**🎨 Colour strength (Generate tab, under Quality boosters).** A post-hoc colour scale of the FINISHED picture, for pictures that are too saturated without losing the character: 1 = as drawn (the default: nothing changes for anyone), 0.8 = 20 % less colour, 0.7 = 30 %, 0.5 = the floor (muted, going grey). It scales the CIE-LAB chroma of every pixel and leaves the lightness alone, so lines, shading and contrast stay as drawn and skin / hair / fabric keep their hue (they only get paler). It runs once, after every pass (hires, face, hand, max detail, eyes), so no pass ever reads a scaled picture. Measured on 16 pictures of one recipe (illustriousB + a character LoRA at 0.8, 8 outfits × 2 seeds; the mean HSV saturation against the unscaled picture): −7.7 / −15.5 / −23.6 % at 0.9 / 0.8 / 0.7, lightness unchanged (−0.08 L), the character-identity score (CCIP) unchanged (+0.001 ± 0.003, her own spread is ± 0.02). An RGB (Color enhance) scale cuts the same but darkens (−0.3 L); an HSV scale cuts more but lightens (+1.6 to +2.5 L) and turns red fabric pink. The prompt-side levers cut much less on the same pictures: negative tags (oversaturated, vivid colors, high contrast, saturated colors) −3 %, CFG 5 instead of 6 −7 % (CCIP −0.003), PAG 1 instead of 2 −4 % (CCIP −0.007). It is recorded (`colour` in the imagegen record, "Colour strength: 0.8" in the text), restored by PNG Info → Send to Generate (a record without it sets the slider back to 1), and kept by X/Y, Auto-Loop and the outfit batch. The inpaint buttons (🖌 / 🦋 / 🖐) and 🔬 Sharpen eyes work on a saved picture and do not apply it: set it on the Generate run that makes the final picture.

**🧍 Pose control (Generate tab, under Colour strength).** Pick the pose from a picture instead of describing it. A skeleton (OpenPose style) is read from any picture of a person — on the CPU, ~3 s, with DWPose — and an OpenPose ControlNet makes the NEW picture follow it; the outfit, scene, face and everything else still come from the prompt, so one pose can be used on any outfit. SDXL / Illustrious / Pony checkpoints only; off by default (nothing changes for anyone who leaves it off). How: tick “Use pose control”, drop a picture into the Pose picture box (the skeleton appears next to it and is kept as “(uploaded picture)”), optionally 💾 save it under a name (settings/poses), pick the pose in the Pose list, press Generate. “The picture is already a pose image” uses the picture as it is (a skeleton on black, made elsewhere). “Hide legs” drops knees and ankles: the detector invents knees a cowboy shot or portrait does not show. The skeleton is drawn at the size of the picture you generate (another aspect ratio is fitted and centred, not stretched), so it also fixes the figure's size and position in the frame. Strength 0.8 is the measured sweet spot; 0.4 / 0.6 follow the pose far less, 1.0 holds it tightest. Measured on four poses the prompt alone gets wrong (reaching towards the viewer, arms up, sitting cross-legged, a peace sign), 6 seeds each, same prompts and seeds, rated blind: the pose matched in 4 of 24 pictures with the prompt only and in 18 of 24 at strength 0.8 (10 of 24 at 0.4 / 0.6), the character-identity score down by 0 to 0.04 (most where the face is small). It costs about +10 s over the same picture without PAG (only ≈ +3 s over a PAG 2 picture, which the pose run replaces; the pose model is loaded for each picture and released before the hires pass) and PAG is switched OFF while it is on (the pair reserved 12.7 GB on a 12 GB card and spilled; the result line says “PAG → 0” and the record stores what ran). KEEP the pose words in the prompt (“peace sign”, “arms up”): removing them made it worse (7–10 of 24) — the skeleton fixes the structure, the words say what it means. Hands break more under a pose (12 → 29 % of the hands in the test): pair it with ✨ Polish “— hands” or 🖐 Re-draw hand. The peace sign is the weak case (a single V hand often comes out as a double V). Only the first (txt2img) pass is controlled; hires fix and the face / hand / eye passes work on the finished picture as usual. It is not used for img2img. Files (nothing downloads by itself): the DWPose skeleton files (350 MB, Apache-2.0, models/detectors/) and the OpenPose ControlNet (2.4 GB, Apache-2.0, models/controlnet/xinsir_openpose_sdxl_1.0/) have a SHA-256-checked ⬇ Download button in the accordion; any other OpenPose ControlNet folder you put in models/controlnet/ (config.json + a .safetensors file) appears in the model list. Built-in starter poses: the Pose list starts with your own poses and ends with 16 built-in ones marked ★ (reaching toward the viewer, arms up, sitting cross-legged, kneeling, hand on hip, hands on hips ×2, looking back over the shoulder, leaning forward, peace sign with both hands / one hand, hand in hair, hugging knees, reclining on one arm, standing contrapposto, waving; cowboy, portrait and full-body variants). They are keypoints only (no picture, no character) shipped in ImageGenApp/poses/; they can't be overwritten or deleted — save a copy under your own name to change one. Tested on a character card (3 outfits × 2 seeds each, strength 0.8, Polish “— hands”): the pose matched in 93 of 96 pictures (every pose at least 4 of 6), and 16 of 128 re-drawn hands were broken (12 %; arms-up hands are often hidden). 🗺 Composition (depth) mode: the “Control type” radio turns the same box into a depth control — drop a picture (its depth map is made on the CPU in about 2 s with Depth-Anything-V2-Small, Apache-2.0, 99 MB, models/depth/) and the new picture keeps that picture's figure, framing and hand shapes while the prompt dresses it again (re-create or re-dress a picture). Strength 0.5 by default, 0.4–0.8. Measured on four of her pictures × 4 seeds against a skeleton of the same pictures, rated blind: the composition matched in 14–15 of 16 pictures (0.5 / 0.8) against 11 of 16 for the skeleton (a double V stays a double V), her face stayed (identity score 0.93 against 0.90 for the skeleton) and fewer hands broke (32 % against 60 %, no hand pass) — but the source's clothes and surroundings leak through the silhouette in about 1 picture in 4 (a jacket, a flared skirt, a cape), hence 0.5: higher copies more of them. The depth map is therefore flattened to 8 flat layers before it is used (the fine relief of collars, cuffs and jackets is what the clothes leak through): on 3 sources with a distinctive garment (a jacket and loafers, a cape, a maid outfit) × 4 new outfits × 2 seeds the source's garment came through in 14 of 24 pictures with the raw map and in 1 of 24 with the flattened one (a cape still leaks partly), the composition stayed (pose error and her identity score unchanged), but hands come out a little worse (broken 23 % → 37 % of ~40 hands in a blind rating, not significant: pair it with Polish “— hands”). Cutting the depth guidance short (control_guidance_end 0.4–0.8) and blurring the map did not help (the garments are set in the first steps; blur loses the hands). Same cost as the pose control (PAG off, about +10 s, the 12 GB card full). The depth map is not stored: the record keeps the model, the strength and a hash of the map, and restoring a picture needs the source picture again (Send to Generate says so). Depth ControlNets: the Apache-2.0 xinsir depth model (2.4 GB, ⬇ in the box; checked on 4 pictures: composition matched 4 of 4, identity score 0.93) or any depth ControlNet folder in models/controlnet/ (its name says depth). Saved poses and the ★ starters stay skeleton-only, and Polish Auto's “— hands” rule is for the skeleton mode only. It is recorded (`pose_control` in the imagegen record: model, strength, the keypoints; “Pose control: model, 0.8” in the text), restored by PNG Info → Send to Generate (a missing pose is rebuilt from the record's keypoints), kept by saved settings, the last session, Auto-Loop and the outfit batch, and X/Y has a “Pose strength” axis (a pose must be chosen) and a “Pose” axis (pose names separated by commas — built-in ★ or your own, the ★ and capitals optional, a unique part of a name is enough — and “none” for a cell without pose control; each cell turns pose control on with its pose, strength and model from the controls; pose words in the prompt compete with the skeleton, so leave them out when comparing poses).

**🔬 Sharpen eyes (Upscale tab).** For a picture that already exists — made here (any time, also before round 14) or anywhere else: Real-ESRGAN 2× of the picture, then the eye pass on the 2× picture, using the picture's own settings: its prompt, seed, sampler and eye style / denoise from the saved record, and — when they are installed — the checkpoint and LoRAs it was made with (they are loaded for the job and stay loaded). If its checkpoint is not installed, or the picture has no record, the loaded model is used and the result says so (the eyes may look a little different). Refused with a message, nothing saved: no face found, a 2× result over 64 MP, a picture that already is max detail, a Pony-family model (the eye pass softens it). It lives on the Upscale tab rather than PNG Info because the result is an upscaled picture and that tab already carries the picture's record forward; PNG Info stays a viewer. Measured on six full-body pictures of one character (illustriousA ×5, illustriousB ×1; 4 from before the Max detail option): eye detail ×6.2 at the same display size, face sharpness ×1.9, identity unchanged (CCIP +0.007), 1–2.5 min per picture on the full-power laptop (a checkpoint switch adds ~1 min). The result is saved next to the others with the record updated (Max detail + Eye detail), so PNG Info → Send to Generate shows it. For a whole folder: under “Batch — upscale a whole folder” the button 🔬 Sharpen eyes for every picture in this folder does the same for each PNG / JPG / WebP and writes outputs/sharpened_/ (the originals stay). It pauses while the laptop is hot before each picture, groups pictures made with the same checkpoint to save model switches, and skips with a reason what it cannot do: no face, a 2× result over 64 MP, a picture that already is max detail, a Pony-family model; a picture without a record uses the loaded model and the summary says so. ⏹ Stop after this picture ends it between pictures — the finished ones are kept. Measured on 4 existing full-body pictures: eye detail ×6.1, identity unchanged, about 2 minutes per picture (full-power laptop). For your favourites: in the 🗂 History tab the button 🔬 Sharpen eyes for every ⭐ favourite runs the same job over all pictures you starred and writes outputs/sharpened_favourites/ (the originals stay). A favourite that already has its result there is skipped, so pressing it again only does the new ones; a favourite whose file is gone is listed as not found; the other skips, the thermal pause and ⏹ Stop after this picture work as for a folder.

**🖌 Inpaint.** Paint over any area and describe what should be there; only that area is redrawn, at native resolution, with your model, LoRAs and seed. Good for small things — measured: to swap a hair ornament use 🦋 Swap (paint over the whole old one — what is outside the paint stays —, type the new one: a single pass at denoise 1.0 with a hair-only prompt — at 0.9–0.95 the old shape still shows through as lace, 0.75–0.85 gives a hybrid; it also adds earrings and a choker — paint the lobe / the neck band — and a hat if you paint the WHOLE hat, its crown above the head too: a mask over the hair only gives no hat), an expression ~0.5 deepens a smile and ~0.65–0.8 opens a closed mouth (illustriousB opens it at ~0.5). It uses the evenly spaced version of your sampler so denoise means what it says, and the Steps value is what runs at any denoise (as in A1111). A garment recolour can't be done this way (up to 0.95 the colour stays, 1.0 over a body-sized area draws a new figure) — use same seed + edited prompt.

**⏩ DPM++ 2M AYS.** NVIDIA's Align-Your-Steps schedule: about the quality of 25 steps in 10–12. The Karras samplers really use Karras sigmas (as in A1111).

**🎚 PAG / FreeU / CFG rescale.** PAG 2–3: cleaner structure and backgrounds (~1.5–2× time). FreeU: more detail and contrast. CFG rescale: tames burned colours; automatic 0.7 for v-prediction models (NoobAI v-pred).

**🎲 Wildcards.** {a|b|c} picks one option per image, {2$$a|b|c} two, {3::a|b} weights a; __outfit__ picks a line from wildcards/outfit.txt (add your own .txt files). Picks follow each image's seed; the SD→SDXL Bridge resolves them from its seed too (the same picks in both stages, the template saved in both records).

**🎴 Character cards.** Checkpoint + LoRAs + character tags + outfits + size/CFG/steps in one click. “Build from LoRA slot 1” turns a character LoRA's trigger words and Civitai example prompts into a card with outfits. “📌 Save as this checkpoint's profile” remembers the LoRA weights, CFG, sampler and boosters (PAG, face detail …) that suit the selected checkpoint; 🎴 Load applies the profile of whichever checkpoint is selected, and the card's defaults for the others. A card or a profile may also carry a 🎨 Colour strength (a "colour" value of 0.5-1 in its file): 🎴 Load sets the slider to it (a card without one leaves the slider as it is), 📌 saves the slider's current value, 💾 Save keeps it.

**🌉 SD→SDXL Bridge.** A base picture from an SD 1.5 model refined by an SDXL / Pony / Illustrious model (img2img, denoise ~0.4): the same seed in both stages, an SDXL prompt of its own (empty = the stage-1 prompt), <lora:name:0.8> tags in the prompt go to the SD 1.5 stage, {a|b} / __name__ wildcards are resolved from the seed (the same picks in both stages; both PNGs keep the template). On a 12 GB card, or whenever free memory (RAM + page file) is short, one model is freed before the other stage and reloads with its LoRAs. Measured with 24 + 24 steps, 512×768 → 832×1216: ~83 s cold, ~55 s warm, no memory spill. Both stages are saved with their records (stage 1 txt2img, stage 2 img2img with the stage-1 picture as its source).

**Training: SDXL.** The trainer used to hold the base model in fp32 (an SDXL UNet alone is 10.3 GB): on a 12 GB RX 6800M it spilled into shared memory, 3 steps in 14 minutes. For an SDXL model on a GPU under 20 GB it now keeps the frozen base (UNet, text encoders) in fp16, the LoRA parameters in fp32, runs the forward passes under fp16 autocast and scales the loss (a step with a non-finite gradient is skipped and the scale halved). Measured on the 12 GB card (illustriousB, 16 pictures, rank 16, 640 steps): peak 10.0 GB of VRAM with nothing in shared memory, about 6 s per step (63 min including the pauses of Power-limited mode), Prepare ~7 min, the loss finite throughout. The result carries the character at weight 1.0: face similarity to her references (CCIP) 0.95 against 0.80 for the same prompt without the LoRA and 0.87 for a downloaded character LoRA; by eye her own ornament instead of the model's coloured butterflies. A GPU under 11 GB is warned (SD 1.5 trains in ~7 GB). Prepare also refuses a model load that would not fit into free memory (RAM + page file) instead of crashing, and the base model is released from memory when a training ends. On the full-power charger the same training runs ~3.3–3.8 s per step (1,000 steps ≈ 55–68 min, about 3–11 min of it paused for heat; 11 GB of VRAM at the tallest picture shapes). On a slow USB-C charger the battery fell ~50 % per hour of SDXL training (100 → 53 % in 58 minutes): train an SDXL LoRA at home, plugged in properly. 

**Training: Epochs.** How many times the trainer sees every image. Measured on 16 pictures of one character (SD 1.5, rank 16, LR 1e-4, prompt = trigger + her core tags; face similarity to her references, CCIP, 1.0 = her): no LoRA 0.77, the 320-step file (20 epochs) at weight 0.8 0.89, the 800-step file (50 epochs) at 0.8 0.87 and at 1.0 0.94 — the weight mattered more than the steps. Speed (SD 1.5): 1.4 s per step on the RX 6800M laptop with a slow USB-C charger, 0.7 s with the full-power charger, once ZLUDA has compiled the backward kernels (the first training on a PC spends ~6 more minutes on that): 800 steps = 18.5 / 9.4 min. Set 'Save checkpoint every N epochs' to 10 to keep the in-between files and compare them: each save shows a message, and the Generate tab's 🔄 Refresh lists the new file while the training still runs. 

**Training: Style comes from the pictures.** A LoRA copies its dataset's whole look — saturation, line weight, contrast — not only the character. Measured: a set of hand-drawn pictures 25 % less saturated than a generated set gave a LoRA that made pictures ~30 % less saturated, but it learned the drawing style instead of the face (face similarity 0.92 against 0.94 for a LoRA trained on one consistent look, and trigger-only prompts failed). Train the identity on pictures with one consistent look; for paler pictures use 🎨 Colour strength afterwards.

**Training: trait tags.** Trait tags in the captions stay tied to those tags, not to the trigger. The WD14 auto-tagger writes the trigger first and then every tag it sees — hair colour, eye colour, the ornament — so after training the trigger word alone does not bring them back. Measured (16 pictures of one character, 800 steps): a prompt with only the trigger drew black-haired girls like the model without the LoRA; trigger + her core tags (blonde hair, green eyes, long hair, the hair ornament) at LoRA weight 1.0 drew her (face similarity 0.94 against 0.77 for the same prompt without the LoRA), with her black ornament instead of the model's coloured butterflies. So either put the core tags in the prompt (the 🗝 keyword chips under the LoRA slot do it: ✨ Add character tags), or delete the tags that describe her from every caption so the trigger has to carry them — Train tab → Step 3, Let the trigger carry the character (off by default) does the second for you at Prepare: it leaves out of every caption the tags present in at least N % of the captions (the caption files are not changed). Measured on the same 16 pictures and 800 steps (SD 1.5, 4 seeds, face similarity to her references, CCIP): trigger-only prompt 0.41 without the option, 0.67–0.73 with it at N = 80 (blonde hair in 3 of 4 pictures instead of 0 of 4; the eyes still unreliable, her ornament drawn as a plain ribbon, one picture still black-haired); trigger + her core tags 0.87–0.94 without the option, 0.86 with it. The option also leaves out scene tags the pictures share (standing, smile, full body: 17 of ~40 tags at N = 80), so the LoRA draws those by default. Lower N leaves out more.

## Fix history (don't reintroduce)

1. **ZLUDA v5 + ROCm 7.1** → `hipErrorNoDevice`; v5 is built for the ROCm 6 ABI. Use ZLUDA v6 (v5 since removed).
2. **Batch files crash instantly** → UTF-8 bytes / unescaped `)` in `if` blocks (see conventions).
3. **Gradio stuck on "Loading…/加载中"** → CDN refs removed from `gradio/templates/frontend/index.html`,
   `font_mono` set to local fonts, `<meta name="google" content="notranslate">`, explicit Dropdown values.
   Re-apply the index.html patches if gradio is upgraded.
4. **`cannot import name 'cached_download'`** → diffusers 0.25 vs new huggingface_hub; use diffusers 0.36.
5. **Chrome "C.DLL not found"** → `zluda_with.exe` injected into Chrome; launchers use PATH injection.
6. **Civitai 0 results / rating 0.0** → param names + thumbs counts (see Civitai API). The param names changed
   again by 2026-09-26 (`types=` / `baseModels=`); results are now also filtered locally.
7. **LoRA black images** → base mismatch (SD 1.5 LoRA on SDXL); UI shows a compatibility warning.
8. **ONNX TracerWarnings** on first export → suppressed; harmless.
9. **gfx1031 rocBLAS Tensile crash** (`hipErrorFileNotFound 301`) → 84 MB gfx1031 `rocblas.dll` in
   `therock_sdk\bin`, gfx1031 Tensile library via `ROCBLAS_TENSILE_LIBPATH`. (`HSA_OVERRIDE_GFX_VERSION` was part of
   this fix but is ignored on Windows — removed 2026-09-27; see gfx1031 audit below.)
10. **NaN latents / garbage VAE** → MIOpen under ZLUDA; cuDNN disabled (2026-09-25). The old
    `AMD_SERIALIZE_KERNEL=3` + CPU-VAE workarounds were removed.
11. **img2img makes everything slow** → `from_pipe()` fp32 upcast of shared modules (2026-09-25).
12. **SDXL LoRA load segfault** → `Module.cpu()` under ZLUDA; fuse on GPU (2026-09-25).
13. **Accel-TE ran on the dGPU on the laptop** → hardcoded DML id 0; now looked up by name.
14. **The old make_zip.ps1 would ship api_keys.json, LoRAs, outputs** → exclusion list fixed (2026-09-26); the
    script isn't in the repo any more — any packaging script must leave out `settings/`, `models/`, `outputs/`.
15. **Seeds saved as -1** → real per-image seeds (batch: seed, seed+1, …) in filenames and PNG metadata.
16. **Upscaler returned black images** → 512 px DML tiles exceeded Windows' ~2 s GPU watchdog (TDR); DML tiles
    capped at 256, CPU at 384, blank output retried on CPU.
17. **Unloaded models kept their VRAM** (frame-held pipeline, see above) — Bridge got slower every run.
18. **SD inpainting always failed** → `AutoPipelineForInpainting` imports CogView4 (needs transformers' GlmModel);
    use the concrete SD 1.5 / SDXL inpaint pipelines.
19. **Edge-case pass (2026-09-27)** — each found by a test in `run_tests.py`:
    Gradio 4.19 passes slider text boxes through unchecked, so `app._clean_gen_args` makes Generate / Auto-Loop /
    Bridge inputs safe (sizes → multiples of 8 in 256–2048, seed ≥ 2⁶⁴ crashed torch → wrapped to 32 bit,
    img2img steps×strength < 1 → steps raised, None/NaN → defaults) and reports each change under the result;
    `_fit_init_image` caps img2img inputs (SD 1.5 1280 px, SDXL 2048 px; a 4000 px photo spilled VRAM) and lifts
    tiny ones to 64 px; upscale refuses > 64 MP output. `prompt_syntax`: `(solo)1girl` lost its "1", hundreds of
    nested brackets raised RecursionError. PNG Info: prompts weren't HTML-escaped (`<lora:…>` vanished), A1111
    JPEG/WebP EXIF UserComment is in the Exif sub-IFD (was read from IFD0 → never found), NovelAI JSON and ComfyUI
    graphs are recognised, files are closed after reading. Civitai file names are sanitised (`../`, `:` …, CON),
    null `stats`/`modelVersions`/`images` no longer crash cards. Preset/settings names are sanitised and
    `API_KEYS` (case-insensitive on Windows) can no longer overwrite `api_keys.json`. VRAM estimate reads the
    checkpoint header (Pony/Illustrious were counted as SD 1.5). `IMAGEGEN_GPU=abc`/empty crashed `config` import.
    `.bat` launchers: `%VAR%` inside `( )` blocks broke for paths like `Program Files (x86)` (tested from
    `D:\IG Test (x86) & co\…`), `--port --no-pause` took `--no-pause` as the port, em-dashes in two .bat files.
20. **VRAM stayed held after switching models** (1.6–2 GB, SDXL peak 11.5 of 12 GB) → pyparsing's packrat cache kept
    Compel's frames (→ text encoders) alive, and `_unload()` kept the cached inpaint pipe. See "Unloading must
    actually free VRAM". Found by the 2026-09-27 regression run (`VRAM: … held` after SD 1.5 ↔ SDXL switches).
21. **"DPM++ 2M Karras" wasn't Karras** (no `use_karras_sigmas`) → see "Samplers, AYS, …"; old records map to
    "DPM++ 2M". Same section: FreeU crashed under ZLUDA (cuFFT) → CPU FFT fallback.
22. **Two GPU jobs at once crashed the process** (2026-09-30): Gradio 4 limits concurrency *per event*, so Generate
    ran while an X/Y grid (or Auto-Loop / Bridge / Inpaint …) was running; both loaded models / fused LoRAs on the same
    pipelines → access violation in safetensors `load_file`. `app._serialize_gpu_events()` puts every function in
    `_GPU_FNS` into one queue slot (`concurrency_id="gpu"`, limit 1); Stop, typing helpers, CPU taggers stay free.
    A renamed GPU callback fails the test (`_GPU_FNS` names must exist).
23. **Audit round (2026-09-30)** — a separate session audited the repo (report: 33 findings); fixed with tests:
    **GPU jobs** — `app.gpu_job` marks handlers (the LoRA Apply/Remove/Clear buttons and Train → Prepare were outside
    the group) and `_serialize_gpu_events` runs every GPU handler under `_GPU_LOCK` (a plain `threading.Lock` held for
    the whole job, generators until they finish — an RLock failed: Gradio resumes generators on other pool threads,
    the release raised and the lock stayed held, hanging later jobs). Stop buttons have **no `cancels=`**: a cancelled Gradio task released the queue slot
    while its thread still ran, and the next job started beside it. Stop sets `_generation_abort`; the job ends at its
    next step / phase check. **`--cpu`** deadlocked at start (torch imported first on two threads) → `import torch`
    before `preload_tokenizer()`. **VAE-only change** returned "Already loaded" → `load_model(vae_path=KEEP_VAE)`
    default, an explicit different VAE reloads. **Stop / OOM during hires, hand or face detail** now keeps and saves the
    previous stage's images (`_post_pass`). **DPM++ SDE (Karras)** ignored the seed (torchsde Brownian tree seeded from
    the global RNG) → `sampling._seed_sde_noise` passes the per-image seeds (`noise_sampler_seed` list). **PNDM** gets
    `skip_prk_steps` (SDXL configs lacked it: errors below 4 steps). **Kaomoji**: `>_<` / `:<` opened a bracket in
    `split_tags`; Compel read `+_+` as `+_` ×1.1 → `prompt_syntax._TRAILING_SIGN` escapes such signs and a patched
    Compel `Fragment` unescapes them. **Secrets**: stored Civitai / HF keys are no longer component values (Gradio
    serves those in `/config`); `civitai_client.scrub` removes `token=` from errors. Also: X/Y descending ranges /
    zero steps, cleared number boxes (Auto-Loop flag stuck), progress bars (hires stuck at 0, detail at 38 %), gallery
    state after X/Y / Inpaint / Auto-Loop, same-name Civitai versions (+ version-keyed `.part`), save-name sanitising,
    LoRA info panel "SD 1.x", v-pred false positives, detector download retried after 5 min, img2img 0-step edge,
    inpaint records without "Recreate", record-only PNGs, OCR language combos, `_fit_init_image` slivers, dataset
    prep (same stems, alpha, EXIF), companion-TI scan (header-only, `weights_only=True`), SmartSplit notes what it
    skips, ESRGAN DML session released before the hires img2img, Electron second instance / announced port, sampler
    fallback recorded as what ran.
24. **LMS / PNDM garbled SDXL** → 4th-order Adams–Bashforth: blow-up in the last steps and hue noise from order-3/4 steps
    → lower order at the end + never above order 2 on SDXL-family pipelines (2026-10-02).
25. **SDXL checkpoint load killed the app (0xC0000005)** when Windows commit ran out → `commit_problem()` refuses with a message.
26. **Upscale tab dropped the `imagegen` record** → `_carry_params()`.
27. **LoRAs not re-applied after a checkpoint switch** (2026-09-28 → 10-02) → snapshot started in `_reload_all_loras` when missing.
28. **No LoRA loaded with `HF_HUB_OFFLINE=1`** → `weight_name` passed to `load_lora_weights`.
29. **`install_rocm.bat` couldn't find `rocm_env.py`** (2026-11-02): a stray carriage return in the path; the launcher test counts bare CRs now.
30. **`smoke_gpu.py` passed a refused model load** (2026-11-02): it now asserts that the load message starts with ✅.
31. **`launch.bat` never used native ROCm on a PC with only `python-rocm\`, and pip failed on too deep a folder with "No such file or directory"** (2026-11-02): see "Native ROCm PyTorch". Found on a fresh clone; a used checkout hid both.
32. **Settings offered GPUs native ROCm can't reach** (2026-11-02): picking one said "install torch-directml"; under `--gpu 1` the card showed as selected and the 780M twice, and the upscaler and the VRAM estimate read the card's memory. See "Native ROCm PyTorch".
33. **Pause while hot showed ✅ on a PC with no thermal zone**, where nothing can ever wait: a warning now.
34. **The Bridge counted VRAM, not commit:** on a 16 GB card it held both models and took free commit to 0.3 GB. See "SD→SDXL Bridge".
35. **SD watermark removal drew new letters** over the mark, with "no text, no watermark" in its prompt and a ✅ on screen; at strength 1.0 it also drew clothes or a face. See "Watermark remover".
36. **Every ONNX export failed on torch 2.14, and a failed export on any backend left the model on the CPU:** the next picture died with "Expected all tensors to be on the same device". SmartSplit's status said ✅ all the same.
37. **The NPU worker froze the app:** `NPUBridge._recv` never enforced its timeout and nothing read the worker's stderr pipe, which its 1200 lines of start-up output filled.
38. **SmartSplit's labels and devices:** "VAE → CPU" ran on the dGPU and was labelled CPU; "Text Encoder → CPU" stayed on the CPU after SmartSplit was turned off; the worker stayed in memory; the labels now say where a stage really runs (XDNA1's float CLIP = CPU, see "SmartSplit & NPU").
39. **Auto-Loop counted the batch a Stop interrupted** ("2 batches, 1 image"); accelerated text encoding exported 3 GB before finding out there was no iGPU; BLIP's load could take free commit to 0.5 GB beside an SDXL model (a generation model is unloaded first when under 5 GB).
40. **`setup.ps1` failed on a new PC at its first step** (2026-11-02): it took get-pip.py unpinned, and that day's version starts its bundled pip in a way pip's own Windows check refuses ("To modify pip, please run…"). A pinned pip wheel now. `setup.bat` also clears a PowerShell 7 `PSModulePath` ("Get-FileHash is not recognized") and keeps its error code. Found only by running it on a fresh clone.
41. **SmartSplit's iGPU stages asked DirectML for its default adapter** (2026-11-02): on the laptop that is the RX 6800M, so its "iGPU" text encoder and VAE ran on the card. They take the iGPU's DXGI number now (see "Native ROCm PyTorch").
42. **Accelerated SDXL text encoding ran the commit out on a GPU backend** once DXGI found the iGPU without torch-directml: its export after one SDXL picture took free commit under 1 GB. It stays off on GPU backends now.
43. **An SDXL LoRA Prepare was refused after any other GPU work on native ROCm** (16 GB asked, 13.9 free after a caption run): the trainer's copy-on-write load. It uses the read-only mapping now.
44. **Cached helper models added up to a crash:** a ZLUDA session that had run the Generate, Upscale (Real-ESRGAN) and Sharpen-eyes handlers took free commit to 0.8 GB when the watermark detector started EasyOCR. `memory_guard.make_room`; a VAE export also kept 10 GB of commit (no `no_grad`).
45. **`download_models.py` counted a half download over 100 MB as complete** and pulled unpinned files: commit-pinned URLs, SHA-256, a `.part` renamed only when it matches. Prepare's summary said "0 images" for a folder it never read after a memory refusal.
46. **The trainer's last step under ZLUDA ran the commit out:** its whole-model `.cpu()` at the end (skipped on native ROCm since 2026-11-01) held a second ~7 GB copy beside the GPU's, and free commit fell from 7.1 to under 1.4 GB after an SDXL run. Skipped on every GPU now; the model is released right after anyway.
47. **A preflight used as a question released models:** with the memory guard inside `commit_problem`, the Bridge's check unloaded the SD 1.5 it was asking about, whose "kept" line then lied. `check_only=True`. The refusal also said "about 13 GB" with 13.1 free: it shows one decimal now.
48. **The ⭐ rating counted a ship turret or a leaf as a third hand:** it counted the hand detector's raw boxes. On the RX 9070 XT bench's 474 test pictures (2026-11-02, 469 with one face) 3+ raw boxes came from 7 distinct pictures, a real third hand in 2 of them (both checked by eye); the rest were a turret, a leaf, a bench edge and a picture corner. It counts the boxes the second look (`detail_tools.confirmed_hands`) keeps now, which flagged exactly the 2. Studio Loop's scoring uses the same rating.
49. **SmartSplit's timing line charged the UNet's work to the VAE, and called the 780M a dGPU** (2026-11-02): the UNet stage read the clock while the GPU was still running the queued steps, so the VAE stage that waited for them got the time (with the app on the 780M: UNet 3.4 s, VAE on the iGPU 30 s; really 33 s and 2.4 s; on the RX 9070 XT the VAE's 1.8-2.7 s were 1.3 s). The stage waits for the GPU before it reads the clock now, and the UNet's label says iGPU when the process runs on one.
50. **A Studio Loop plan with a misspelled Polish entry ran every picture without Polish** (2026-11-02): Gradio passes a dropdown value it doesn't list straight through, and the app's `polish.clean_choice` makes it `(off)`, with nothing on screen. `loop_plan.clean_plan` refuses it now and names the entries, as it already did for a bad `stop_at`. Found by a static check of every plan in `settings/loop` (each preset's settings file, checkpoint, LoRAs, VAE and wildcards resolve; nothing else was wrong).
51. **Studio Loop filed a picture as 'best' with something in her hands that the prompt never asked for** (2026-11-03): a pen, a playing card, a key, a glowing orb. `loop_plan.stray_hold`: WD14 `holding*` at 0.35 or more and no 'holding' in the picture's prompt adds a reason and keeps it out of 'best' ('ok'; never a reject). On the 144 pictures of the A/B in "Prompts" it found 5 of the 16 such pictures (the pen and the cards) and flagged nothing else; glowing orbs and keys go unseen, so the remedy is the prompt.
52. **Civitai's ▶ Next went past the last page** (2026-11-03): the button is disabled there, but an API call or a quick double click showed "Page 2 / 1" with empty cards; `do_next_page` stops at the last page now. Found by driving 35 of the app's non-GPU endpoints through the real app over HTTP (hardware / model refresh, model info, the measured recipe, size presets, Polish, the prompt helpers, saved settings, the character card, LoRA compatibility / keywords / core tags / Civitai triggers, Civitai search, PNG Info read / tags / Send to Generate, interrogate, the Train tab's scan and WD14 tags, the Studio Loop tab, poses, three preferences): the other 34 returned what they should. The History tab's select / star / open are gallery-click events and were not driven.
53. **ONNX Runtime's DirectML numbers are DXGI's, not torch-directml's, and a Vega iGPU can't take a stage** (2026-11-03, measured on the RX 6800M laptop under ZLUDA from the GPU memory per adapter): DXGI / `device_id` 0 = the Vega iGPU, 1 = the RX 6800M, no `device_id` = the RX 6800M, while torch-directml calls the RX 6800M 0 — so the upscaler (torch-directml's number first) put its "dGPU" session on the Vega, and accelerated text encoding put its "iGPU" encoders on the RX 6800M. `dxgi.adapters()` now carries each adapter's DeviceId and LUID, and every DirectML number comes from it. Once SmartSplit really used the Vega, its SD 1.5 VAE decode took 8 s (the RX 6800M 0.5 s) and then hung it (DXGI 887A0006, a driver reset of the GPU that drives the screen): `dxgi.offload_igpu()` gives a Vega-class iGPU no stage (found by its DXGI DeviceId: Windows names the laptop's only "AMD Radeon(TM) Graphics"), SmartSplit says "Nothing to offload to" with the reason, its iGPU sessions fall back to the CPU instead of DirectML's default (the dGPU), and the accelerated text encoding box says why it stays off. A 780M is not affected.
54. **The chosen GPU wasn't torch's current device under ZLUDA** (2026-11-03): `config.get_device` returned `cuda:N` but never selected it, and HIP shows every GPU under ZLUDA, so whatever said plain `cuda` or read device 0 used GPU 0 whichever was chosen: EasyOCR (which also wraps its models in `DataParallel` over every visible GPU and wants them on cuda:0: "There is an imbalance between your GPUs" in the log), SmartSplit's UNet, the trainer, the Bridge's card-size check, the iGPU commit margin, the memory statistics. `get_device` calls `torch.cuda.set_device(N)`, the device-0 reads read the current device, and EasyOCR gets `config.DEVICE` and plain modules (on the RX 9070 XT under ZLUDA it read the same text and boxes as on the CPU). Native ROCm shows only the chosen GPU, so nothing changes there; `smoke_gpu.py` 8/8 on both.
55. **Native ROCm's detail passes reset every cuDNN flag** (2026-11-03): `torch.backends.cudnn.flags(enabled=False)` also set `deterministic`, the TF32 / precision switches and a benchmark limit (MIOpen warned about it in every process) for the length of each crop pass; only `enabled` is switched now, and put back after an error too.
56. **A fresh install warned at every start, and two docstrings were invalid on Python 3.12** (2026-11-03): with no checkpoint yet the Train tab's base model held `""` outside an empty choice list (Gradio 4.19's "value … not in the list of choices"); one explanatory entry with the value `""` now, and 🔄 Refresh keeps it. `\p` / `\|` in docstrings printed a SyntaxWarning at every start in the native environment and will be errors in a later Python; a test compiles every file with warnings as errors. Found by reading every log of the last three days for errors and warnings (the rest were library notices or errors the tests inject); ruff's bug rules (undefined names, redefinitions, loop closures, repeated keys, mutable defaults) found nothing else. The History tab's gallery clicks (select, ⭐, the ⭐-only search, a file gone since the search) have a test now: no bug there.
57. **On native ROCm the watermark detector's OCR ran on the CPU, 11× slower, and could not run on the GPU as it was** (2026-11-03): `_get_ocr_reader` sent EasyOCR to the CPU whenever MIOpen was on (a ZLUDA rule), and that torch has no MKL: 1.3-1.7 s a picture. On the GPU with MIOpen on it fails: its VGG's batch norm needs a MIOpen kernel built at run time, which the ROCm 10.1 wheel can't build (`'type_traits' file not found` → `miopenStatusUnknownError`). It runs on the GPU now with MIOpen off for the call only (`_readtext`): 0.12-0.15 s a picture, the same text and boxes as on the CPU (4 pictures, within 3 px). No other model the app runs on the GPU has batch norm (the depth and pose estimators are ONNX on the CPU).
58. **The DirectML backend was broken in three ways** (2026-11-03, its first `smoke_gpu.py` run): every inpaint / face / hand / eye pass and the SD watermark fill raised "Cannot set version_counter for inference tensor" (they ran the pipeline under `torch.inference_mode()`, which torch-directml can't take in CLIP's embeddings; the pipeline encodes the prompt itself there): `sampling.grad_off` uses `no_grad` on DirectML. Models went to DirectML's default adapter (`torch_directml.device()`), not the chosen one, so `--dml --gpu 1` ran on the other GPU: `sd_pipeline._dml_index`. SD 1.5 decoded on DirectML in fp16, 13/255 off the fp32 decode, and a decode there corrupted the generations after it (latents off by up to 26, once NaN; the same seed gave another picture): it decodes on a CPU fp32 copy of the VAE now (2.2-3.2 s for 384×512). The RX 9070 XT through DirectML passes the smoke test 8/8 with it. The 780M through DirectML still draws NaN pictures now and then with no DirectML decode at all (one clean run of three): torch-directml 0.2.5 and that driver; it runs clean on native ROCm (11/11).
59. **`smoke_gpu.py --ckpt` / `--xl-ckpt` ignored a path** and ran the first checkpoint of that family without a word; a path works now and a name that matches nothing stops the run.
60. **DirectML on an integrated GPU says so at load** (2026-11-03): a 780M through DirectML drew black (NaN) pictures now and then (torch-directml 0.2.5; native ROCm runs it clean) and the laptop's Vega hung its display driver under DirectML, so both pipelines add a warning line under "✅ Loaded" when the DirectML adapter is an integrated GPU (`sd_pipeline._dml_igpu_note`). torch-directml ends adapter names with a NUL character, which SmartSplit's status line carried; it is stripped now, as app.py already did.
61. **`launch.bat --dml` ran DirectML on the 780M, and so did every plain `python-3.10` process** (2026-11-03, 8700G bench): the launchers pass HIP's automatic GPU pick (the RX 9070 XT is HIP's 0) as `IMAGEGEN_GPU`, and DirectML read it as its own number, where 0 is the 780M; with no `IMAGEGEN_GPU` at all it took 0 too, so the CPU test suite's `config.DEVICE` was the 780M. The launchers now mark their own pick `IMAGEGEN_GPU_AUTO=1` (not with `--gpu N`), and without a chosen GPU `config._dml_device_index` takes the first discrete GPU by name; a chosen number stays torch-directml's own, and Settings' choice drops the mark. Checked on the bench by device name only (no work on the 780M): no `--gpu`, the launcher's pick and a plain process now resolve to the RX 9070 XT, `--gpu 0` to the 780M as asked. On the RX 6800M laptop HIP's 0 and torch-directml's 0 are both the RX 6800M, so nothing changes there.
62. **SmartSplit's DirectML split read an RX 7800 XT or an RX 7600 as the iGPU, and offered a Vega iGPU a stage** (2026-11-03, a review of Fix history 53): its own keyword list matched "780" / "760" anywhere in a name, so on such a card with an iGPU the card became the "iGPU" and the iGPU the UNet's "dGPU"; it uses `hardware_detector._classify_gpu` now. And under `--dml` the split marked the iGPU stages available from torch-directml's names before Fix history 53's check ran, so a Vega iGPU still got the split while its ONNX sessions ran on the CPU; `dxgi.offload_igpu()` decides there too now, and SmartSplit says "Nothing to offload to" with the reason on both backends.
63. **SmartSplit's DirectML split hung on PNDM and decoded on DirectML in fp16 while it said CPU, and neither SmartSplit loop seeded Euler a** (2026-11-03, found by running the split on the RX 9070 XT for the first time, its text encoder and VAE on the CPU, nothing on the 780M): the split's loop put the scheduler's timesteps on DirectML, and PNDM's `alphas_cumprod[timestep]` (a CPU table indexed by a DirectML tensor) never returned, so it hung at step 1 (the normal DirectML path ran PNDM fine); the timesteps stay on the CPU now. Its VAE decoded on DirectML in fp16, 8.99/255 off the fp32 decode of the same latents, while Settings, the banner and `SmartSplitConfig.auto()` said CPU and Apply set `igpu_directml` for both stages (the split exports nothing and runs the text encoder on the CPU): a CPU fp32 copy decodes now (~2.5 s for 384×512, as in Fix history 58) and Apply sets CPU. Both SmartSplit loops also called `scheduler.step` without the seed's generator, so a sampler that draws noise in a step drew unseeded noise: Euler a gave another picture every run with the same seed (25-28/255 through the DirectML split, 40.8/255 on native ROCm); `_step_kwargs` passes it as diffusers' pipelines do, and three runs are identical now (DPM++ 2M Karras, PNDM and Euler a on the split, Euler a on native).
64. **The prompt's own repeats ran only when the app added the quality tags, a negation inside a prompt tag dropped the negative tag it named, A1111's weighting swung on SDXL's CLIP-L, and Studio Loop missed a tray** (2026-11-03, the laptop's findings, redone on the RX 9070 XT bench from its handoff; the laptop's own code was not in git yet). 🧹 runs each repeated prompt tag once now, where it first appears and at its strongest weight (`neg_hygiene.dedupe_prompt` = `prompt_tools.merge_prompts`: a wildcard group written twice stays two picks); before, a prompt was merged only when auto-quality added tags, so one that wrote its own "masterpiece" kept its repeats. The box keeps what was typed, the record holds what ran, the result line says "🧹 Prompt: N repeated tag(s)", the token line warns about repeats (a repeat is not emphasis) and Send to Generate notes a recorded prompt that still repeats a tag. A prompt tag with a negation anywhere ("nylon not rubber") no longer drops the negative tag it names (before, only a leading "no" counted; checked on the bench: `rubber` was dropped). Prompt weights default to Norm-keep (see "Prompt weights & colour bleeding"). Studio Loop's stray-object check takes `holding*` from 0.2 instead of 0.35: on the 144 blind-labelled pictures of the hand-words A/B it finds 8 of the 16 stray objects instead of 5 and still flags none of the other 128 (their highest `holding*` is 0.15), and the laptop's playboy-bunny tray (`holding_tray` 0.27, `tray` 0.47) is caught; the loop's WD14 floor went from 0.3 to 0.2 so those tags reach it. An object tag alone is no sign: the casino scene's table cards scored `card` 0.3-0.84 in clean pictures.
65. **X/Y grid: Prompt S/R could not swap a phrase that holds a comma or remove one, and the negative prompt had no S/R** (2026-11-04). The values were split at every comma and empty ones dropped, so `pink eyes, magenta eyes` became two values and "without these words" could not be asked; the negative could not be varied at all. `_sr_values` reads a "quoted value" with its commas and `""` as remove-the-words (an unquoted stray or trailing comma still adds no cell), `_sr_replace` drops the comma a removed phrase leaves behind, and a new **Negative S/R** axis does the same in the negative prompt (refused, like Prompt S/R, when its first value is not there). The cell labels say `neg: …` and `without …`; the Chinese hint and the two refusals are in `ui_messages`, the Help entry has an example. A new dropdown choice only: no endpoint changed. Checked through the real app on native ROCm (a two-cell grid: the second cell's record has exactly the two tags removed, the refusal shown) and by a behaviour test through the grid's own handler. Tests: 250 pass + 2 skip.
66. **A long prompt was parsed and encoded again for each new prompt and each detail pass, Compel encoded an empty prompt for every chunk, and Clear all LoRAs kept embeddings made with the removed LoRA's text encoder** (2026-11-04, RX 9070 XT, native ROCm). Through the real app, a saved setting with a 13-chunk prompt and a 32-chunk negative spent 10–15 s encoding before 5–7 s of denoising, and the face / hand / eye passes encoded the same negative again with their own short prompts: only whole prompt + negative pairs were cached. Profiled, a cold 35-chunk encode (15.4 s) was 7.4 s of Compel's pyparsing (each chunk parsed twice), ~9 text-encoder passes a chunk where 2 are needed, and ~1.8 s of GPU→CPU syncs. Three changes, with the embeddings bit-identical to Compel's own path (`torch.equal` on the card, all four outputs): a per-chunk cache beside the pair cache (`sdxl_pipeline._SDXL_CHUNK_CACHE`, 512 chunks in fp16 on the CPU, keyed by model, weighting mode and chunk text; a prompt whose wildcard picks changed, or a detail pass's prompt, encodes only its new chunks, and Compel and the fp32 text-encoder copy are made only on a miss); Compel's `build_conditioning_tensor` instead of `__call__`, whose padding step built the empty prompt for every chunk although one text never needs padding (also in `prompt_tools.encode_chunked`, the SD 1.5 path; it adds the batch axis `__call__` added); and pyparsing's packrat memo around each parse (`prompt_tools.fast_parsing`: the same parse trees on 70 chunks, 99 → 35 ms a chunk, switched off again unless something else had it on, the cache emptied as `release_parser_cache` did). The cold 35-chunk encode 15.1 → 6.0 s, a cached one 0.013 s; through the real app, 9 heavy saved settings each rendered once with the full chain 56.8 → 41.9 s a picture (−26 %; the 2nd and 3rd seed of an unchanged prompt were already cached: 34.9 / 35.1 s). `SDXLPipeline.unload_loras` (Clear all LoRAs) restored the text encoders' own weights but kept the caches, so the same prompt right after, with the slots already on none, reused embeddings made with the LoRA's text-encoder part: it clears both caches now. Tests: two new (the chunk cache through a tiny two-encoder SDXL pipe, fast_parsing); 252 pass + 2 skip.
67. **The eye and hand passes dropped expression and hand-action tags their word lists did not catch, and drew round pupils into eyes rolled up or crossed** (2026-11-04, a dry run of the app's own prompt builders, no pictures). The eye pass redraws the eyes from a short prompt of the tags with an eye / expression word (`detail_tools._EYE_KEEP`), the hand pass from the tags with a hand word (`_HAND_KEEP`): an expression tag without such a word, or a hand action such as `grabbing own hair` / `touching own cheek`, was dropped, and the passes redrew from `detailed eyes …` / `detailed hands …` alone; under the Round eye style `rolling eyes` / `cross-eyed` also got `round pupils` (+ `slit pupils, cat eyes` in the negative), which pulls the pupils back to the centre. Now `rolling eyes`, `rolled eyes`, `cross-eyed` and `crossed eyes` count as a pupil shape of their own (no round-pupil words), and the hand list keeps grab / touch / caress / rubb / pinch / squeez / cupping / stroking; `spread legs` or `lying` still stay out of a hand prompt. An optional module `backend/detail_words_private.py` (`EYE_KEEP_EXTRA`, `PUPIL_FREE_EXTRA`, `HAND_KEEP_EXTRA`, regex alternatives) extends the three lists where it exists; without it nothing changes. An ordinary prompt's eye and hand prompts are unchanged (tested). Checked by tests only: the passes' pictures with these tags are unmeasured. Tests: one new; 253 pass + 2 skip.
68. **An overnight Studio Loop run ended with the first reset, and settings files could be left empty** (2026-12-30, RX 9070 XT, native ROCm). The loop kept its place in memory only, scored each picture while the card waited, and took 42 s to start: `running_app` asked 21 closed ports, and Windows takes 2 s to refuse each. Now `state.json` (round, shares, settings done), `pending.jsonl` (every rendered picture, before scoring) and `records.jsonl` hold the run, `--resume` draws only what the cut-off round still lacks, an app the loop started is started again up to 3 times, scoring has its own thread, and `finish` enlarges the best pictures. Checked live: the app killed during a picture, the loop and the app killed together, and a real power-off in the first round. All three had scored every finished picture; with one still waiting for its score, `--resume` ended in a TypeError (`Filing.add` got the file under another name), found and fixed the same evening. Settings, favourites, API keys and plans are written through `backend/safe_write.py` (temporary file, fsync, replace) instead of in place.
69. **`app.py` split by tab** (2026-12-30): 7,424 lines became 2,196. Each tab is `backend/tab_<name>.py` with `build_tab(ns)` (`ns` = the app module, names looked up when used, as `ui_inpaint.py` already did), and three parts of Generate are `gen_text.py`, `gen_settings.py` and `gen_cards.py`, which get the controls built so far as `ui`. The code was moved by a script working on the syntax tree, not by hand, and the built page (every component, layout entry, event and handler signature) was dumped before and after: identical. That dump runs no handler, so the test suite has to follow it. Four tests that searched the text of `app.py` now read the file the code moved to.
70. **One seed gave two or more pictures, for two reasons** (2026-12-30, RX 9070 XT, native ROCm; seen while checking 69). (a) A bug of the app, SD 1.5 on every CUDA backend: the VAE is shared, loading a model switched tiled encoding on and the first decode up to 1024 px switched it off, so the first redraw after a load (hires, img2img, a detail pass) encoded in tiles and every later one whole. `set_tiling()` now decides by size before every encode and decode; SDXL always set it itself. (b) ROCm 10.1: a float32 matmul rounds in one of several ways, fixed for the life of the process and different from one start to the next (one 77 x 768 by 768 x 768 product: 4 results in 9 starts, all about 2e-7 from the float64 one; rocBLAS and hipBLASLt alike; a warm-up product changes nothing). The text encoders ran in float32 because float16 was the unsteady one on ZLUDA, so the embeddings, and every picture after them, had two versions. On native ROCm they now stay in float16, which came out the same in every start tried (embeddings 0.0008 from the float32 ones on average). Pictures drawn on native ROCm before this can differ slightly when drawn again. Finding it took a hash of every stage: text, noise, each step, enlarged picture, encoded latents.
71. **CFG rescale greyed ordinary models** (2026-12-31, RX 9070 XT, native ROCm). diffusers rescales the model's own output. For a v-prediction model that is what the paper asks for; for an epsilon model the output is almost pure noise at the start, so its standard deviation says nothing about the picture, and 0.7 turned pictures grey. `sampling._EpsRescale` converts epsilon to v, rescales there and converts back. At CFG 11 the contrast of three seeds (standard deviation of the lightness) went from 92 / 85 / 85 to 82 / 75 / 76 at 0.3. An older record with a CFG rescale on such a model regenerates differently.
72. **Every function driven once more for its effect, not only for errors** (2026-12-31, same bench): the same seed twice is identical (difference 0.00), and prompt weights, negatives, CFG, PAG, FreeU, colour strength, variations, LoRA weight, 14 samplers, the face / hand / eye passes, hires, max detail, Polish, inpaint, swap, hand re-draw, upscale, X/Y, wildcards, cards, watermark removal, Auto-Loop, the outfit batch, the Bridge, captions and training each change the picture the way their text says. Found and fixed: item 71, item 73, Quick picture's wide shot (the framing tag was too weak), Swap's item wording, lists that kept old choices until a reload, and pictures refused when the outputs folder is outside the app.
73. **The training sizes left out half of the shapes** (2026-12-31). `generate_buckets` kept one rounded height per width, so 1216×832 existed and 832×1216 did not, and a 2:3 picture lost 14 % on SD 1.5. It now keeps the height below and above the ideal one, in both orientations, up to 1.2× the training size. Average crop over shapes from 5:16 to 16:5: 6.7 → 2.6 % (SD 1.5), 3.4 → 1.2 % (SDXL); worst 18.8 → 7.2 % and 10.1 → 3.6 %.
74. **Texts against the code** (2026-12-31): the Help tab carried lab numbers and rules that later rounds had changed. It now says what a control does, when to use it and what to expect; the numbers are in "The measurements behind the Help tab". The suite reads every message in the source, also sentences that a helper wraps later, and fails when one has no Chinese; a second test does the same for the progress lines (steps, LoRAs, detail passes, training, downloads), which had none. A template's value may be messages itself, separated by "; ", " · " or " + ".
75. **`weights_only=True` was not enough on torch 2.4.1** (2026-12-31). CVE-2025-32434: torch 2.4 hands a TorchScript archive to `torch.jit.load` and unpacks its old tar format even with `weights_only=True`; CVE-2026-24747: items set on a tensor or a list, and a tensor whose record is shorter than its claimed size, corrupt memory. torch 2.6 / 2.10 refuse all four, but ZLUDA and DirectML stay on 2.4.1, and the app downloads `.ckpt` / `.pt` files from Civitai. `torch_compat.harden_load` brings the refusals to 2.4.1. Checked with one file of each kind, from a path and from a buffer: before, three of the four opened (the tar one got as far as its unpickler); after, none does, and ordinary files in the new and the old format load with the same contents. The fix rewrites two lines of torch's own method and stops the start when the source isn't the one it expects, so a changed pin shows up at once.
76. **A shared link had no login** (2026-12-31). `--share` gave everyone with the link the whole app: History, downloads, the folder tools, Settings. Gradio already kept files outside its cache back (`settings/`, `app.py`: 403), so keys were not readable. `app._login` now puts a user name and a password (a new random one every start, or `--password`) before `--share`, the new `--lan` and any other non-local `--host`. Checked on a running app: signed out, only the login page answers (config, API, files, queue: 401). The quiet start (`launch(quiet=True)`) had also dropped "Running on local URL", the line the desktop window reads the port from.
77. **Style rules that matched nothing** (2026-12-31). Gradio 6 puts `.gradio-container … .contain` in front of every selector of the app's stylesheet, so `.gradio-container hr` and `.gradio-container code` looked for a second container inside the first. Found while sizing the page for a phone: the new touch rules (16 px text boxes, because iOS zooms the page into smaller ones; buttons at least 36 px high) changed nothing until the prefix was gone. Measured at 375 px on four tabs: no sideways scrolling, every button but the sliders' ↺ at least 36 px. A test refuses such selectors.
78. **The app didn't start on the portable Python** (2026-12-31, in the public version since 2026-12-30 and in release 2026.12.31). `app.py` imported `backend.safe_write` above the line that puts its folder on `sys.path`. python.org's embeddable build, which `setup.ps1` installs, has a `._pth` file and leaves the script's folder out, so every ZLUDA / DirectML copy stopped with "No module named 'backend'". Virtual environments (native ROCm, the test bench, GitHub's runner) add that folder, so every test passed. The suite now starts the scripts with `python -I`, which leaves it out as well.
79. **One installer** (2027-01-01). `setup.ps1` picks the path from Windows' names of the graphics cards: nothing else is there before the install (hipInfo comes with the HIP SDK or with the packages). Only cards native ROCm was measured on take it (and the RX 9070, which has the 9070 XT's chip but was not measured), and a 780M beside a discrete Radeon doesn't count. `rocm_env.archs_by_name` is the same rule for `install_rocm.bat`; a test compares the two. Found by running it: `!=` inside a `python -c` in a batch file with delayed expansion loses its `!`, so the version check failed on every PC.
80. **Generate's short view** (2027-01-01). 284 controls, 68 of them on screen with every section closed; the short view shows 32 and the page is a third shorter. It is a stylesheet rule on `.nd-more`: values stay, and `gen_view.hidden_on` names what is on. Gradio's `visible=False` was not used, because it takes controls out of the page.
