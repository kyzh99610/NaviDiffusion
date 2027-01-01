# Features

- **Generate:** SD 1.x / SD 2.x / SDXL / Pony / Illustrious / NoobAI, 14 samplers, batches, reusable
  per-image seeds, Auto-Loop, A1111 prompt weighting (`(tag:1.2)`, `[tag]`, `BREAK`, `<lora:name:0.8>`)
- **Hires fix** (small pass → upscale → re-draw details: SDXL 832×1216 → 1248×1824 fits in 12 GB), **variation
  seeds** ("more like this"), **CLIP skip 2** for SD 1.5 anime models, and an **X/Y grid** to compare CFG / steps /
  sampler / LoRA weight / prompt words side by side.
- **✨ Face detail and ✋ hand detail** (ADetailer-style: YOLO anime face / hand detectors, each redrawn at full
  resolution with low denoise) and **🖌 Inpaint** (paint an area, redraw only that part with your model and LoRAs).
- **🎴 Generate every outfit** of a character card × N seeds (same seeds per outfit) with a labelled contact sheet;
  resumable. **🗂 History** tab: search every output by prompt words, model, LoRA or seed, ⭐ favourites, one click
  back to its exact settings. **✨ SD detail pass** in the Upscale tab: tiled low-denoise redraw with your model,
  beyond what hires fix can reach.
- **🖐 Re-draw a hand:** several tries at a broken hand, pick the best (Inpaint accordion).
- **🦋 Swap an accessory** (hair ornament, earrings, choker, hat): paint over the old one, name the new one (Inpaint accordion).
- **🧍 Pose and composition control** (SDXL family): take the pose or the framing from a picture, or pick one of 16 built-in poses.
- **🎨 Colour strength:** a paler picture with the same drawing.
- **✨ Polish:** one dropdown sets hires fix and the face / hand / eye passes for the framing (portrait, cowboy shot, full body, wide shot); Auto
  chooses for every picture. **🔬 Max detail** enlarges the picture 2× before the eyes are drawn.
- **🌡 Pause while hot:** waits before each picture / pass until the laptop has cooled (Settings, off by default).
- **🩺 Problem report:** one button (Settings) or `report.bat` tests the graphics card and collects the versions, without your name or folders.
- **🌡 Cool mode:** for laptops that switch off under long GPU runs — a short pause after every sampling step, same pictures.
- **Eye detail:** a third detail pass (after face and hand) finds the eyes with an anime eye detector and
  re-draws both at high resolution; a colour guard keeps the iris colour off bangs and skin.
- **Prompt weights that stay in their place:** `(tag:1.3)` lifts that tag and leaves the others at their strength, so weighted
  background colours don't flood the character. A1111's own maths and Compel's stronger one are settings. A VAE of the
  wrong family is ignored with a warning.
- **Safe to click around:** one GPU job at a time (Generate, X/Y grid, Auto-Loop, Bridge, LoRA buttons can't collide);
  Stop or an out-of-memory error during hires / face / hand detail keeps the finished images.
- **Faster, cleaner sampling:** DPM++ 2M **AYS** (Align Your Steps: ~25-step quality in 10–12 steps, about 2×
  faster), real Karras samplers, **PAG**, FreeU, CFG rescale, and automatic setup for **v-prediction**
  checkpoints (NoobAI-XL v-pred). Danbooru tag autocomplete and spelling hints.
- **Anime helpers:** 🎴 character cards (checkpoint + LoRAs + tags + outfits in one click, built from a character
  LoRA's Civitai prompts), 🎲 wildcards (`{a|b}`, `__outfit__`: different picks per image, reproducible per seed),
  🏷 WD14 interrogate / dataset auto-tagging, and quality tags matched to the model family (Illustrious, Pony, SD 1.5).
- **Batch folders** for the upscaler and the watermark remover (auto-detect + LaMa), e.g. to clean a LoRA training set.
- **Reproducible images:** every PNG records the checkpoint, VAE, LoRAs + weights and all settings (A1111-compatible,
  incl. model hash). Drop one into img2img and everything comes back.
- **Clickable LoRA keywords:** trigger words, the creator's ready-made prompts, and the LoRA's training tags ranked by
  how many training images had them. One click adds a character's defining tags.
- **Long prompts done right:** 75-token chunks cut between tags (`BREAK` starts a new one), a live token counter,
  warnings when a trigger word falls out of the first chunk, and no duplicate tags when presets or tags are added
  (the stronger weight wins).
- **Three LoRA slots**, including LyCORIS LoHa/LoKr. SD 1.5 vs SDXL is read from the file header, and
  mismatches are refused with a clear message instead of producing black images.
- **img2img**, and an **SD 1.5 → SDXL Bridge** (compose with SD 1.5, refine with SDXL)
- **Upscale** (Real-ESRGAN on the GPU via DirectML, or Lanczos), **Watermark Remover** (OCR + LaMa inpainting)
- **PNG Info:** reads A1111 / Forge / Civitai (PNG and JPEG) and NovelAI metadata, and sends the settings to Generate
- **Civitai Hub:** search, filter, and download with resume support
- **LoRA training** (SD 1.5 / SDXL, kohya-compatible output, CLIP skip 2 for SD 1.5, tag statistics saved so the
  keyword chips work on your own LoRAs)
- **VRAM estimate** before you generate, and a warning when Windows spills VRAM into system RAM (it doesn't raise
  out-of-memory, it just gets ~20× slower)
- **🪄 Quick picture** (the first tab): a few plain choices and one button; a saved setting, a character card or a prompt, framing and
  detail mapped onto the measured recipes, every picture checked and the next steps suggested
- **🔁 Studio Loop:** an unattended night: your saved settings round after round, every picture scored and sorted into best / ok / review /
  reject, more of what works, less of what doesn't, the best ones enlarged at the end. A reset costs one picture: ⏯ Resume goes on from there.
- **📱 From your phone:** `launch.bat --lan` opens the app to your home network, behind a login; `--share` links ask for it too
- **中文 / English**: one button switches the whole UI; hints, messages and the in-app help are written plainly in both languages

Full feature documentation: [`ImageGenApp/README.md`](../ImageGenApp/README.md).
