"""
tab_bridge.py: the SD→SDXL Bridge tab: compose with SD 1.5, refine with SDXL.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
import json as _json
from pathlib import Path

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns):
    with gr.Tab("🌉 SD→SDXL Bridge"):
        gr.HTML(
            '<p style="color:#a5a3ad;font-size:13px;">'
            '<b>SD 1.5 → SDXL img2img Bridge</b> — Use your SD 1.5 LoRAs to generate a base '
            'image, then automatically refine it with SDXL for higher detail and resolution. '
            'This is the best way to use SD 1.5 character LoRAs at SDXL quality.</p>'
        )
        with gr.Accordion("📖 How the Bridge Works", open=False):
            gr.HTML('''
<div style="font-size:13px;color:#ecebf0;line-height:1.5;">
<ol style="padding-left:18px;margin:4px 0;">
<li><b>Stage 1 — SD 1.5 generates a base image</b> at 512×512 (or 512×768) using your SD 1.5 model + LoRA.
   The character/style from your LoRA is baked into this base.</li>
<li><b>Stage 2 — SDXL refines via img2img</b> at higher resolution (832×1216, etc.) with a low denoise
   strength (0.3–0.5). SDXL "redraws" the SD 1.5 output, adding its superior detail while
   preserving the character likeness from your LoRA.</li>
</ol>
<p style="margin:4px 0;"><b>Best practices:</b></p>
<ul style="padding-left:18px;margin:4px 0;">
<li><b>Denoise 0.30–0.40</b>: Preserves character likeness best. Higher = more SDXL influence.</li>
<li><b>Same prompt</b> for both stages (auto-applied). Adjust SDXL prompt if needed.</li>
<li><b>CFG 5–7</b> for SDXL stage. Lower than standalone SDXL since the base image provides structure.</li>
</ul>
</div>''')

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Stage 1 — SD 1.5 Base")
                from backend.sd_pipeline import _is_sdxl as _br_is_xl
                _br_all = ns._refresh_checkpoints()
                _br_sd15 = [c for c in _br_all if not _br_is_xl(c[1])]
                _br_xl = [c for c in _br_all if _br_is_xl(c[1])]
                _bs = ns._read_last_bridge()   # restore the last Bridge run's settings

                def _bsv(key, default, allowed=None):
                    v = _bs.get(key, default)
                    return v if (allowed is None or v in allowed) else default
                br_sd15_model = gr.Dropdown(
                    choices=_br_sd15,
                    value=_bsv("sd15_model", _br_sd15[0][1] if _br_sd15 else "",
                               [c[1] for c in _br_sd15]),
                    label="SD 1.5 Model",
                    info=T("Loads by itself. LoRAs you applied to this model on the Generate tab stay on.", "会自动加载。在生成页给这个模型加的 LoRA 会保留。"),
                )
                br_prompt = gr.Textbox(
                    label="Prompt",
                    lines=3,
                    value=_bsv("prompt", ""),
                    placeholder=T("Character trigger word, description, quality tags…", "角色触发词、描述、质量标签……"),
                    info=T("Used for both stages. You can give SDXL its own prompt below.", "两个阶段都用这个提示词。也可以在下面单独给 SDXL 写一份。"),
                )
                br_neg = gr.Textbox(
                    label="Negative Prompt",
                    lines=2,
                    value=_bsv("neg", ns.DEFAULT_NEGATIVE),
                )
                with gr.Row():
                    br_sd15_steps = gr.Slider(10, 60, value=_bsv("sd15_steps", 30), step=1, label="SD 1.5 Steps")
                    br_sd15_cfg   = gr.Slider(1, 15, value=_bsv("sd15_cfg", 7.5), step=0.5, label="SD 1.5 CFG")
                with gr.Row():
                    br_sd15_w = gr.Slider(256, 768, value=_bsv("sd15_w", 512), step=64, label="Width")
                    br_sd15_h = gr.Slider(256, 768, value=_bsv("sd15_h", 768), step=64, label="Height")
                br_sd15_sched = gr.Dropdown(
                    choices=list(ns.SCHEDULER_MAP.keys()),
                    value=_bsv("sd15_sched", "DPM++ 2M Karras", list(ns.SCHEDULER_MAP)),
                    label="Scheduler",
                )
                br_seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)

            with gr.Column(scale=1):
                gr.Markdown("### Stage 2 — SDXL Refinement")
                br_sdxl_model = gr.Dropdown(
                    choices=_br_xl,
                    value=_bsv("sdxl_model", _br_xl[0][1] if _br_xl else "", [c[1] for c in _br_xl]),
                    label="SDXL / Pony / Illustrious Model",
                    info=T("Loads by itself. On a 12 GB card the SD 1.5 model is unloaded for this stage and comes back (with its LoRAs) next run.", "会自动加载。12 GB 显卡上这一步会先卸下 SD 1.5 模型，下次运行再带着 LoRA 装回来。"),
                )
                br_sdxl_prompt = gr.Textbox(
                    label="SDXL Prompt Override (optional)",
                    lines=2,
                    value=_bsv("sdxl_prompt", ""),
                    placeholder=T("Empty = use the Stage 1 prompt", "留空 = 用第 1 阶段的提示词"),
                    info=T("If filled in, SDXL uses this instead of the Stage 1 prompt.", "填了的话，SDXL 用这里的提示词代替第 1 阶段的。"),
                )
                with gr.Row():
                    br_sdxl_steps = gr.Slider(10, 60, value=_bsv("sdxl_steps", 30), step=1, label="SDXL Steps")
                    br_sdxl_cfg   = gr.Slider(1, 12, value=_bsv("sdxl_cfg", 6.0), step=0.5, label="SDXL CFG")
                with gr.Row():
                    br_sdxl_w = gr.Slider(512, 1536, value=_bsv("sdxl_w", 832), step=64, label="Target Width")
                    br_sdxl_h = gr.Slider(512, 1536, value=_bsv("sdxl_h", 1216), step=64, label="Target Height")
                br_denoise = gr.Slider(
                    0.1, 0.8, value=_bsv("denoise", 0.35), step=0.05,
                    label="SDXL Denoise Strength",
                    info=T("How much SDXL redraws the SD 1.5 picture: 0.3 = light touch (keeps the character best), 0.5 = clear redraw, 0.7+ = mostly new.", "SDXL 重画 SD 1.5 底图的程度：0.3 = 轻微（最能保住角色），0.5 = 明显重画，0.7 以上 = 基本是新图。"),
                )
                br_sdxl_sched = gr.Dropdown(
                    choices=list(ns.SCHEDULER_MAP.keys()),
                    value=_bsv("sdxl_sched", "DPM++ 2M Karras", list(ns.SCHEDULER_MAP)),
                    label="SDXL Scheduler",
                )

        with gr.Row():
            br_run_btn  = gr.Button("🌉 Run Bridge (SD 1.5 → SDXL)", variant="primary", size="lg")
            br_stop_btn = gr.Button("⏹ Stop", variant="secondary", size="sm")
        br_status = gr.HTML("")

        with gr.Row():
            br_stage1_out = gr.Image(label="Stage 1 — SD 1.5 Base", height=400)
            br_stage2_out = gr.Image(label="Stage 2 — SDXL Refined", height=400)
        br_gallery = gr.Gallery(label="Bridge Results", columns=4, height=300,
                                buttons=["download", "fullscreen"])

        # ── Bridge callback ──────────────────────────────────────────────────
        def do_bridge(
            sd15_model, prompt, neg, sd15_steps, sd15_cfg, sd15_w, sd15_h, sd15_sched,
            seed, sdxl_model_choice, sdxl_prompt, sdxl_steps, sdxl_cfg,
            sdxl_w, sdxl_h, denoise, sdxl_sched, progress=gr.Progress(),
        ):
            ns._generation_abort.clear()
            try:   # remembered for the next launch (seed is not — it starts random)
                ns.safe_write.write_text(ns._LAST_BRIDGE_FILE, _json.dumps(dict(
                    sd15_model=sd15_model, prompt=prompt, neg=neg, sd15_steps=sd15_steps,
                    sd15_cfg=sd15_cfg, sd15_w=sd15_w, sd15_h=sd15_h, sd15_sched=sd15_sched,
                    sdxl_model=sdxl_model_choice, sdxl_prompt=sdxl_prompt, sdxl_steps=sdxl_steps,
                    sdxl_cfg=sdxl_cfg, sdxl_w=sdxl_w, sdxl_h=sdxl_h, denoise=denoise,
                    sdxl_sched=sdxl_sched), indent=2, ensure_ascii=False))
            except Exception as e:
                print(f"[Bridge] Could not save settings: {e}")

            # same guards as Generate: multiples of 8, 32-bit seed, steps × denoise ≥ 1
            sd15_steps, sd15_cfg, sd15_w, sd15_h, _, seed_val, _, _ = ns._clean_gen_args(
                sd15_steps, sd15_cfg, sd15_w, sd15_h, 1, seed)
            sdxl_steps, sdxl_cfg, sdxl_w, sdxl_h, _, _, denoise, _ = ns._clean_gen_args(
                sdxl_steps, sdxl_cfg, sdxl_w, sdxl_h, 1, -1, denoise, img2img=True)
            prompt, neg = prompt or "", neg or ""
            # {a|b} / __name__ in the prompts: each run picks from its seed, like Generate (round 27) — the same picks in both stages; the records keep the template
            from backend import wildcards as _wc
            wc_template, wc_missing = None, []
            if _wc.is_dynamic(prompt) or _wc.is_dynamic(neg) or _wc.is_dynamic(sdxl_prompt or ""):
                if seed_val < 0:
                    import random as _rnd
                    seed_val = _rnd.randint(0, 2**32 - 1)
                wc_template = {"prompt": prompt, "negative": neg, "sdxl_prompt": sdxl_prompt or ""}
                prompt, neg = _wc.resolve(prompt, seed_val, wc_missing), _wc.resolve(neg, seed_val, wc_missing)
                sdxl_prompt = _wc.resolve(sdxl_prompt or "", seed_val, wc_missing)

            def _vram_log(tag):
                try:
                    import torch as _t
                    if _t.cuda.is_available():
                        print(f"[Bridge] {tag}: allocated {_t.cuda.memory_allocated() / 2**30:.2f} GiB, "
                              f"reserved {_t.cuda.memory_reserved() / 2**30:.2f} GiB")
                except Exception:
                    pass

            # ── Stage 1: SD 1.5 txt2img ──────────────────────────────────────
            _vram_log("start")
            try:   # drop cached blocks left by the previous run's SDXL stage
                import torch as _t
                if _t.cuda.is_available():
                    _t.cuda.empty_cache()
            except Exception:
                pass
            if not sd15_model:
                return None, None, [], '<p style="color:#f38ba8;">❌ Pick an SD 1.5 model.</p>'

            def _commit_short(gb):
                from backend.model_manager import avail_commit_gb
                free = avail_commit_gb()
                return free is not None and free < gb

            xl_kept = None
            if ns._sdxl.pipe is not None and _commit_short(ns.BRIDGE_COMMIT_SD15_GB):
                xl_kept = (ns._sdxl.current_model, dict(ns._sdxl._lora_adapters))
                ns._sdxl._unload()
                _vram_log("SDXL freed (free commit is short)")
            if ns._sd15.current_model != sd15_model or ns._sd15.pipe is None:
                progress(0.0, desc=f"Loading {Path(str(sd15_model)).stem}…")
                msg = ns._sd15.load_model(str(sd15_model))
                if ns._sd15.pipe is None:
                    return None, None, [], f'<p style="color:#f38ba8;">{msg}</p>'
                # Re-apply the LoRAs this model had before the previous run freed it
                saved = ns._bridge_sd15_loras.get(str(sd15_model))
                if saved:
                    progress(0.0, desc="Re-applying SD 1.5 LoRAs…")
                    ns._sd15._lora_adapters = dict(saved)
                    ns._sd15._snapshot_clean_state()
                    try:
                        ns._sd15._reload_all_loras()
                    except Exception as e:
                        print(f"[Bridge] Could not re-apply LoRAs: {e}")
                        ns._sd15._lora_adapters = {}
            # <lora:name:0.8> tags in the Bridge prompt → apply them to the SD 1.5 model
            # (free slots; a LoRA already in a slot just gets the new weight)
            tag_loras, prompt = ns._loras_from_meta(prompt, None)
            tag_notes = []
            if tag_loras:
                from backend.model_manager import lora_arch
                local = {Path(n).stem.lower(): p for n, p in ns.list_loras()}
                for name, w in tag_loras:
                    path = local.get(name.lower().removesuffix(".safetensors"))
                    if path is None:
                        tag_notes.append(f"{html.escape(name)} not found locally")
                        continue
                    if lora_arch(path) == "sdxl":
                        tag_notes.append(f"{Path(path).stem} is an SDXL LoRA — skipped for SD 1.5")
                        continue
                    slot = next((k for k, v in ns._sd15._lora_adapters.items() if v[1] == path),
                                next((k for k in range(3) if k not in ns._sd15._lora_adapters), None))
                    if slot is None:
                        tag_notes.append(f"no free LoRA slot for {Path(path).stem}")
                        continue
                    progress(0.0, desc=f"Applying LoRA {Path(path).stem}…")
                    res = ns._sd15.load_lora(path, min(1.5, max(0.1, w)), slot)
                    tag_notes.append(res.lstrip("✅ ").split(" | ")[0] if res.startswith("✅")
                                     else html.escape(res))
            progress(0.0, desc="Stage 1: Generating SD 1.5 base…")
            _vram_log("SD 1.5 ready")
            try:
                import torch as _t
                small_card = (_t.cuda.is_available() and
                              _t.cuda.get_device_properties(_t.cuda.current_device()).total_memory < 14 * 2**30)
            except Exception:
                small_card = False
            # With the SDXL model resident, SD 1.5's untiled VAE decode peaks at ~11.9 of
            # 12 GB and tips Windows into spilling; tiled decode leaves ~1 GB headroom.
            ns._sd15.force_tiled_decode = small_card and ns._sdxl.pipe is not None

            def _s1_prog(step, total):
                if ns._generation_abort.is_set():
                    raise ns._GenerationAborted()
                progress(0.0 + 0.4 * (step / total),
                         desc=f"Stage 1: Step {step}/{total}")

            try:
                s1_imgs, s1_info = ns._sd15.txt2img(
                    prompt, neg, int(sd15_w), int(sd15_h),
                    int(sd15_steps), float(sd15_cfg), seed_val, sd15_sched,
                    batch_size=1, step_callback=_s1_prog,
                )
            except ns._GenerationAborted:
                return None, None, [], '<p style="color:#fab387;">⏹ Stopped at Stage 1.</p>'
            except Exception as e:
                return None, None, [], f'<p style="color:#f38ba8;">❌ Stage 1 failed: {e}</p>'
            finally:
                ns._sd15.force_tiled_decode = False

            if not s1_imgs:
                return None, None, [], '<p style="color:#f38ba8;">❌ Stage 1 produced no images.</p>'

            base_image = s1_imgs[0]
            # Carry the seed actually used into stage 2 and the saved metadata
            seed_val = (ns._sd15.last_seeds or [seed_val])[0]
            # Stage 1 is saved now, while its model and LoRAs are still loaded (the record
            # reads them from the pipeline; on small cards SD 1.5 is freed below)
            s1_saved = ns._save_outputs([base_image], dict(
                mode="txt2img", prompt=prompt, negative_prompt=neg, steps=sd15_steps,
                cfg_scale=sd15_cfg, seeds=[seed_val], scheduler=sd15_sched,
                width=sd15_w, height=sd15_h, bridge_stage=1,
                **({"prompt_template": wc_template["prompt"], "negative_template": wc_template["negative"] or None} if wc_template else {}),
            ), pipe=ns._sd15)

            model_path = sdxl_model_choice or (xl_kept[0] if xl_kept else None)
            # Extract path from tuple if needed (dropdown returns tuple value)
            if isinstance(model_path, (list, tuple)):
                model_path = model_path[1] if len(model_path) > 1 else model_path[0]
            xl_must_load = ns._sdxl.pipe is None or (model_path and ns._sdxl.current_model != model_path)
            from backend.model_manager import commit_problem
            commit_short = _commit_short(ns.BRIDGE_COMMIT_SDXL_GB) or bool(xl_must_load and model_path and commit_problem(model_path, check_only=True))

            # SD 1.5 + SDXL + SDXL's working memory don't fit in 12 GB: Windows would
            # spill to system RAM (stage 2 went from ~6 s to ~60 s). Free SD 1.5 on
            # smaller cards, or when commit is short; it reloads (with its LoRAs) at the start of the next run.
            if small_card or commit_short:
                ns._bridge_sd15_loras[str(ns._sd15.current_model)] = dict(ns._sd15._lora_adapters)
                progress(0.44, desc="Freeing SD 1.5 VRAM for the SDXL stage…")
                ns._sd15._unload()
                _vram_log("SD 1.5 freed")
            else:
                _vram_log("SD 1.5 kept (large card)")

            # ── Stage 2: SDXL img2img ────────────────────────────────────────
            progress(0.45, desc="Stage 2: Preparing SDXL…")

            # Load the chosen SDXL model if it isn't the one in memory
            if xl_must_load:
                if model_path:
                    progress(0.45, desc="Stage 2: Loading SDXL model…")
                    try:
                        load_msg = ns._sdxl.load_model(str(model_path))
                    except Exception as e:
                        return (
                            base_image, None, [base_image],
                            f'<p style="color:#f38ba8;">❌ Failed to load SDXL model: {e}</p>'
                        )
                    if ns._sdxl.pipe is None:      # refused: not enough free memory
                        return base_image, None, [base_image], f'<p style="color:#f38ba8;">{load_msg}</p>'
                    if xl_kept and xl_kept[1] and str(model_path) == str(xl_kept[0]):
                        ns._sdxl._lora_adapters = dict(xl_kept[1])
                        ns._sdxl._snapshot_clean_state()
                        try:
                            ns._sdxl._reload_all_loras()
                        except Exception as e:
                            print(f"[Bridge] Could not re-apply SDXL LoRAs: {e}")
                            ns._sdxl._lora_adapters = {}
                else:
                    return (
                        base_image, None, [base_image],
                        '<p style="color:#f38ba8;">❌ No SDXL model loaded. '
                        'Select one above or load in the Generate tab.</p>'
                    )

            _vram_log("SDXL ready")
            progress(0.48, desc="Stage 2: Refining with SDXL…")

            # Use override prompt if provided, else reuse stage 1 prompt
            xl_prompt = sdxl_prompt.strip() if sdxl_prompt and sdxl_prompt.strip() else prompt

            def _s2_prog(step, total):
                if ns._generation_abort.is_set():
                    raise ns._GenerationAborted()
                progress(0.45 + 0.5 * (step / total),
                         desc=f"Stage 2: Step {step}/{total}")

            try:
                # Resize base image to SDXL target
                from PIL import Image as _PILImage
                resized = base_image.resize((int(sdxl_w), int(sdxl_h)),
                                            _PILImage.LANCZOS)

                s2_imgs, s2_info = ns._sdxl.img2img(
                    resized, xl_prompt, neg, float(denoise),
                    int(sdxl_steps), float(sdxl_cfg), seed_val, sdxl_sched,
                    step_callback=_s2_prog,
                )
            except ns._GenerationAborted:
                return base_image, None, [base_image], '<p style="color:#fab387;">⏹ Stopped at Stage 2.</p>'
            except Exception as e:
                return base_image, None, [base_image], f'<p style="color:#f38ba8;">❌ Stage 2 failed: {e}</p>'

            refined = s2_imgs[0] if s2_imgs else None

            # Save stage 2 as the img2img it is (stage 1 was saved above)
            all_imgs = [base_image] + (s2_imgs or [])
            if s2_imgs:
                ns._save_outputs(s2_imgs, dict(
                    mode="img2img", prompt=xl_prompt, negative_prompt=neg, steps=sdxl_steps,
                    cfg_scale=sdxl_cfg, seeds=[seed_val], scheduler=sdxl_sched,
                    width=sdxl_w, height=sdxl_h, strength=denoise, bridge_stage=2,
                    source_image=s1_saved[0].name if s1_saved else None,
                    **({"prompt_template": wc_template["sdxl_prompt"].strip() or wc_template["prompt"], "negative_template": wc_template["negative"] or None} if wc_template else {}),
                ), pipe=ns._sdxl)

            progress(1.0, desc="✅ Bridge complete!")
            status = (
                f'<p style="color:#a6e3a1;">✅ Bridge complete! '
                f'Stage 1: {s1_info}<br>Stage 2: {s2_info}</p>'
            )
            if wc_template:
                status += (f'<p style="color:#cba6f7;font-size:13px;">🎲 Picks for seed {seed_val}: <code>{html.escape(prompt)}</code></p>')
                if wc_missing:
                    status += ('<p style="color:#f9e2af;font-size:13px;">⚠ Unknown wildcard(s): '
                               + ", ".join(f"<code>__{html.escape(m)}__</code>" for m in dict.fromkeys(wc_missing))
                               + " — add a .txt file to ImageGenApp/wildcards/ or models/wildcards/</p>")
            if xl_kept or (commit_short and not small_card):
                status += ('<p style="color:#f9e2af;font-size:13px;">ℹ Free memory (RAM + page file) was short, so the Bridge held one '
                           'model at a time; a larger page file avoids the reload.</p>')
            if tag_notes:
                status += ('<p style="color:#ff9a6b;font-size:13px;">🧬 LoRA tags from the prompt: '
                           + " · ".join(tag_notes) + "</p>")
            # stage 2 runs on whatever LoRAs the resident SDXL model has from the Generate tab (round 3, F5)
            xl_loras = [str(v[0]) for _, v in sorted(ns._sdxl._lora_adapters.items())] if s2_imgs else []
            if xl_loras:
                status += ('<p style="color:#f9e2af;font-size:13px;">ℹ Stage 2 used the SDXL LoRAs still applied from '
                           'the Generate tab: ' + html.escape(", ".join(xl_loras))
                           + " — clear them there for a plain SDXL refine.</p>")
            return base_image, refined, all_imgs, status

        br_event = br_run_btn.click(
            do_bridge,
            [
                br_sd15_model, br_prompt, br_neg, br_sd15_steps, br_sd15_cfg,
                br_sd15_w, br_sd15_h, br_sd15_sched, br_seed,
                br_sdxl_model, br_sdxl_prompt, br_sdxl_steps, br_sdxl_cfg,
                br_sdxl_w, br_sdxl_h, br_denoise, br_sdxl_sched,
            ],
            [br_stage1_out, br_stage2_out, br_gallery, br_status],
        )

        ns._LIVE_LISTS += [(br_sd15_model, lambda m: [c for c in ns._refresh_checkpoints() if not _br_is_xl(c[1])]),
                           (br_sdxl_model, lambda m: [c for c in ns._refresh_checkpoints() if _br_is_xl(c[1])])]

        def _br_stop():
            ns._generation_abort.set()
            return '<p style="color:#fab387;">⏹ Stopping…</p>'

        br_stop_btn.click(_br_stop, [], [br_status])
