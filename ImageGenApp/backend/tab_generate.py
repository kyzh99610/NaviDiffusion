"""
tab_generate.py: ✨ the Generate tab: model, prompts, every control, img2img / Inpaint, the X/Y grid, Auto-Loop, saved settings and their handlers.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
import json as _json
import os
import re
import threading
from pathlib import Path

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns):
    _ls = ns._read_last_session()   # restore where the user left off
    _lora_paths = {p for _, p in ns.list_loras()}
    _ls_loras = (_ls.get("loras") or []) + [["none", None]] * 3

    def _ls_lora(i, default_w):
        path, w = _ls_loras[i][0], _ls_loras[i][1]
        ok = path in _lora_paths          # file may have been moved/deleted since
        return (path if ok else "none"), (w if ok and w is not None else default_w)
    with gr.Tab("🎨 Generate", id="generate"):
        gr.HTML(
            '<p class="nd-hint" style="color:#a5a3ad;font-size:13px;">'
            'Pick a checkpoint, write a prompt, press Generate (Ctrl+Enter). ✨ Polish sets the detail passes for your framing · '
            'the Help tab explains every control · the first picture of a session is slower (the GPU kernels load).</p>'
        )

        with gr.Row():
            # ── Left panel ──────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=270):
                _ckpt_choices = ns._refresh_checkpoints()
                _ckpt_values = [v for _, v in _ckpt_choices]
                _init_ckpt = (_ls.get("model") if _ls.get("model") in _ckpt_values
                              else (_ckpt_values[0] if _ckpt_values else ""))
                model_dd = gr.Dropdown(
                    label="Checkpoint",
                    choices=_ckpt_choices,
                    value=_init_ckpt,
                    allow_custom_value=True,
                    info=T("The main model that draws the picture. It loads by itself when you press Generate.", "负责画图的主模型。按生成时会自动加载。"),
                )
                ckpt_info_html = gr.HTML(ns.get_model_info(_init_ckpt) if _init_ckpt else "")
                _vae_choices = ["none"] + ns.list_vaes()
                _init_vae = _ls.get("vae") if _ls.get("vae") in [
                    c[1] if isinstance(c, tuple) else c for c in _vae_choices] else "none"
                vae_dd = gr.Dropdown(
                    label="VAE (optional)",
                    choices=_vae_choices,
                    value=_init_vae,
                    info=T("Leave it at 'none' to use the model's own VAE. Pick another only if the model's page says so.", "选 none 就用模型自带的 VAE。只有模型页面要求时才换。"),
                )
                vae_info_html = gr.HTML("")
                load_model_btn  = gr.Button("⏏ Preload model", variant="secondary", size="sm")
                model_status    = gr.HTML(
                    '<p style="color:#a5a3ad;">No model loaded yet — it loads automatically on '
                    'your first Generate (SD 1.5 ~20 s, SDXL ~30 s). Preload to do it now.</p>'
                    + ns._kernel_cache_note()
                )

                gr.Markdown("---")
                gr.HTML('<p class="nd-hint" style="color:#a5a3ad;font-size:13px;margin:0 0 4px;">'
                        'LoRAs picked below are applied automatically when you Generate '
                        '(➕ Apply just does it right away). ✖ clears a slot.</p>')

                lora_dd = gr.Dropdown(
                    label="LoRA Slot 1 (Primary — Character)",
                    choices=ns._lora_choices(_init_ckpt),
                    value=_ls_lora(0, 0.8)[0],
                    info=T("Slot 1 is for the character (who is in the picture). Slots 2–3 are for style and effects.", "第 1 槽放角色 LoRA（画的是谁）。第 2–3 槽放风格和效果。"),
                )
                lora_info1 = gr.HTML("")
                lora_weight = gr.Slider(0.1, 1.5, value=_ls_lora(0, 0.8)[1], step=0.05, label="Weight 1",
                                        info=T("0.7–0.85 usually. Above 1.0 colours can burn and shapes break.", "一般 0.7–0.85。超过 1.0 容易颜色过曝、画面变形。"))
                with gr.Row():
                    apply_lora_btn  = gr.Button("➕ Apply Slot 1", size="sm")
                    remove_lora1_btn = gr.Button("✖ Remove Slot 1", size="sm")

                # slots 2–3 are for styles / extras: folded away unless the last session used one
                with gr.Accordion("🎨 LoRA slots 2–3 — style / extra",
                                  open=any(_ls_lora(i, 0.7)[0] != "none" for i in (1, 2))):
                    lora_dd2 = gr.Dropdown(
                        label="LoRA Slot 2 (Style / Effect)",
                        choices=ns._lora_choices(_init_ckpt),
                        value=_ls_lora(1, 0.7)[0],
                        info=T("A style, lighting or concept LoRA: how the picture looks.", "风格、光影或概念 LoRA：决定画面看起来什么样。"),
                    )
                    lora_info2 = gr.HTML("")
                    lora_weight2 = gr.Slider(0.1, 1.5, value=_ls_lora(1, 0.7)[1], step=0.05, label="Weight 2",
                                             info=T("0.5–0.7 usually; keep it below the character LoRA's weight.", "一般 0.5–0.7；要比角色 LoRA 的权重低。"))
                    with gr.Row():
                        apply_lora_btn2  = gr.Button("➕ Apply Slot 2", size="sm")
                        remove_lora2_btn = gr.Button("✖ Remove Slot 2", size="sm")

                    lora_dd3 = gr.Dropdown(
                        label="LoRA Slot 3 (Extra / Accent)",
                        choices=ns._lora_choices(_init_ckpt),
                        value=_ls_lora(2, 0.7)[0],
                        info=T("A second effect. With all 3 slots used, keep the weights' sum at 2.0 or less.", "第二种效果。3 个槽都用时，权重加起来不要超过 2.0。"),
                    )
                    lora_info3 = gr.HTML("")
                    lora_weight3 = gr.Slider(0.1, 1.5, value=_ls_lora(2, 0.7)[1], step=0.05, label="Weight 3",
                                             info=T("0.3–0.5 when all 3 slots are used.", "3 个槽都用时一般 0.3–0.5。"))
                    with gr.Row():
                        apply_lora_btn3  = gr.Button("➕ Apply Slot 3", size="sm")
                        remove_lora3_btn = gr.Button("✖ Remove Slot 3", size="sm")

                remove_lora_btn = gr.Button("🗑 Clear All LoRAs", size="sm", variant="secondary")
                active_loras_html = gr.HTML("")
                lora_status  = gr.HTML("")
                compat_html  = gr.HTML("")   # compatibility warning
                triggers_html = gr.HTML("")  # status of the Civitai trigger-word fetch
                # keyword chips for what the last session had selected
                _kw_slots = [(lbl, v) for lbl, v in (("Model", _init_ckpt), ("S1", _ls_lora(0, 0.8)[0]),
                                                     ("S2", _ls_lora(1, 0.7)[0]), ("S3", _ls_lora(2, 0.7)[0]))
                             if v and v != "none"]
                try:
                    _kw_s, _kw_t, _kw_n = ns.chips_for(_kw_slots)
                except Exception:
                    _kw_s, _kw_t, _kw_n = [], [], ""
                kw_note = gr.HTML(_kw_n)
                kw_ds = gr.Dataset(
                    label="🏷️ Keywords from the checkpoint and LoRA slots — click to add",
                    components=["textbox"], samples=_kw_s or [["-"]], type="index", visible=bool(_kw_s),
                    samples_per_page=40,
                )
                kw_tags_state = gr.State(_kw_t)
                kw_core_btn = gr.Button("✨ Add character tags (trigger words + tags in ≥ 50 % of its training images)",
                                        size="sm", visible=any(lbl != "Model" for lbl, _ in _kw_slots) and bool(_kw_s))
                with gr.Row():
                    fetch_triggers_btn = gr.Button(
                        "🔍 Fetch trigger words from Civitai", size="sm",
                        variant="secondary",
                    )
                fetch_triggers_status = gr.HTML("")

                with gr.Accordion("🎴 Character cards — one click to a full character setup", open=False):
                    from backend.character_cards import list_cards as _list_cards
                    _cards0 = _list_cards()
                    card_dd = gr.Dropdown(label="Character", choices=["(none)"] + _cards0,
                                          value=_cards0[0] if _cards0 else "(none)",
                                          info=T("A character card keeps the model, LoRAs, tags, outfits and size together (settings/characters/). 🎴 Load uses its profile for the model selected now, if it has one.", "角色卡把模型、LoRA、标签、服装、尺寸存在一起（settings/characters/）。🎴 加载时，如果卡里有当前所选模型的配置，就用那份。"))
                    from backend.character_cards import load_card as _load_card
                    _card0 = _load_card(_cards0[0]) if _cards0 else None
                    _outs0 = ["(no outfit tags)"] + list((_card0 or {}).get("outfits") or {})
                    outfit_dd = gr.Dropdown(label="Outfit", choices=_outs0, value=_outs0[1] if len(_outs0) > 1 else _outs0[0])
                    card_scene_txt = gr.Textbox(label="Scene / extra tags", lines=1,
                                                placeholder=T("__pose__, __expression__, __background__", "__pose__, __expression__, __background__"))
                    card_load_btn = gr.Button("🎴 Load → checkpoint, LoRAs, prompt, settings", variant="primary",
                                              size="sm")
                    card_name_txt = gr.Textbox(label="Card name", lines=1, value=_cards0[0] if _cards0 else "")
                    with gr.Row():
                        card_save_btn = gr.Button("💾 Save current setup", size="sm")
                        card_build_btn = gr.Button("🧩 Build from LoRA slot 1", size="sm")
                    card_profile_btn = gr.Button("📌 Save as this checkpoint's profile", size="sm")
                    with gr.Accordion("🧬 Learn her look — so the ⭐ rating can flag a face that isn't hers", open=False):
                        card_ident_files = gr.File(label="Pictures of her (3 or more, faces ≥ 100 px — pose and lighting don't matter; include the hats / hairstyles you want judged)",
                                                   file_count="multiple", file_types=["image"])
                        card_ident_btn = gr.Button("🧬 Learn from these pictures (first use downloads CCIP, 150 MB)", size="sm")
                    card_status = gr.HTML("")
                    with gr.Row():
                        card_batch_seeds = gr.Number(value=2, precision=0, minimum=1, maximum=8,
                                                     label="Seeds per outfit", scale=1)
                        card_batch_resume = gr.Checkbox(value=True, label="Skip pairs already made", scale=2,
                                                        info=T("Same settings + outfit + seed = reuse the picture already made.", "设置、服装、种子都一样时，直接用已经画好的图。"))
                    card_batch_btn = gr.Button("🎴▶ Generate every outfit (current settings, same seeds)",
                                               size="sm", variant="secondary")

                gr.Markdown("---")
                refresh_btn = gr.Button("🔄 Refresh model lists")

            # ── Right panel — generation controls ───────────────────────────
            with gr.Column(scale=4):
                with gr.Row(equal_height=False):
                    # ── Controls column ──────────────────────────────────────
                    with gr.Column(scale=4, min_width=400):
                        prompt_txt = gr.Textbox(
                            label="Prompt",
                            placeholder=T("masterpiece, best quality, 1girl, solo, ...", "masterpiece, best quality, 1girl, solo, ...（用英文标签）"),
                            lines=3,
                            value=_ls.get("prompt", ""),
                            info=T("Most important things first. (tag:1.2) makes a tag stronger, (tag:0.8) weaker. Ctrl+Enter generates.", "重要的写在前面。(tag:1.2) 加强，(tag:0.8) 减弱。按 Ctrl+Enter 生成。"),
                        )
                        neg_prompt_txt = gr.Textbox(
                            label="Negative Prompt",
                            value=_ls.get("negative_prompt", ns.DEFAULT_NEGATIVE),
                            lines=2,
                            info=T("What you don't want in the picture. 20–40 tags is plenty.", "不想在画面里出现的东西。20–40 个标签就够了。"),
                        )
                        auto_quality_cb = gr.Checkbox(
                            label="Auto-add quality tags",
                            value=_ls.get("auto_quality", True),
                            info=T("Adds the quality tags your model family was trained with, and matching negative tags, only if you wrote none yourself.", "自动加上这类模型训练时用的质量标签和对应的反向标签；你自己写了就不加。"),
                        )
                        with gr.Row():
                            # an estimate until the tokenizer has loaded in the background
                            token_html = gr.HTML(ns.token_report_html(
                                _ls.get("prompt", ""), _ls.get("negative_prompt", ns.DEFAULT_NEGATIVE),
                                None if ns.tokenizer_ready() else "estimate"))
                        # Danbooru tag autocomplete for the tag being typed at the end of the prompt
                        tag_ac_ds = gr.Dataset(label="🔤 Danbooru tags — click to complete", components=["textbox"],
                                               samples=[["-"]], type="index", visible=False, samples_per_page=12)
                        tag_ac_state = gr.State([])
                        with gr.Row():
                            tidy_btn = gr.Button("🧹 Tidy prompts — merge duplicate tags (strongest weight wins)",
                                                 size="sm", variant="secondary", scale=3)
                            spell_btn = gr.Button("💡 Fix Danbooru spellings", size="sm", variant="secondary",
                                                  scale=2)
                        with gr.Row(elem_id="gen-bar"):
                            generate_btn = gr.Button("✨ Generate  (Ctrl+Enter)", variant="primary",
                                                     size="lg", scale=4, elem_id="gen-btn")
                            stop_btn     = gr.Button("⏹ Stop", variant="secondary", size="lg", scale=1)
                        gen_info     = gr.HTML("")

                        with gr.Accordion("🎲 Wildcards — different picks for every image", open=False):
                            from backend.wildcards import list_wildcards as _list_wc
                            gr.HTML('<p style="color:#a5a3ad;font-size:13px;margin:0 0 4px;">'
                                    '<code>{smile|pout|grin}</code> picks one per image · <code>{2$$a|b|c}</code> '
                                    'picks two · <code>{3::a|b}</code> makes a 3× likelier · <code>__outfit__</code> '
                                    'picks a line from <code>wildcards/outfit.txt</code> (add your own .txt files there '
                                    'or in <code>models/wildcards/</code>). Picks come from each image\'s seed, so '
                                    'the same seed gives the same picks; the resolved prompt is saved in the image.</p>')
                            _wc0 = _list_wc()
                            # type="index" + a State: with type="values" Gradio looks the click up in
                            # the samples the Dataset was *built* with, so after 🔄 it inserted the wrong one
                            wc_ds = gr.Dataset(label="Click to add to the prompt", components=["textbox"],
                                               samples=[[f"__{n}__"] for n in _wc0] or [["-"]], samples_per_page=40,
                                               type="index")
                            wc_names_state = gr.State([f"__{n}__" for n in _wc0])
                            with gr.Row():
                                wc_preview_btn = gr.Button("👁 Preview 4 picks of this prompt", size="sm")
                                wc_refresh_btn = gr.Button("🔄 Reload wildcard files", size="sm")
                            wc_preview_html = gr.HTML("")

                        scheduler_dd = gr.Dropdown(
                            label="Sampler / Scheduler",
                            choices=list(ns.SCHEDULER_MAP.keys()),
                            value=_ls.get("scheduler", "DPM++ 2M Karras"),
                            info=T("How the picture is denoised step by step. DPM++ 2M AYS: good in 10–12 steps. DPM++ 2M Karras: the all-rounder. PNDM / Heun: a little more grain on SDXL.", "一步步去噪画出图片的方法。DPM++ 2M AYS：10–12 步就够好。DPM++ 2M Karras：万能。PNDM / Heun：SDXL 上颗粒感稍多。"),
                        )
                        with gr.Row():
                            steps_sl    = gr.Slider(1, 150, value=_ls.get("steps", ns.DEFAULT_STEPS), step=1,  label="Steps",
                                                    info=T("AYS samplers: 10–12. Karras / Euler: 20–30.", "AYS 采样器：10–12。Karras / Euler：20–30。"))
                            cfg_sl      = gr.Slider(1, 30,  value=_ls.get("cfg_scale", ns.DEFAULT_CFG), step=0.5, label="CFG Scale",
                                                    info=T("How closely it follows the prompt. Pony / Illustrious: 5–7. SD 1.5: 7–9.", "多严格地按提示词画。Pony / Illustrious：5–7。SD 1.5：7–9。"))
                        with gr.Row():
                            recipe_btn = gr.Button("⚡ Use the measured recipe for this checkpoint", size="sm", scale=2,
                                                   elem_id="recipe-btn")
                            recipe_note = gr.HTML("")

                        with gr.Row():
                            size_preset_dd = gr.Dropdown(
                                label="Size preset", choices=ns._SIZE_PRESETS, value=ns._size_preset_now(_ls), scale=3,
                                allow_custom_value=True,
                                info=T("The sizes each model family was trained at. Shows the size set now.", "每类模型训练时用的尺寸。显示当前设的尺寸。"),
                            )
                            with gr.Column(scale=1, min_width=130):
                                swap_size_btn = gr.Button("⇄ Swap W/H", size="sm")

                        with gr.Row():
                            width_sl    = gr.Slider(256, 2048, value=_ls.get("width", ns.DEFAULT_WIDTH), step=64, label="Width",
                                                    info=T("A multiple of 64.", "64 的倍数。"))
                            height_sl   = gr.Slider(256, 2048, value=_ls.get("height", ns.DEFAULT_HEIGHT), step=64, label="Height",
                                                    info=T("SD 1.5 about 512, SDXL about 1024.", "SD 1.5 约 512，SDXL 约 1024。"))
                            batch_sl    = gr.Slider(1, 8,     value=_ls.get("batch_size", 1), step=1, label="Batch Size",
                                                    info=T("Each picture gets its own seed.", "每张图有自己的种子。"))

                        with gr.Row():
                            seed_num    = gr.Number(value=-1, label="Seed (-1 = random)", precision=0, scale=3,
                                                    info=T("-1 = new every time. The seed used is saved in every picture.", "-1 = 每次随机。用过的种子会存在每张图里。"))
                            with gr.Column(scale=1, min_width=130):
                                seed_reuse_btn  = gr.Button("♻️ Last seed", size="sm")
                                seed_random_btn = gr.Button("🎲 Random", size="sm")
                        with gr.Row():
                            clip_skip_rb = gr.Radio(
                                [1, 2], value=_ls.get("clip_skip") if _ls.get("clip_skip") in (1, 2) else 1,
                                label="CLIP skip",
                                info=T("2 = what most SD 1.5 anime models expect. SDXL ignores it.", "2 = 大多数 SD 1.5 动漫模型的要求。SDXL 不受影响。"))
                        from backend import polish as _polish
                        with gr.Row():
                            polish_dd = gr.Dropdown(
                                list(_polish.CHOICES), value=_polish.clean_choice(_ls.get("polish")), scale=3,
                                label="✨ Polish — fill hires fix / face / hand / eye detail for this kind of picture",
                                info=T("Sets the detail passes below to the recipe measured for the picture's framing. Auto decides for each picture from its own prompt (so a wildcard file can mix portraits and full bodies). Pick a fixed entry to change the passes by hand.", "把下面的细化步骤设成这种取景实测过的配方。自动：每张图按自己的提示词决定（所以通配符里可以混着头像和全身）。选一个固定项，就可以手动改下面的步骤。"))
                            polish_note = gr.HTML("")
                        with gr.Accordion("🔍 Hires fix — generate small, then refine at a higher resolution",
                                          open=bool(_ls.get("hires_on"))):
                            hires_cb = gr.Checkbox(
                                label="Enable hires fix", value=bool(_ls.get("hires_on", False)),
                                info=T("Draws at the model's own size, enlarges, then redraws the details at the big size. No doubled bodies. About 2–3× the time. New pictures only (not img2img).", "先按模型原生尺寸画，放大，再在大图上重画细节。不会画出重复的身体。时间约 2–3 倍。只用于新出图（不用于图生图）。"))
                            _hires_ups = ["Lanczos"] + [m for m in ns.upscaler.available_methods() if m != "Lanczos"]
                            with gr.Row():
                                hires_scale_sl = gr.Slider(1.1, 2.5, value=_ls.get("hires_scale", 1.5), step=0.05,
                                                           label="Upscale by", info=T("1.5× is the sweet spot.", "1.5 倍效果最好。"))
                                hires_denoise_sl = gr.Slider(0.1, 0.8, value=_ls.get("hires_denoise", 0.45), step=0.05,
                                                             label="Hires denoise",
                                                             info=T("0.3 keeps it as it is, 0.45 adds detail, 0.6+ changes it.", "0.3 基本不变，0.45 增加细节，0.6 以上会改画面。"))
                            with gr.Row():
                                hires_steps_sl = gr.Slider(4, 60, value=_ls.get("hires_steps", 15), step=1,
                                                           label="Hires steps",
                                                           info=T("8 is enough for a full body; wide shots: 14.", "全身 8 步够了；远景 14 步。"))
                                hires_up_dd = gr.Dropdown(
                                    _hires_ups, label="Hires upscaler",
                                    value=_ls.get("hires_upscaler") if _ls.get("hires_upscaler") in _hires_ups else "Lanczos",
                                    info=T("Lanczos is instant; Real-ESRGAN gives sharper line art (a few seconds more).", "Lanczos 瞬间完成；Real-ESRGAN 线条更清晰（多几秒）。"))
                        with gr.Accordion("✨ Face & hand detail — re-draw faces / hands at full resolution "
                                          "(ADetailer-style)", open=bool(_ls.get("fd_on") or _ls.get("hd_on") or _ls.get("ed_on") or _ls.get("md_on"))):
                            fd_cb = gr.Checkbox(
                                label="Enable face detail", value=bool(_ls.get("fd_on", False)),
                                info=T("Redraws each face at full resolution: small faces in full-body or group pictures get proper eyes and mouths. ~5–15 s per face.", "把每张脸放大重画：全身或多人图里的小脸能画出正常的眼睛和嘴。每张脸约 5–15 秒。"))
                            with gr.Row():
                                fd_denoise_sl = gr.Slider(0.1, 0.8, value=_ls.get("fd_denoise", 0.4), step=0.05,
                                                          label="Face denoise",
                                                          info=T("0.3 = touch-up, 0.4 = fix details, 0.8 = a different face. Small faces get more by themselves (≤ 100 px: 0.55, ≤ 60 px: 0.65).", "0.3 = 小修，0.4 = 修细节，0.8 = 换一张脸。小脸会自动加大（≤ 100 像素：0.55，≤ 60 像素：0.65）。"))
                                fd_mode_rb = gr.Radio(["auto", "anime", "photo"],
                                                      value=_ls.get("fd_mode") if _ls.get("fd_mode") in
                                                      ("auto", "anime", "photo") else "auto",
                                                      label="Face detector")
                            fd_prompt_txt = gr.Textbox(label="Extra face prompt (optional)",
                                                       value=_ls.get("fd_prompt", ""),
                                                       placeholder=T("detailed eyes, beautiful face", "detailed eyes, beautiful face（用英文标签）"),
                                                       info=T("Added to your prompt for the face pass only.", "只在修脸时加到提示词里。"))
                            with gr.Row():
                                hd_cb = gr.Checkbox(
                                    label="✋ Also re-draw hands", value=bool(_ls.get("hd_on", False)),
                                    info=T("Redraws each hand at full resolution, before the faces. Cleans up smudged fingers; it can't fix a wrong finger count (use 🖐 in Inpaint). ~5–15 s per hand.", "在修脸之前把每只手放大重画。能把糊掉的手指修干净，但改不了手指数量（用局部重绘里的 🖐）。每只手约 5–15 秒。"))
                                hd_denoise_sl = gr.Slider(0.1, 0.7, value=_ls.get("hd_denoise", 0.35), step=0.05,
                                                          label="Hand denoise",
                                                          info=T("0.35 = touch-up. 0.5–0.7 fixes about 2 in 3 mitten or blob hands. A hand that stays broken: 🖐 Re-draw hand in Inpaint (a few tries).", "0.35 = 小修。0.5–0.7 能修好约 2/3 的手套状、团状的手。还是坏的：用局部重绘里的 🖐 重画手（多试几次）。"))
                            with gr.Row():
                                ed_cb = gr.Checkbox(
                                    label="👁 Also re-draw eyes", value=bool(_ls.get("ed_on", False)),
                                    info=T("Redraws both eyes of each face after the face pass; the colour stays in the iris. ~5–25 s per face. Skipped on Pony models (it makes them softer).", "修脸之后重画每张脸的两只眼睛；颜色只留在虹膜里。每张脸约 5–25 秒。Pony 模型会跳过（会让它变糊）。"))
                                ed_denoise_sl = gr.Slider(0.1, 0.6, value=_ls.get("ed_denoise", 0.4), step=0.05,
                                                          label="Eye denoise",
                                                          info=T("0.25–0.3 = tidy up, 0.4 = more iris and pupil detail, 0.5+ = stray marks. Pupils need pixels: use hires or an upscale first.", "0.25–0.3 = 整理，0.4 = 虹膜和瞳孔细节更多，0.5 以上 = 会有杂点。瞳孔需要像素：先用高清修复或放大。"))
                            md_cb = gr.Checkbox(
                                label="🔬 Max detail — Real-ESRGAN 2× before the eye pass",
                                value=bool(_ls.get("md_on", False)),
                                info=T("Doubles the picture before the eye pass, so the eyes get twice the pixels: eyes ~7× more detailed, crisper lines. +50 % time and a bigger file.", "修眼睛之前先把图放大 2 倍，眼睛就有两倍的像素可画：眼睛细节约多 7 倍，线条更清楚。时间多 50 %，文件更大。"))
                        with gr.Accordion("🎚 Quality boosters — PAG, FreeU, CFG rescale",
                                          open=bool(_ls.get("pag_scale") or _ls.get("freeu"))):
                            with gr.Row():
                                pag_sl = gr.Slider(0, 6, value=_ls.get("pag_scale", 0), step=0.5, label="PAG scale",
                                                   info=T("Cleaner shapes, anatomy and backgrounds. 0 = off, 2–3 recommended. About 1.5× the time.", "形状、人体、背景更干净。0 = 关闭，推荐 2–3。时间约 1.5 倍。"))
                                cfg_rescale_sl = gr.Slider(0, 1, value=_ls.get("cfg_rescale", 0), step=0.05,
                                                           label="CFG rescale",
                                                           info=T("Calms burned colours at high CFG. 0 = auto: 0.7 for v-prediction models, otherwise off.", "CFG 高时压一压过曝的颜色。0 = 自动：v-prediction 模型用 0.7，其它关闭。"))
                            freeu_cb = gr.Checkbox(label="FreeU", value=bool(_ls.get("freeu", False)),
                                                   info=T("More detail and contrast for free; can make some anime models too colourful.", "免费多一点细节和对比度；有些动漫模型会因此颜色过艳。"))
                        with gr.Accordion("🎨 Colour strength — paler pictures, same drawing",
                                          open=ns._colour.clamp_strength(_ls.get("cs")) < 1.0):
                            cs_sl = gr.Slider(0.5, 1.0, value=ns._colour.clamp_strength(_ls.get("cs")), step=0.05, label="Colour strength",
                                              info=T("1 = as drawn. 0.8 = 20 % less colour. Lines, shading and lightness stay; applied to the finished picture.", "1 = 原样。0.8 = 颜色淡 20 %。线条、阴影、明暗都不变；在成品图上调整。"))
                        from backend.ui_pose import build_section as _build_pose_section          # 🧍 Pose control (round 34): backend/ui_pose.py
                        pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd = _build_pose_section(ns, _ls).extras
                        with gr.Accordion("🔀 Variations — small changes to an image you like", open=False):
                            with gr.Row():
                                var_seed_num = gr.Number(value=-1, precision=0, label="Variation seed (-1 = random)")
                                var_strength_sl = gr.Slider(
                                    0, 1, value=0, step=0.01, label="Variation strength",
                                    info=T("0 = off. 0.05–0.1 = a close relative (pose and details shift, the character stays). 0.25+ = mostly a new picture. Keep the main seed fixed.", "0 = 关闭。0.05–0.1 = 很像的一张（姿势和细节有变化，角色不变）。0.25 以上 = 基本是新图。主种子要保持不变。"))
                        last_seed_state = gr.State([])      # seed of each image in the gallery
                        selected_idx_state = gr.State(0)    # gallery image the user clicked

                        _gen_total_mb = ns.get_total_vram_mb()
                        _gen_vram_bar = gr.HTML(
                            ns.vram_bar_html(
                                ns.estimate_generate("", ns.DEFAULT_WIDTH, ns.DEFAULT_HEIGHT, 1),
                                _gen_total_mb,
                                "Est. VRAM",
                            )
                        )

                        # img2img toggle
                        with gr.Accordion("🖼 Image-to-Image (optional)", open=False) as i2i_acc:
                            init_image  = gr.Image(label="Input Image", type="pil")
                            i2i_name_tb = gr.Textbox(visible=False)          # the dropped file's own name, filled in by the page
                            strength_sl = gr.Slider(0.05, 1.0, value=0.75, step=0.05, label="Denoise Strength",
                                                    info=T("How much the input picture changes: 0.05–0.2 touch-up, 0.3 subtle, 0.5 restyle, 0.8+ mostly new. Batch Size N = N variations. To recolour an outfit, keep the seed and edit the prompt; for small things (a hair pin, the expression) use 🖌 Inpaint.", "输入图改动多少：0.05–0.2 小修，0.3 轻微，0.5 换风格，0.8 以上基本是新图。批量数 N = N 个变体。想换衣服颜色：保持种子、改提示词；小地方（发夹、表情）用 🖌 局部重绘。"))
                            use_i2i_cb  = gr.Checkbox(label="Use img2img mode", value=False,
                                                      info=T("Start from the picture above instead of from noise.", "从上面的图片开始画，而不是从噪点开始。"))
                            restore_cb  = gr.Checkbox(
                                label="Restore settings from dropped images", value=True,
                                info=T("A picture made by this app (or A1111 / Forge / Civitai) brings back its model, LoRAs, prompts, sampler, steps, CFG, size and seed.", "这个 app（或 A1111 / Forge / Civitai）画的图，拖进来就能恢复它的模型、LoRA、提示词、采样器、步数、CFG、尺寸和种子。"))
                            i2i_restore_html = gr.HTML("")
                            recreate_btn = gr.Button("🔁 Recreate it exactly (img2img off → Generate)",
                                                     variant="primary", size="sm", visible=False)
                            with gr.Row():
                                tag_i2i_btn = gr.Button("🏷 Interrogate — write this image's tags into the prompt "
                                                        "(WD14)", size="sm", variant="secondary", scale=3)
                                tag_thr_sl = gr.Slider(0.2, 0.8, value=0.35, step=0.05, label="Tag threshold",
                                                       scale=1, info=T("Lower = more tags.", "越低标签越多。"))
                            tag_i2i_html = gr.HTML("")
                        with gr.Accordion("🖌 Inpaint — paint what to change", open=False):
                            inp_editor = gr.ImageEditor(
                                label="Image — paint over the part to redraw", type="pil",
                                sources=["upload", "clipboard"], transforms=[],
                                brush=gr.Brush(default_size=40, colors=["#ffffff"], default_color="#ffffff",
                                               color_mode="fixed"),
                                eraser=gr.Eraser(default_size=40))
                            with gr.Row():
                                inp_denoise_sl = gr.Slider(0.1, 1.0, value=0.75, step=0.05, label="Inpaint denoise",
                                                           info=T("0.5 = adjust (an expression), 0.8 = redraw, 1.0 = ignore what's there. To change an accessory use 🦋 Swap below.", "0.5 = 微调（比如表情），0.8 = 重画，1.0 = 完全不管原来的样子。换配饰请用下面的 🦋 更换。"))
                                inp_pad_sl = gr.Slider(0, 256, value=48, step=8, label="Context padding (px)",
                                                       info=T("How much of the surroundings the model sees around the painted area.", "模型能看到涂抹区域周围多大的范围。"))
                            gr.HTML('<p style="color:#a5a3ad;font-size:13px;margin:2px 0;">Uses the prompt, '
                                    'model, LoRAs, sampler, steps, CFG and seed above. Only the painted area '
                                    'changes; it is redrawn at the model\'s native resolution, so small areas '
                                    '(hands, faces) get full detail. Describe what should be there.</p>')
                            inp_btn = gr.Button("🖌 Inpaint", variant="primary", size="sm")
                            with gr.Row():
                                inp_swap_txt = gr.Textbox(value="", label="🦋 Swap an accessory — what should be there instead?", scale=3,
                                                          placeholder=T("gold star hair ornament", "gold star hair ornament（用英文）"),
                                                          info=T("Paint over the whole old accessory (for a hat, also its top above the head), then type the new one: hair ornament, earrings, choker, hat. Not there? Try another seed.", "把旧配饰整个涂掉（帽子要连头顶上面的部分一起涂），再写新的：发饰、耳环、颈圈、帽子。没画出来？换个种子再试。"))
                                inp_swap_btn = gr.Button("🦋 Swap", size="sm", scale=1)
                            with gr.Row():
                                inp_hand_tries = gr.Slider(1, 8, value=4, step=1, label="🖐 Re-draw a hand — tries", scale=3,
                                                           info=T("Paint over the broken hand (nothing painted = the biggest hand found). Each try has its own seed: pick the best. About every other try is a correct hand.", "把画坏的手涂掉（不涂 = 自动选最大的那只手）。每次尝试用不同的种子，挑最好的那张。大约一半的尝试能得到正确的手。"))
                                inp_hand_btn = gr.Button("🖐 Re-draw hand", size="sm", scale=1)


                            gr.Markdown("---")
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:2px 0 6px;">'
                                '<b>img2img Tips:</b> Start with Denoise Strength 0.4-0.6 for refinement. '
                                'Use the prompt to steer what changes. Lower strength = closer to original. '
                                'Great for fixing anatomy, adding detail, or changing lighting on a generated image.</p>'
                            )

                            # ── img2img Enhancer Tags ──────────────────────────────
                            _i2i_btn_list: list[tuple] = []
                            with gr.Accordion("🔧 img2img Enhancer Tags", open=False):
                                gr.HTML(
                                    '<p style="color:#a5a3ad;font-size:13px;margin:0 0 4px;">'
                                    'Click to append enhancement tags to your prompt.</p>'
                                )
                                for _cat, _i2i_tags in ns.I2I_ENHANCER_TAGS.items():
                                    gr.HTML(
                                        f'<p style="font-size:13px;font-weight:bold;'
                                        f'color:#ff9a6b;margin:6px 0 2px;">{_cat}</p>'
                                    )
                                    for _chunk in range(0, len(_i2i_tags), 6):
                                        with gr.Row():
                                            for _tag in _i2i_tags[_chunk:_chunk + 6]:
                                                _btn = gr.Button(_tag, size="sm", elem_classes=["ig-notr"])   # a tag chip shows (and inserts) its tag in every language
                                                _i2i_btn_list.append((_btn, _tag))

                                gr.HTML('<hr style="margin:6px 0;opacity:0.3;">')
                                with gr.Row():
                                    danbooru_meta_btn = gr.Button(
                                        "🌐 Fetch Danbooru Quality Tags", size="sm", variant="secondary"
                                    )
                                    danbooru_general_btn = gr.Button(
                                        "🌐 Fetch Danbooru General Tags", size="sm", variant="secondary"
                                    )
                                danbooru_tags_html = gr.HTML("")

                        # ── Auto-Loop Controls ───────────────────────────────────────
                        with gr.Accordion("🔄 Auto-Loop — Continuous Generation", open=False):
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:0 0 6px;">'
                                'Start looping to automatically generate batch after batch with the '
                                'current settings. Each batch gets a random seed. Images are saved to '
                                '<code>outputs/</code>. Stop anytime with the Stop Loop button.</p>'
                            )
                            with gr.Row():
                                loop_max_batches = gr.Number(
                                    label="Max Batches", value=0, precision=0,
                                    info=T("0 = keep going until you stop it. Otherwise stops after N batches.", "0 = 一直画到你停止。否则画完 N 批就停。"),
                                )
                                loop_delay = gr.Slider(
                                    0, 60, value=5, step=1, label="Delay (seconds)",
                                    info=T("A pause between batches: lets the GPU cool and gives you time to look.", "每批之间停一会儿：让显卡降温，也让你有时间看结果。"),
                                )
                            with gr.Row():
                                loop_start_btn = gr.Button("▶ Start Loop", variant="primary", size="sm")
                                loop_stop_btn  = gr.Button("⏹ Stop Loop", variant="stop", size="sm")
                            loop_status = gr.HTML("")

                        # ── X/Y comparison grid ───────────────────────────────────
                        with gr.Accordion("📊 X/Y grid — compare settings side by side", open=False):
                            gr.HTML('<p style="color:#a5a3ad;font-size:13px;margin:0 0 6px;">One fixed seed, '
                                    'every combination of the values below (current settings for everything '
                                    'else). Numbers: <code>5, 7, 9</code> or ranges <code>4-10:2</code>. '
                                    '<b>Prompt S/R</b>: the first value is a word in your prompt, the others '
                                    'replace it, e.g. <code>red hair, blue hair, green hair</code>; <b>Negative S/R</b> '
                                    'does the same in the negative prompt. A value in quotes keeps its commas, e.g. '
                                    '<code>"pink eyes, magenta eyes"</code>. An empty value <code>""</code> removes the words. '
                                    'Each cell is saved like a normal image; the grid is saved too.</p>')
                            with gr.Row():
                                xy_x_axis = gr.Dropdown(ns._XY_AXES, value="CFG", label="X axis")
                                xy_x_vals = gr.Textbox(value="5, 7, 9", label="X values")
                            with gr.Row():
                                xy_y_axis = gr.Dropdown(ns._XY_AXES, value="none", label="Y axis")
                                xy_y_vals = gr.Textbox(value="", label="Y values")
                            xy_btn = gr.Button("📊 Generate grid", variant="primary", size="sm")

                        # ── Quick Reference Guide ──────────────────────────────────
                        with gr.Accordion("📖 Settings Guide — How to Get Good Images", open=False):
                            gr.HTML('''
        <div style="font-size:13px; color:#ecebf0; line-height:1.6;">
        <h4 style="color:#cba6f7; margin:0 0 8px;">🎯 Character LoRA Cheat Sheet</h4>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-bottom:12px;">
        <tr style="background:#26262b;"><th style="padding:4px 8px; text-align:left;">Setting</th><th style="padding:4px 8px;">Recommended</th><th style="padding:4px 8px;">Notes</th></tr>
        <tr><td style="padding:4px 8px;">Character LoRA weight</td><td style="padding:4px 8px; text-align:center;"><b>0.70 – 0.85</b></td><td style="padding:4px 8px;">Higher = more faithful but may distort</td></tr>
        <tr style="background:#26262b;"><td style="padding:4px 8px;">Style/Effect LoRA weight</td><td style="padding:4px 8px; text-align:center;"><b>0.40 – 0.65</b></td><td style="padding:4px 8px;">Keep LOWER than character to preserve likeness</td></tr>
        <tr><td style="padding:4px 8px;">CFG Scale (Pony/IL)</td><td style="padding:4px 8px; text-align:center;"><b>5.5 – 7.0</b></td><td style="padding:4px 8px;">Lower than SD 1.5. Over 8 = oversaturated</td></tr>
        <tr style="background:#26262b;"><td style="padding:4px 8px;">CFG Scale (SD 1.5)</td><td style="padding:4px 8px; text-align:center;"><b>7.0 – 9.0</b></td><td style="padding:4px 8px;">SD 1.5 needs higher CFG than SDXL</td></tr>
        <tr><td style="padding:4px 8px;">Steps</td><td style="padding:4px 8px; text-align:center;"><b>AYS 10–12 · Karras 20–30</b></td><td style="padding:4px 8px;">More ≠ better: AYS 12 matches 25 Karras steps</td></tr>
        <tr style="background:#26262b;"><td style="padding:4px 8px;">Resolution (SDXL portrait)</td><td style="padding:4px 8px; text-align:center;"><b>832×1216</b></td><td style="padding:4px 8px;">Or 768×1344 for taller composition</td></tr>
        <tr style="background:#26262b;"><td style="padding:4px 8px;">Sampler</td><td style="padding:4px 8px; text-align:center;"><b>DPM++ 2M Karras</b></td><td style="padding:4px 8px;">Euler a = more variety · DDIM = consistent img2img · UniPC = fewer steps</td></tr>
<tr><td style="padding:4px 8px;">img2img denoise</td><td style="padding:4px 8px; text-align:center;"><b>0.4 – 0.6</b></td><td style="padding:4px 8px;">0.2–0.4 fixes details · 0.5–0.7 restyles · 0.8+ mostly regenerates</td></tr>
<tr style="background:#26262b;"><td style="padding:4px 8px;">Seed</td><td style="padding:4px 8px; text-align:center;"><b>-1 → ♻️</b></td><td style="padding:4px 8px;">Explore with random seeds, then ♻️ reuse the one you like and tweak the prompt</td></tr>
<tr><td style="padding:4px 8px;">Resolution (SD 1.5 portrait)</td><td style="padding:4px 8px; text-align:center;"><b>512×768</b></td><td style="padding:4px 8px;">Never exceed 768px on SD 1.5</td></tr>
        </table>

        <h4 style="color:#cba6f7; margin:0 0 8px;">📝 Prompt Structure (order matters!)</h4>
        <ol style="margin:0 0 12px; padding-left:20px;">
        <li><b>Quality tags</b> — <code>score_9, score_8_up, masterpiece, best quality</code> (Pony/IL only)</li>
        <li><b>Character trigger</b> — <code>my_character</code> or whatever the LoRA specifies</li>
        <li><b>Character features</b> — <code>green eyes, blonde hair, long hair, french_braid</code></li>
        <li><b>Subject/pose</b> — <code>1girl, solo, full body, standing, looking at viewer</code></li>
        <li><b>Scene/action</b> — <code>sitting on a bench, looking back, wind</code></li>
        <li><b>Style/lighting</b> — <code>cinematic lighting, vibrant colors, sharp focus</code></li>
        </ol>

        <h4 style="color:#cba6f7; margin:0 0 8px;">⚠️ Common Mistakes</h4>
        <ul style="margin:0; padding-left:20px;">
        <li><b>LoRA weight too high (>1.0)</b> → Distorted face, burned colors, artifacts</li>
        <li><b>CFG too high (>10 on Pony)</b> → Oversaturated, "deep-fried" look</li>
        <li><b>Too many LoRAs at high weights</b> → Muddy, conflicting styles. Lower slots 2-3 first</li>
        <li><b>Wrong trigger words</b> → Character not recognized. Check Civitai page for exact triggers</li>
        <li><b>(tag: 2.0) emphasis</b> → Too strong! Use 1.1-1.3 max for emphasis</li>
        </ul>
        <p style="margin:10px 0 0; color:#a5a3ad;">More: Help tab → Quick Start · Generation Parameters · Quality Tag Cheatsheet.</p>
        </div>
        ''')

                        # ── Prompt Presets ──────────────────────────────────────────
                        with gr.Accordion("💡 Prompt Presets", open=False):
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:0 0 6px;">'
                                'Select a preset and click Replace or Append. '
                                'Quality boosters and scene templates — the Help tab (Quality Tag Cheatsheet) explains the tags.</p>'
                            )
                            preset_dd = gr.Dropdown(
                                label="Preset",
                                choices=list(ns._PROMPT_PRESETS.keys()),
                                value=list(ns._PROMPT_PRESETS.keys())[0],
                                interactive=True,
                            )
                            with gr.Row():
                                preset_replace_btn = gr.Button("↩ Replace prompts", size="sm")
                                preset_append_btn  = gr.Button("＋ Append to prompts", size="sm")

                        # ── My Saved Prompts ────────────────────────────────────────
                        with gr.Accordion("📁 My Saved Prompts", open=False):
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:0 0 6px;">'
                                'Save / load your own positive prompts. '
                                'Presets are stored separately for SD 1.5 and XL/Pony/IL.</p>'
                            )
                            user_preset_dd = gr.Dropdown(
                                label="Saved Prompts",
                                choices=ns._list_user_presets(),
                                interactive=True,
                            )
                            with gr.Row():
                                user_load_btn = gr.Button("📂 Load", size="sm")
                                user_delete_btn = gr.Button("🗑️ Delete", size="sm", variant="stop")
                            with gr.Row():
                                user_preset_name = gr.Textbox(
                                    label="Preset name",
                                    placeholder=T("cafe scene, white dress", "cafe scene, white dress"),
                                    scale=3,
                                )
                                user_save_btn = gr.Button("💾 Save Prompt", size="sm", scale=1)
                            user_preset_status = gr.HTML("")

                        # ── Save / Load Generation Settings ─────────────────────────
                        with gr.Accordion("⚙️ Save / Load Settings", open=False):
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:0 0 6px;">'
                                'Saves the checkpoint, VAE, LoRA slots and weights, prompts, sampler, steps, '
                                'CFG, size, seed, hires fix, face detail and boosters — and the image selected '
                                'in the gallery as its example.</p>'
                            )
                            settings_dd = gr.Dropdown(
                                label="Saved Settings",
                                choices=ns._list_saved_settings(),
                                interactive=True,
                            )
                            settings_card = gr.HTML("")
                            settings_preview = gr.Image(label="Made with these settings", height=260,
                                                        interactive=False, visible=False)
                            with gr.Row():
                                settings_load_btn = gr.Button("📂 Load Settings", size="sm")
                            with gr.Row():
                                settings_name_txt = gr.Textbox(
                                    label="Settings name",
                                    placeholder=T("cafe scene, or portraits/cafe scene (the folder groups them)", "cafe scene，或 portraits/cafe scene（斜杠前是分组文件夹）"),
                                    scale=3,
                                )
                                settings_save_btn = gr.Button("💾 Save Settings", size="sm", scale=1)
                            settings_status = gr.HTML("")

                        # ── Quick Tag Bar ────────────────────────────────────────────
                        _tag_btn_list: list[tuple] = []   # (button, tag_text) — wired below
                        with gr.Accordion("🏷️ Quick Tags", open=False):
                            gr.HTML(
                                '<p style="color:#a5a3ad;font-size:13px;margin:0 0 4px;">'
                                'Click any tag to insert it into the selected prompt box. '
                                'Toggle the target with the radio below.</p>'
                            )
                            tag_target = gr.Radio(
                                ["➕ Positive", "➖ Negative"],
                                value="➕ Positive",
                                label="Insert into",
                                interactive=True,
                            )
                            for _cat_name, _tags in ns._TAG_CATEGORIES.items():
                                gr.HTML(
                                    f'<p style="font-size:13px;font-weight:bold;'
                                    f'color:#cba6f7;margin:6px 0 2px;">{_cat_name}</p>'
                                )
                                for _chunk_start in range(0, len(_tags), 8):
                                    with gr.Row():
                                        for _tag in _tags[_chunk_start:_chunk_start + 8]:
                                            _btn = gr.Button(_tag, size="sm", elem_classes=["ig-notr"])   # a tag chip shows (and inserts) its tag in every language
                                            _tag_btn_list.append((_btn, _tag))

                        # ── SmartSplit status banner (shown when active) ─────────────
                        smartsplit_banner = gr.HTML(ns._build_smartsplit_banner())

                    # ── Output column (next to the controls, no scrolling) ────
                    with gr.Column(scale=6, min_width=360, elem_id="gen-output-col", elem_classes=["nd-canvas-col"]):
                        output_gallery = gr.Gallery(
                            label="Output",
                            elem_id="gen-canvas", elem_classes=["nd-canvas"],
                            columns=3,
                            object_fit="contain",
                            height=640,
                            preview=True,
                            buttons=["download", "fullscreen"],
                        )
                        last_generated_images = gr.State([])
                        selected_gallery_image = gr.State(None)

                        with gr.Row():
                            gal_send_i2i_btn = gr.Button("🖼 Send to img2img", size="sm")
                            gal_send_up_btn  = gr.Button("🔍 Send to Upscale", size="sm")
                            open_outputs_btn = gr.Button("📂 Show in folder", size="sm")
                            gal_more_btn = gr.Button("🔀 More like this", size="sm")
                        gal_status = gr.HTML("")

    # ── Event wiring ──────────────────────────────────────────────────────────
    def do_load_model(model_path, vae_path, _from_generate=False):
        disk = ns._hf_disk_problem(model_path)
        if disk:
            return f'<p style="color:#f38ba8;">❌ {html.escape(disk)}</p>', gr.update()
        from backend.sd_pipeline import _is_sdxl

        # Detect model type BEFORE loading
        is_xl = _is_sdxl(model_path)

        # Swap the active pipeline to the correct type
        if is_xl:
            if not isinstance(ns.sd, ns.SDXLPipeline):
                # Switching from SD 1.5 → SDXL: unload SD 1.5 pipeline
                ns._sd15._unload()
                ns.sd = ns._sdxl
        else:
            if isinstance(ns.sd, ns.SDXLPipeline):
                # Switching from SDXL → SD 1.5: unload SDXL pipeline
                ns._sdxl._unload()
                ns.sd = ns._sd15

        # Snapshot active LoRAs — sd._unload() clears them during model reload
        saved_loras = dict(ns.sd._lora_adapters)
        # Preload button: abort any in-progress generation to avoid racing the reload.
        # When Generate itself loads the model, leave the flag alone — resetting it
        # here used to swallow a Stop pressed while the model was loading.
        if not _from_generate:
            ns._generation_abort.set()
        vae, vae_warn = _effective_vae(model_path, vae_path)
        msg = ns.sd.load_model(model_path, vae)
        if not _from_generate:
            ns._generation_abort.clear()

        # Auto-rebuild SmartSplit pipe — ONLY for SD 1.5 models
        if ns._smartsplit_cfg.enabled and ns.sd.pipe is not None:
            if is_xl:
                ns._smartsplit_pipe = None
                msg += " ⚠️ SmartSplit disabled (SDXL not supported, using standard path)"
            else:
                try:
                    from pathlib import Path as _P
                    stem = _P(model_path).stem if model_path else "model"
                    ns._smartsplit_pipe = ns.SmartSplitPipeline(ns.sd.pipe, ns._smartsplit_cfg, stem)
                except Exception as e:
                    print(f"[SmartSplit] Failed to rebuild pipeline: {e}")
                    ns._smartsplit_pipe = None

        # Re-apply LoRAs that were active before the switch
        lora_status = ""
        if saved_loras and ns.sd.pipe is not None:
            ns.sd._lora_adapters = saved_loras
            try:
                ns.sd._reload_all_loras()
                names = [v[0] for v in saved_loras.values()]
                lora_status = f"<br>🔁 Re-applied LoRAs: {', '.join(names)}"
            except Exception as e:
                print(f"[LoRA] Re-apply failed after model switch: {e}")
                ns.sd._lora_adapters = {}
                lora_status = "<br>⚠️ Previous LoRAs dropped (incompatible with new model)"

        # Resolution / quality tag hint based on model family (none when the load failed or was refused: the family
        # would still be the previous model's)
        family = ns.sd.model_family if ns.sd.pipe is not None else None
        res_hint = ""
        if family == "pony":
            res_hint = (
                "<br>🐴 <b>Pony model detected</b> — use <b>1024×1024</b> or <b>832×1216</b>. "
                "Quality tags: <code>score_9, score_8_up, score_7_up</code>"
            )
        elif family == "illustrious":
            res_hint = (
                "<br>🎨 <b>Illustrious model detected</b> — use <b>1024×1024</b> or <b>832×1216</b>. "
                "Quality tags: <code>masterpiece, best quality</code>"
            )
        elif family == "sdxl":
            res_hint = (
                "<br>📐 <b>SDXL model detected</b> — use <b>1024×1024</b> or <b>832×1216</b>. "
                "512px will produce low-quality output."
            )
        elif family == "sd15":
            res_hint = "<br>📐 SD 1.5 — use <b>512×512</b> or <b>512×768</b>."

        color = "#a6e3a1" if "✅" in msg else "#f38ba8"
        status_html = f'<p style="color:{color};">{msg}{lora_status}{res_hint}{vae_warn}</p>'
        # Refresh user preset dropdown for the new model family
        return status_html, gr.update(choices=ns._list_user_presets())

    def _active_loras_html() -> str:
        if not ns.sd.loaded_loras:
            return ""
        badges = "".join(
            f'<span style="background:#a6e3a1;color:#141416;padding:2px 8px;'
            f'border-radius:9px;margin:2px;font-size:13px;">Slot {i+1}: {n}</span>'
            for i, (_, v) in enumerate(sorted(ns.sd._lora_adapters.items()))
            for n in [v[0]]
        )
        return f'<p style="margin:4px 0;">{badges}</p>'

    def do_apply_lora(lora_path, weight, slot=0):
        if not lora_path or lora_path == "none":
            return '<p style="color:#f38ba8;">Select a LoRA first.</p>', _active_loras_html()
        bad = _lora_mismatch(lora_path)
        if bad:
            return f'<p style="color:#f38ba8;">❌ {bad}</p>', _active_loras_html()
        msg = ns.sd.load_lora(lora_path, weight, slot=slot)
        color = "#a6e3a1" if "✅" in msg else "#f38ba8"
        return f'<p style="color:{color};">{msg}</p>', _active_loras_html()

    def do_remove_lora(slot):
        msg = ns.sd.remove_lora(slot)
        return f'<p style="color:#a6e3a1;">{msg}</p>', _active_loras_html()

    def do_remove_loras():
        msg = ns.sd.unload_loras()
        return f'<p style="color:#a6e3a1;">{msg}</p>', _active_loras_html()

    def do_stop():
        ns._autoloop_active.clear()
        ns._generation_abort.set()
        return ('<p style="color:#fab387;">⏹ Stopped. (If a model was loading, it finishes loading '
                'and stays ready; a running generation ends after its current step.)</p>')

    def _detail_pass(kind, imgs, seeds, prompt, neg_prompt, steps, cfg, scheduler, ex, progress):
        """Face, hand or eye detail on every image (same seed per image, low denoise)."""
        import math
        from backend.detail_tools import face_detail, hand_detail, eye_detail, detail_schedule_steps
        face = kind == "face"
        den = {"face": ex["fd_denoise"], "hand": ex["hd_denoise"], "eye": ex["ed_denoise"]}[kind]
        label, icon, what = {"face": ("Face", "✨", "face"), "hand": ("Hand", "✋", "hand"),
                             "eye": ("Eye", "👁", "eye")}[kind]
        t0, out, found, errors = ns.time.time(), [], [], []
        # ~half the main steps actually run (ADetailer runs steps × denoise). SDXL A/B at 1024²:
        # 0.8× (~22 steps) ~45 s per face, 0.5× (~14) ~28 s, faces no worse
        fsteps = detail_schedule_steps(kind, steps, den)              # the eye pass runs 8 steps instead of 10 (round 8: equal quality, 21 % cheaper)
        for i, im in enumerate(imgs):
            if ns._generation_abort.is_set():
                raise ns._GenerationAborted()
            progress(0, desc=f"{label} detail {i + 1}/{len(imgs)}: finding {what}s…")

            def cb(step, total, i=i):
                if ns._generation_abort.is_set():
                    raise ns._GenerationAborted()
                progress(step / total, desc=f"{label} detail {i + 1}/{len(imgs)}: step {step}/{total}")
            try:
                kw = dict(denoise=den, steps=fsteps, cfg=cfg, seed=seeds[i] if i < len(seeds) else seeds[-1],
                          scheduler=scheduler, clip_skip=ex["clip_skip"], step_callback=cb)
                if face:
                    res, n = face_detail(ns.sd, im, prompt, neg_prompt, mode=ex["fd_mode"], face_prompt=ex["fd_prompt"],
                                         **kw)
                elif kind == "eye":
                    res, n = eye_detail(ns.sd, im, prompt, neg_prompt, **kw)
                else:
                    res, n = hand_detail(ns.sd, im, prompt, neg_prompt, **kw)
            except ns._GenerationAborted:
                raise
            except Exception as e:
                import traceback
                traceback.print_exc()
                errors.append(str(e).splitlines()[0][:160] if str(e) else type(e).__name__)
                res, n = im, 0
            if hasattr(im, "info"):
                res.info = dict(im.info)
            out.append(res); found.append(n)
        note = (f'<br>{icon} {label} detail: {sum(found)} {what}(s) re-drawn '
                f'({", ".join(str(n) for n in found)}) · denoise {den:g} · {ns.time.time() - t0:.1f}s'
                if sum(found) else f'<br>{icon} {label} detail: no {what}s found' if not errors else '')
        if kind == "hand" and sum(found):
            try:      # round 48: the judge on the finished pictures
                from backend.detail_tools import hands_look_off
                _off = sum(hands_look_off(r_)[0] for r_ in out)
                if _off:
                    note += f' · ⚠ {_off} hand(s) still look off'
            except Exception:
                pass
        if kind == "hand" and not sum(found) and not errors:
            from backend.detail_tools import hand_detector_available
            if not hand_detector_available():
                note = "<br>✋ Hand detail skipped: the hand detector couldn't be downloaded (retried in 5 min)."
        if kind == "eye" and not sum(found) and not errors:
            from backend.detail_tools import eye_detector_available
            if not eye_detector_available():
                note = "<br>👁 Eye detail skipped: the eye detector couldn't be loaded (retried in 5 min)."
        if errors:   # it used to say "no faces found" when the pass had failed
            note += (f'<br><span style="color:#f38ba8;">{icon} {label} detail failed on {len(errors)} image(s): '
                     f'{html.escape(errors[0])}</span>')
        return out, note

    def _hires_pass(imgs, seeds, prompt, neg_prompt, cfg, scheduler, ex, progress):
        """Hires fix: upscale each first-pass image and re-draw it with img2img at that size
        (same seed). SD 1.5 is capped at 1536 px and SDXL at 2048 px on the long side."""
        import math
        t0 = ns.time.time()
        xl = ns.sd.model_family in ("sdxl", "pony", "illustrious")
        cap = 2048 if xl else 1536
        steps2 = min(150, math.ceil(ex["hires_steps"] / ex["hires_denoise"]))   # img2img runs steps × denoise
        out, size, ups = [], None, []
        for i, im in enumerate(imgs):
            w, h = im.size
            tw, th = w * ex["hires_scale"], h * ex["hires_scale"]
            f = min(1.0, cap / max(tw, th))
            tw, th = int(round(tw * f / 8)) * 8, int(round(th * f / 8)) * 8
            size = (w, h, tw, th)
            if ns._generation_abort.is_set():      # Stop between phases, not only inside the sampler
                raise ns._GenerationAborted()
            progress(0, desc=f"Hires fix {i + 1}/{len(imgs)}: upscaling to {tw}×{th}…")
            ups.append(ns._upscale_to(im, tw, th, ex["hires_upscaler"]))
        # all upscales first, then free Real-ESRGAN's DirectML session before the big img2img passes
        if ex["hires_upscaler"] != "Lanczos":
            ns.upscaler.release()
        for i, up in enumerate(ups):
            if ns._generation_abort.is_set():
                raise ns._GenerationAborted()

            def cb(step, total, i=i):
                if ns._generation_abort.is_set():
                    raise ns._GenerationAborted()
                # img2img runs int(total × denoise) steps and diffusers numbers them from 1 within
                # that slice (the old "step − (total − done)" stayed at 0 for the whole pass)
                done = max(1, int(total * ex["hires_denoise"]))
                k = min(max(0, step), done)
                progress(k / done, desc=f"Hires fix {i + 1}/{len(imgs)}: step {k}/{done}")
            r, _ = ns.sd.img2img(up, prompt, neg_prompt, ex["hires_denoise"], steps2, cfg,
                              seeds[i] if i < len(seeds) else seeds[-1], scheduler,
                              step_callback=cb, clip_skip=ex["clip_skip"])
            out.append(r[0] if r else up)
        w, h, tw, th = size
        note = (f'<br>🔍 Hires fix: {w}×{h} → {tw}×{th} · denoise {ex["hires_denoise"]:g} · '
                f'{ex["hires_steps"]} steps · {html.escape(ex["hires_upscaler"])} · {ns.time.time() - t0:.1f}s')
        return out, note

    def do_generate(
        prompt, neg_prompt, scheduler, steps, cfg, width, height, batch,
        seed, init_img, strength, use_i2i, auto_quality=True, extra=None, progress=gr.Progress(),
        template=None,
    ):
        # (the abort flag is cleared by the caller when the run starts — clearing it
        #  here would discard a Stop pressed while the model was loading)
        if ns._generation_abort.is_set():
            return [], '<p style="color:#fab387;">⏹ Generation stopped.</p>', []
        from backend.sampling import reset_power_samples
        reset_power_samples()                          # the "looks power-limited" hint is about this picture's passes
        cool_wait = [ns._thermal_wait(progress)]          # Settings → 🌡 pause while hot (off unless set)
        if ns._generation_abort.is_set():
            return [], '<p style="color:#fab387;">⏹ Generation stopped.</p>', []
        steps, cfg, width, height, batch, seed, strength, fixes = ns._clean_gen_args(
            steps, cfg, width, height, batch, seed, strength, img2img=bool(use_i2i and init_img is not None))
        if use_i2i and init_img is None:
            fixes.append("img2img is on but no image is loaded — made a new image from the prompt instead")
        prompt, neg_prompt = prompt or "", neg_prompt or ""
        ex = ns._clean_extra(extra)
        # ✨ Polish = Auto: the recipe comes from this picture's own prompt. A dynamic prompt is split below into one call per picture (each with its resolved prompt, extra["polish"] still Auto), so it is applied there.
        polish_name = None
        if _polish.is_auto(ex["polish"]):
            from backend import wildcards as _wc_p
            if template is not None or not (_wc_p.is_dynamic(prompt) or _wc_p.is_dynamic(neg_prompt)):
                ex, polish_name = ns._apply_polish_auto(ex, prompt)
        # 🧍 Pose control (round 34): the skeleton is drawn at this picture's size; PAG is forced to 0 while it is on (the pair did not fit the card)
        pc_ctl = pc_rec = None
        pc_note = ""
        pc_key = "composition_control" if ex["pc_type"] == ns._pose.TYPE_COMP else "pose_control"          # round 37: Composition (depth) records its own key
        if ex["pc_on"]:
            pc_ctl, pc_rec, pc_err, pc_note = ns._pose_control_setup(ex, width, height, bool(use_i2i and init_img is not None))
            if pc_err:
                return [], f'<p style="color:#f38ba8;">❌ {html.escape(pc_err)}</p>', []
            if pc_ctl is not None:
                # round 35: keeping the pose model for the next picture of a batch is off (pose_control.KEEP_RESIDENT: it spilled ~1 GB on 12 GB); when on, only when no pass follows this one
                pc_ctl["keep"] = ns._pose.KEEP_RESIDENT and not (ex["hires_on"] or ex["hd_on"] or ex["fd_on"] or ex["ed_on"] or ex["md_on"])
        # PAG / FreeU / CFG rescale are read by backend.sampling.run_pipe for every pass
        # (txt2img, hires, face detail) of this run; cfg_rescale 0 = auto (0.7 for v-pred)
        ns.sd.boosters = {"pag": 0.0 if pc_ctl else ex["pag_scale"], "freeu": ex["freeu"], "cfg_rescale": ex["cfg_rescale"] or None}
        from backend import wildcards as _wc
        if template is None and (_wc.is_dynamic(prompt) or _wc.is_dynamic(neg_prompt)):
            # Dynamic prompt: each image gets its own picks (from its own seed), one at a time
            if seed < 0:
                import random
                seed = random.randint(0, 2**32 - 1 - batch)
            n = batch                     # img2img too: one variation of the input per seed
            all_imgs, infos, seeds_used, missing = [], [], [], []
            for i in range(n):
                s_i = (seed + i) % 2**32
                p_i = _wc.resolve(prompt, s_i, missing)
                n_i = _wc.resolve(neg_prompt, s_i, missing)
                ex_i = dict(ex, var_seed=(ex["var_seed"] + i) % 2**32 if ex["var_seed"] >= 0 else -1)
                imgs_i, info_i, _ = do_generate(
                    p_i, n_i, scheduler, steps, cfg, width, height, 1, s_i, init_img, strength, use_i2i,
                    auto_quality=auto_quality, extra=ex_i, progress=progress,
                    template={"prompt": prompt, "negative": neg_prompt})
                if not imgs_i:          # stopped or failed: report it and stop the batch
                    infos.append(info_i)
                    break
                all_imgs += imgs_i
                seeds_used += list(getattr(ns.sd, "last_seeds", None) or [s_i])
                infos.append(f'<p style="color:#cba6f7;font-size:13px;margin:2px 0;">🎲 #{i + 1}: '
                             f'<code>{html.escape(p_i)}</code></p>' + info_i)
            ns.sd.last_seeds = seeds_used
            ns.sd.boosters = {}
            if missing:
                infos.insert(0, '<p style="color:#f9e2af;font-size:13px;">⚠ Unknown wildcard(s): '
                             + ", ".join(f"<code>__{html.escape(m)}__</code>" for m in missing)
                             + " — add a .txt file to ImageGenApp/wildcards/ or models/wildcards/</p>")
            return all_imgs, "".join(infos), all_imgs
        if use_i2i and init_img is not None:
            # SD 1.5 attention at 2048 px needs ~4 GB per head slice and makes nothing better
            xl = ns.sd.model_family in ("sdxl", "pony", "illustrious")
            init_img, img_fix = ns._fit_init_image(init_img, max_side=2048 if xl else 1280)
            fixes += img_fix
        fixes_note = (f'<br><span style="color:#f9e2af;">Adjusted: {"; ".join(fixes)}</span>'
                      if fixes else "")
        if scheduler in ns._SDXL_BAD_SAMPLERS and ns.sd.model_family in ns._SDXL_FAMILIES:
            fixes_note += (f'<br><span style="color:#fab387;">ℹ {scheduler} leaves a little more grain in skies and '
                           f'backgrounds than DPM++ 2M AYS / Karras on SDXL models.</span>')

        # ── Optionally add the quality tags each model family was trained with ─
        added_tags = added_neg = ""
        if auto_quality:
            added_tags, added_neg = ns._family_quality(ns.sd.model_family, prompt, neg_prompt)
            if added_tags:
                prompt = ns.merge_prompts(added_tags, prompt)
            if added_neg:
                neg_prompt = ns.merge_prompts(neg_prompt, added_neg)
        tags_note = ((f'<br><span style="color:#a5a3ad;">Auto-added quality tags: <code>{added_tags}</code>'
                      + (f' · negative: <code>{added_neg}</code>' if added_neg else "") + '</span>')
                     if (added_tags or added_neg) else "") + fixes_note
        # ── 🧹 Negative hygiene: each repeated prompt tag once, drop the negative tags the prompt asks for, keep their repeats once
        #    (Settings). The prompt box keeps what was typed; the record holds what ran.
        from backend import neg_hygiene as _nh
        if _nh.CONFIG["on"]:
            prompt, _nh_prompt_merged = _nh.dedupe_prompt(prompt)
            neg_prompt, _nh_dropped, _nh_merged = _nh.prune_negative(prompt, neg_prompt, _nh.load_aliases(ns.SETTINGS_DIR))
            tags_note += _nh.note_html(_nh_dropped, _nh_merged, _nh_prompt_merged)

        try:
            # ── SmartSplit path ────────────────────────────────────────────────
            if ns._smartsplit_cfg.enabled and ns._smartsplit_pipe is not None and not use_i2i:
                from backend.sd_pipeline import _load_scheduler
                _load_scheduler(ns._smartsplit_pipe.pipe, scheduler)
                if seed < 0:           # pick it here so the saved metadata has the real seed
                    import random
                    seed = random.randint(0, 2**32 - 1)

                def prog_cb(pct, msg):
                    if ns._generation_abort.is_set():
                        raise ns._GenerationAborted()
                    progress(pct, desc=msg)

                imgs, timing = ns._smartsplit_pipe.generate(
                    prompt=prompt, negative_prompt=neg_prompt,
                    width=width, height=height, steps=steps, cfg_scale=cfg,
                    seed=seed, scheduler_fn=None, batch_size=batch,
                    progress_callback=prog_cb,
                )
                ns._save_outputs(imgs, dict(
                    mode="txt2img", prompt=prompt, negative_prompt=neg_prompt,
                    steps=steps, cfg_scale=cfg, seeds=[seed], scheduler=scheduler,
                    width=width, height=height,
                    **({"prompt_template": template["prompt"],
                        "negative_template": template["negative"] or None} if template else {}),
                ), pipe=ns.sd)
                # SmartSplit runs plain txt2img only: say which settings it didn't apply (audit F-27)
                skipped = [lbl for lbl, on in (("hires fix", ex["hires_on"]), ("face detail", ex["fd_on"]),
                                                ("hand detail", ex["hd_on"]), ("eye detail", ex["ed_on"]), ("max detail", ex["md_on"]),
                                                ("PAG", ex["pag_scale"] > 0), ("pose control" if ex["pc_type"] != ns._pose.TYPE_COMP else "composition control", ex["pc_on"]),
                                                ("FreeU", ex["freeu"]), ("CFG rescale", ex["cfg_rescale"] > 0),
                                                ("CLIP skip", ex["clip_skip"] > 1),
                                                ("variation seed", ex["var_strength"] > 0)) if on]
                skip_note = (f'<br><span style="color:#fab387;">SmartSplit does not apply: {", ".join(skipped)} — '
                             f'switch SmartSplit off in Settings to use them.</span>' if skipped else "")
                info_html = (
                    f'<p style="color:#a5a3ad;font-size:13px;">'
                    f'SmartSplit | Seed:{seed} | Steps:{steps} | {width}×{height}<br>'
                    f'{ns._smartsplit_pipe.timing_html(timing)}{skip_note}{tags_note}</p>'
                )
                return imgs or [], info_html, imgs or []

            # ── Standard single-GPU path ───────────────────────────────────────
            progress(0, desc="Encoding prompts…")

            def _std_progress(step, total):
                if ns._generation_abort.is_set():
                    raise ns._GenerationAborted()
                progress(step / total, desc=f"Step {step}/{total}")

            if use_i2i and init_img is not None:
                # Batch Size N = N variations of the input (seed, seed + 1, …); the pipelines draw one picture per call
                if seed < 0 and batch > 1:
                    import random
                    seed = random.randint(0, 2**32 - 1 - batch)
                imgs, info, i2i_seeds = [], "", []
                for k in range(batch):
                    if ns._generation_abort.is_set():
                        break
                    im_k, info = ns.sd.img2img(
                        init_img, prompt, neg_prompt, strength, steps, cfg, (seed + k) % 2**32 if seed >= 0 else seed, scheduler,
                        step_callback=_std_progress, clip_skip=ex["clip_skip"],
                    )
                    if not im_k:
                        break
                    imgs += im_k
                    i2i_seeds += list(getattr(ns.sd, "last_seeds", None) or [(seed + k) % 2**32])
                if i2i_seeds:
                    ns.sd.last_seeds = i2i_seeds
                if len(i2i_seeds) > 1:
                    info += f" | {len(i2i_seeds)} variations, seeds {i2i_seeds[0]}–{i2i_seeds[-1]}"
                i2i_size = imgs[0].size if imgs else None      # the record's size: before any later pass (max detail doubles it)
            else:
                ns.sd.control = pc_ctl            # only the txt2img pass is controlled (hires / detail passes draw on the finished picture)
                try:
                    imgs, info = ns.sd.txt2img(
                        prompt, neg_prompt, width, height, steps, cfg, seed, scheduler, batch,
                        step_callback=_std_progress, clip_skip=ex["clip_skip"],
                        var_seed=ex["var_seed"], var_strength=ex["var_strength"],
                    )
                finally:
                    ns.sd.control = None
            seeds = list(getattr(ns.sd, "last_seeds", None) or [seed])
            var_seeds = list(getattr(ns.sd, "last_var_seeds", None) or []) if ex["var_strength"] > 0 else []
            hires_note = fd_note = hd_note = ed_note = md_note = i2i_note = ""
            # Stop / an error during a later pass keeps the images of the last finished stage (they
            # used to be thrown away with the whole run — a 25 s base image lost to a hires OOM).
            halted = ""

            def _post_pass(label, run):
                nonlocal imgs, halted
                try:
                    cool_wait[0] += ns._thermal_wait(progress)
                    if ns._generation_abort.is_set():
                        raise ns._GenerationAborted()
                    imgs, note = run()
                    return note
                except ns._GenerationAborted:
                    halted = f"⏹ Stopped during {label}"
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    if "out of memory" in str(e).lower():
                        import gc, torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    halted = f"❌ {label} failed ({html.escape(str(e).splitlines()[0][:140] if str(e) else type(e).__name__)})"
                finally:
                    ns.sd.last_seeds = seeds        # the img2img passes overwrite them
                return ""

            if ex["hires_on"] and imgs and use_i2i and init_img is not None:
                i2i_note = ("<br>🔍 Hires fix skipped: img2img keeps the input picture's size (upscale it first, or use 🔬 Max detail).")
            if ex["hires_on"] and imgs and not (use_i2i and init_img is not None):
                # PAG shapes the composition in the first pass; in the hires pass it only cost time
                # (1248×1824: ~130 s instead of ~75) and VRAM (peak 10.9 of 12 GB, batch 3)
                _b = dict(getattr(ns.sd, "boosters", None) or {})
                ns.sd.boosters = dict(_b, pag=0)
                try:
                    hires_note = _post_pass("hires fix", lambda: _hires_pass(
                        imgs, seeds, prompt, neg_prompt, cfg, scheduler, ex, progress))
                finally:
                    ns.sd.boosters = _b
            # hands first: a hand next to the face (peace sign, chin rest) would otherwise be
            # repainted over the finished face's edge
            if ex["hd_on"] and imgs and not halted:
                hd_note = _post_pass("hand detail", lambda: _detail_pass(
                    "hand", imgs, seeds, prompt, neg_prompt, steps, cfg, scheduler, ex, progress))
            if ex["fd_on"] and imgs and not halted:
                fd_note = _post_pass("face detail", lambda: _detail_pass(
                    "face", imgs, seeds, prompt, neg_prompt, steps, cfg, scheduler, ex, progress))
            # max detail: 2× the finished picture so the eye pass has pixels to draw on (round 14)
            if ex["md_on"] and imgs and not halted:
                md_note = _post_pass("max detail", lambda: ns._max_detail_pass(imgs, progress))
            # eyes last: the face pass would otherwise redraw them again at its lower resolution
            ed_skip = ""
            if ex["ed_on"] and imgs and not halted and ns._eye_pass_skipped(ns.sd):
                # round 5: the eye pass softened the Pony checkpoint by 28 % at every denoise (4 bases) — skip, and say so
                ed_skip = '<br>👁 Eye detail skipped: it blurs Pony-family models (measured −28 % eye detail).'
            elif ex["ed_on"] and imgs and not halted:
                ed_note = _post_pass("eye detail", lambda: _detail_pass(
                    "eye", imgs, seeds, prompt, neg_prompt, steps, cfg, scheduler, ex, progress))
            # colour strength: LAB chroma scale of the FINISHED picture, after every pass (no pass reads a scaled picture; round 25)
            cs_note = ""
            if ex["cs"] < 1.0 and imgs:
                try:
                    imgs = [ns._colour.scale_colour(im, ex["cs"]) for im in imgs]
                    cs_note = f'<br>🎨 Colour strength {ex["cs"]:g}'
                except Exception as e:
                    print(f"[Colour] scale failed: {e}")
            polish_note_html = f'<br>✨ Polish Auto → {polish_name}' if polish_name else ""
            halt_note = (f'<br><span style="color:#fab387;">{halted} — saved the images from before it.</span>'
                         if halted else "")
            info_html = (f'<p style="color:#a5a3ad;font-size:13px;">{info}{polish_note_html}{hires_note}{i2i_note}{hd_note}{fd_note}{md_note}{ed_note}{ed_skip}{cs_note}{pc_note}'
                         f'{"<br>🌡 Paused " + ns._fmt_elapsed(cool_wait[0]) + " to let the laptop cool" if cool_wait[0] >= 1 else ""}'
                         f'{halt_note}{tags_note}</p>')
            if use_i2i and init_img is not None and imgs:
                width, height = i2i_size or imgs[0].size   # img2img keeps the input's size
            i2i = bool(use_i2i and init_img is not None)
            src = (getattr(init_img, "info", None) or {}).get("saved_path") if i2i else None
            from backend.sampling import ran_as
            saved = ns._save_outputs(imgs, dict(
                mode="img2img" if i2i else "txt2img",
                prompt=prompt, negative_prompt=neg_prompt,
                steps=steps, cfg_scale=cfg, seeds=seeds, scheduler=ran_as(scheduler),
                width=width, height=height,
                clip_skip=ex["clip_skip"] if ex["clip_skip"] > 1 else None,
                **({"var_seeds": var_seeds, "var_strength": ex["var_strength"]} if var_seeds else {}),
                **({"hires": {"scale": ex["hires_scale"], "denoise": ex["hires_denoise"],
                              "steps": ex["hires_steps"], "upscaler": ex["hires_upscaler"]}}
                   if hires_note else {}),
                **({"face_detail": {"denoise": ex["fd_denoise"], "detector": ex["fd_mode"],
                                    "prompt": ex["fd_prompt"]}} if fd_note else {}),
                **({"hand_detail": {"denoise": ex["hd_denoise"]}} if hd_note else {}),
                **({"max_detail": {"scale": 2, "method": "Real-ESRGAN (ONNX)"}} if md_note else {}),
                **({"colour": {"strength": ex["cs"], "method": ns._colour.METHOD}} if cs_note else {}),
                **({"polish": {"recipe": polish_name, "auto": True, **({"best": True} if ex["polish"] == _polish.AUTO_BEST else {})}} if polish_name else {}),          # round 50: the recipe that actually ran (Auto only)
                **({pc_key: pc_rec} if pc_ctl else {}),
                **({"eye_detail": {"denoise": ex["ed_denoise"], **({"style": "natural"} if _eye_style_now() == "natural" else {})}} if ed_note else {}),
                **({"strength": strength, "source_image": Path(src).name if src else None} if i2i else {}),
                **({"prompt_template": template["prompt"],
                    "negative_template": template["negative"] or None} if template else {}),
                **ns._booster_record(ns.sd, ex),
            ), pipe=ns.sd)
            if saved:
                info_html += (f'<p style="color:#a5a3ad;font-size:13px;margin:2px 0;">'
                              f'Saved: {", ".join(p.name for p in saved)}</p>')
            try:
                import torch as _t
                if "cuda" in str(ns.sd.device) and _t.cuda.is_available():
                    dev = _t.device(ns.sd.device)
                    total_gb = _t.cuda.get_device_properties(dev).total_memory / 2**30
                    alloc_gb = _t.cuda.memory_allocated(dev) / 2**30
                    peak_gb  = _t.cuda.max_memory_reserved(dev) / 2**30
                    info_html += (
                        f'<p style="color:#a5a3ad;font-size:13px;margin:2px 0;">'
                        f'VRAM: {alloc_gb:.1f} GB held by the model · peak {peak_gb:.1f} of '
                        f'{total_gb:.1f} GB during this run</p>'
                    )
            except Exception as e:
                print(f"[VRAM] could not read memory stats: {e}")
            try:
                from backend.sampling import power_hint_html
                info_html += power_hint_html()         # a hint only (cool mode on + slow steps): Settings → Power profile
            except Exception as e:
                print(f"[Power] hint failed: {e}")
            return imgs or [], info_html, imgs or []

        except ns._GenerationAborted:
            return [], '<p style="color:#fab387;">⏹ Generation stopped.</p>', []
        except Exception as e:
            err = str(e)
            if "out of memory" in err.lower():
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return [], '<p style="color:#f38ba8;font-size:13px;">❌ GPU Out of Memory! Try lowering resolution or batch size.</p>', []
            return [], f'<p style="color:#f38ba8;font-size:13px;">❌ Generation failed: {err}</p>', []
        finally:
            # The abort flag is deliberately NOT cleared here: the outfit batch and the X/Y grid check it
            # after every image, and a Stop that landed in a post pass (hires / hand / face — minutes on
            # SDXL) used to disappear with the image's `finally`, so the batch carried on. Every top-level
            # run clears it when it starts.
            ns.sd.boosters = {}      # the Bridge / Inpaint buttons must not inherit this run's PAG / FreeU

    # ── Auto-Loop generator (yields after each batch) ────────────────────────
    def do_autoloop(
        model_path, vae_path, lora1, w1, lora2, w2, lora3, w3, auto_quality,
        prompt, neg_prompt, scheduler, steps, cfg, width, height, batch,
        seed_input, init_img, strength, use_i2i, max_batches, delay,
        clip_skip=1, var_seed=-1, var_strength=0, hires_on=False, hires_scale=1.5,
        hires_denoise=0.45, hires_steps=15, hires_upscaler="Lanczos",
        fd_on=False, fd_denoise=0.4, fd_mode="auto", fd_prompt="",
        pag_scale=0.0, freeu=False, cfg_rescale=0.0, hd_on=False, hd_denoise=0.35, ed_on=False, ed_denoise=0.4, md_on=False, cs=1.0, pc_on=False, pc_pose="", pc_strength=0.8, pc_model="", pc_legs=False, pc_type=ns._pose.TYPE_POSE, polish="(off)",
    ):
        extra = ns._clean_extra(dict(clip_skip=clip_skip, var_seed=var_seed, var_strength=var_strength,
                                  hires_on=hires_on, hires_scale=hires_scale, hires_denoise=hires_denoise,
                                  hires_steps=hires_steps, hires_upscaler=hires_upscaler, fd_on=fd_on,
                                  fd_denoise=fd_denoise, fd_mode=fd_mode, fd_prompt=fd_prompt,
                                  pag_scale=pag_scale, freeu=freeu, cfg_rescale=cfg_rescale,
                                  hd_on=hd_on, hd_denoise=hd_denoise, ed_on=ed_on, ed_denoise=ed_denoise, md_on=md_on, cs=cs, pc_on=pc_on, pc_pose=pc_pose, pc_strength=pc_strength, pc_model=pc_model, pc_legs=pc_legs, pc_type=pc_type, polish=polish))
        import random
        # Guard against double-start
        if ns._autoloop_active.is_set():
            busy = ('<p style="color:#f38ba8;">❌ Loop already running. '
                    'Stop it first before starting a new one.</p>')
            yield [], busy, busy, gr.update(), gr.update()
            return

        # a cleared number box arrives as None (float(None) used to escape with the flag still set)
        w1, w2, w3 = (ns._num(w, 0.8) for w in (w1, w2, w3))
        max_batches, delay = ns._num(max_batches, 0), ns._num(delay, 0)
        # Mark the loop active *before* loading so Stop Loop works during the load too
        ns._autoloop_active.set()
        ns._generation_abort.clear()
        loading = '<p style="color:#89dceb;">⏳ Loading the selected model…</p>'
        yield [], loading, loading, gr.update(), gr.update()
        try:
            ok, status = _ensure_model(model_path, vae_path)
            err = "" if not ok else _sync_loras([(lora1, w1), (lora2, w2), (lora3, w3)])
        except Exception as e:
            ok, status, err = True, None, html.escape(str(e) or type(e).__name__)
        if not ok or err or not ns._autoloop_active.is_set():
            ns._autoloop_active.clear()
            ns._generation_abort.clear()
            if not ok:
                msg = status if isinstance(status, str) else '<p style="color:#f38ba8;">❌ Model failed to load.</p>'
            elif err:
                msg = f'<p style="color:#f38ba8;">❌ LoRA problem: {err}</p>'
            else:
                msg = '<p style="color:#fab387;">⏹ Auto-Loop stopped before the first batch.</p>'
            yield [], msg, msg, gr.update(), gr.update()
            return
        max_batches = int(max_batches) if max_batches else 0
        delay = max(0, float(delay))
        batch_num = 0
        done = 0
        total_images = 0
        last_error = ""
        start_time = ns.time.time()

        try:
            while ns._autoloop_active.is_set():
                batch_num += 1
                if max_batches > 0 and batch_num > max_batches:
                    break

                # Random seed each batch
                seed = random.randint(0, 2**32 - 1)
                status = (
                    f'<p style="color:#89dceb;font-size:13px;">'
                    f'🔄 <b>Auto-Loop</b> — Batch {batch_num}'
                    f'{f"/{max_batches}" if max_batches > 0 else " (∞)"}'
                    f' | Total images: {total_images}'
                    f' | Running {ns._fmt_elapsed(ns.time.time() - start_time)}'
                    f' | Seed: {seed}</p>'
                )
                # Yield status before generation starts (keep the previous batch visible)
                yield gr.update(), status, status, gr.update(), gr.update()

                try:
                    imgs, info_html, _ = do_generate(
                        prompt, neg_prompt, scheduler, steps, cfg,
                        width, height, batch, seed,
                        init_img, strength, use_i2i, auto_quality=auto_quality, extra=extra,
                    )
                    total_images += len(imgs)
                    done += 1 if imgs else 0
                except ns._GenerationAborted:
                    break
                except Exception as exc:
                    last_error = f"Batch {batch_num} failed: {exc}"
                    break
                if not imgs and ns._autoloop_active.is_set():
                    if ns._generation_abort.is_set():      # the Stop button (not Stop Loop) ended this batch
                        break
                    # do_generate reports failures (OOM, bad model…) as HTML, not exceptions
                    last_error = f"Batch {batch_num} produced no images."
                    yield [], info_html, info_html, gr.update(), gr.update()
                    break

                if not ns._autoloop_active.is_set():
                    break

                done_status = (
                    f'<p style="color:#a6e3a1;font-size:13px;">'
                    f'🔄 <b>Auto-Loop</b> — Batch {batch_num}'
                    f'{f"/{max_batches}" if max_batches > 0 else " (∞)"}'
                    f' done | Total images: {total_images}'
                    f' | Running {ns._fmt_elapsed(ns.time.time() - start_time)}'
                    f'</p>{info_html}'
                )
                yield imgs, done_status, done_status, imgs, list(getattr(ns.sd, "last_seeds", []) or [])

                # Delay between batches (check abort every 0.5s)
                if ns._autoloop_active.is_set() and delay > 0:
                    wait_end = ns.time.time() + delay
                    while ns.time.time() < wait_end and ns._autoloop_active.is_set():
                        ns.time.sleep(0.5)

        finally:
            ns._autoloop_active.clear()
            ns._generation_abort.clear()

        elapsed = ns._fmt_elapsed(ns.time.time() - start_time)
        if last_error:
            final_html = (
                f'<p style="color:#f38ba8;font-size:13px;">❌ <b>Auto-Loop stopped</b> — {last_error} '
                f'({total_images} images saved in {elapsed})</p>'
            )
        else:
            final_html = (
                f'<p style="color:#cba6f7;font-size:13px;">'
                f'✅ <b>Auto-Loop finished</b> — {done} batch(es), '
                f'{total_images} images in {elapsed} (saved to outputs/)</p>'
            )
        # Keep the gallery showing the last batch instead of blanking it
        yield gr.update(), gr.update(), final_html, gr.update(), gr.update()

    def do_stop_loop():
        ns._autoloop_active.clear()
        ns._generation_abort.set()
        return '<p style="color:#fab387;">⏹ Stopping auto-loop (aborting current batch)…</p>'

    def do_refresh(model_val=None):
        lora_choices = ns._lora_choices(model_val)
        return (
            gr.update(choices=ns._refresh_checkpoints()),
            gr.update(choices=lora_choices),
            gr.update(choices=lora_choices),
            gr.update(choices=lora_choices),
            gr.update(choices=["none"] + ns.list_vaes()),
        )

    load_model_btn.click(
        lambda m: f'<p style="color:#ff9a6b;">⏳ {_load_desc(m)}</p>' if m else gr.update(),
        [model_dd], [model_status], queue=False,
    ).then(do_load_model, [model_dd, vae_dd], [model_status, user_preset_dd])
    _lora_out = [lora_status, active_loras_html]

    def _apply_slot(slot):
        @ns.gpu_job
        def _fn(model_path, vae_path, lora_path, weight, progress=gr.Progress()):
            ok, status = _ensure_model(model_path, vae_path, progress)
            if not ok:
                return (status if isinstance(status, str) else ""), _active_loras_html()
            return do_apply_lora(lora_path, weight, slot=slot)
        return _fn
    for _slot, (_btn, _dd, _w) in enumerate(((apply_lora_btn, lora_dd, lora_weight),
                                             (apply_lora_btn2, lora_dd2, lora_weight2),
                                             (apply_lora_btn3, lora_dd3, lora_weight3))):
        _btn.click(_apply_slot(_slot), [model_dd, vae_dd, _dd, _w], _lora_out)
    # Removing a slot also clears its dropdown — otherwise the next Generate
    # (which syncs LoRAs to the dropdowns) would silently re-apply it.
    remove_lora1_btn.click(ns.gpu_job(lambda: (*do_remove_lora(0), "none")), [], _lora_out + [lora_dd])
    remove_lora2_btn.click(ns.gpu_job(lambda: (*do_remove_lora(1), "none")), [], _lora_out + [lora_dd2])
    remove_lora3_btn.click(ns.gpu_job(lambda: (*do_remove_lora(2), "none")), [], _lora_out + [lora_dd3])
    remove_lora_btn.click(ns.gpu_job(lambda: (*do_remove_loras(), "none", "none", "none")), [],
                          _lora_out + [lora_dd, lora_dd2, lora_dd3])

    # ── Compatibility check ────────────────────────────────────────────────
    _COMPAT_LABEL = {
        "sd15": "SD 1.5", "sd2": "SD 2.x", "sdxl": "SDXL",
        "pony": "Pony (SDXL)", "illustrious": "Illustrious (SDXL)",
        "flux": "FLUX", "unknown": "?",
    }
    # All SDXL-family types are cross-compatible for LoRAs
    _SDXL_FAMILY = {"sdxl", "pony", "illustrious"}
    _COMPAT_NOTE = {
        ("sd15", "sdxl"): "❌ SD 1.5 model + SDXL LoRA — will likely crash or produce garbage.",
        ("sdxl", "sd15"): "❌ SDXL model + SD 1.5 LoRA — will likely crash or produce garbage.",
        ("sd15", "sd2"):  "❌ SD 1.5 model + SD 2.x LoRA — incompatible architectures.",
        ("sd2",  "sd15"): "❌ SD 2.x model + SD 1.5 LoRA — incompatible architectures.",
        ("sd15", "flux"): "❌ SD 1.5 model + FLUX LoRA — not compatible.",
        ("sdxl", "flux"): "❌ SDXL model + FLUX LoRA — not compatible.",
        ("flux", "sd15"): "❌ FLUX model + SD 1.5 LoRA — not compatible.",
        ("flux", "sdxl"): "❌ FLUX model + SDXL LoRA — not compatible.",
    }

    def do_check_compat(model_val, *lora_vals):
        """One line per LoRA slot that has something in it; problems first."""
        lines = [_compat_line(model_val, lv, i + 1) for i, lv in enumerate(lora_vals)]
        lines = [l for l in lines if l]
        lines.sort(key=lambda l: "✅" in l)
        return "".join(lines)

    def _compat_line(model_val, lora_val, slot):
        if not lora_val or lora_val == "none" or not model_val:
            return ""
        slot_txt = f"Slot {slot} ({Path(str(lora_val)).stem}): "
        mb = ns._infer_base(model_val)
        lb = ns._infer_base(lora_val)
        # Normalize SDXL family for compat checking
        mb_norm = "sdxl" if mb in _SDXL_FAMILY else mb
        lb_norm = "sdxl" if lb in _SDXL_FAMILY else lb
        key = (mb_norm, lb_norm)
        # same architecture, different lineage: loads fine, but identities / concepts drift
        # (Illustrious character LoRAs on Pony checkpoints gave the character another face and extra features)
        if {mb, lb} == {"pony", "illustrious"}:
            ml = _COMPAT_LABEL.get(mb, mb); ll = _COMPAT_LABEL.get(lb, lb)
            return (f'<p style="color:#f9e2af;margin:4px 0;">{slot_txt}⚠️ {ll} LoRA on a {ml} checkpoint: it '
                    f'loads and runs, but characters and concepts often come out wrong (different face, '
                    f'extra features). Prefer a {ml} version of this LoRA or a {ll} checkpoint.</p>')
        if key in _COMPAT_NOTE:
            return (
                f'<p style="color:#f38ba8;margin:4px 0;">{slot_txt}{_COMPAT_NOTE[key]}</p>'
            )
        if mb_norm == "unknown" or lb_norm == "unknown":
            ml = _COMPAT_LABEL.get(mb, mb); ll = _COMPAT_LABEL.get(lb, lb)
            return (
                f'<p style="color:#f9e2af;margin:4px 0;">{slot_txt}⚠️ Cannot verify compatibility '
                f'(model={ml}, LoRA={ll}) — check manually.</p>'
            )
        ml = _COMPAT_LABEL.get(mb, mb); ll = _COMPAT_LABEL.get(lb, lb)
        return f'<p style="color:#a6e3a1;margin:4px 0;">{slot_txt}✅ {ll} LoRA fits this {ml} model.</p>'

    _compat_in = [model_dd, lora_dd, lora_dd2, lora_dd3]
    for _c in _compat_in:
        _c.change(do_check_compat, _compat_in, [compat_html])

    # Pasted a Civitai / A1111 prompt with <lora:name:0.8> tags? Diffusers would just read
    # them as words — move them into free LoRA slots and take them out of the prompt.
    def on_prompt_lora_tags(prompt, d1, w1, d2, w2, d3, w3):
        found, clean = ns._loras_from_meta(prompt, None)
        if not found:
            return (gr.update(),) * 8
        local = {Path(n).stem.lower(): p for n, p in ns.list_loras()}
        slots = [[d1, w1], [d2, w2], [d3, w3]]
        placed, missing, no_room = [], [], []
        for name, w in found:
            path = local.get(name.lower().removesuffix(".safetensors"))
            if path is None:
                missing.append(name)
                continue
            w = min(1.5, max(0.1, w))
            same = next((s for s in slots if s[0] == path), None)
            free = same or next((s for s in slots if not s[0] or s[0] == "none"), None)
            if free is None:
                no_room.append(Path(path).stem)
                continue
            free[0], free[1] = path, w
            placed.append(f"{Path(path).stem} ×{w:g}")
        parts = []
        if placed:
            parts.append("🧬 Moved from the prompt into the LoRA slots: " + ", ".join(placed))
        if missing:
            parts.append("not found locally (tag removed): <b>"
                         + ", ".join(html.escape(m) for m in missing) + "</b>")
        if no_room:
            parts.append("no free slot for: " + ", ".join(no_room))
        note = ('<p style="color:#ff9a6b;font-size:13px;margin:4px 0;">'
                + " · ".join(parts) + "</p>")
        return (clean, *[v for s in slots for v in s], note)

    prompt_txt.input(
        on_prompt_lora_tags,
        [prompt_txt, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3],
        [prompt_txt, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, lora_status],
        queue=False,
    )

    # ── Model metadata info panels ─────────────────────────────────────────
    model_dd.change(ns.get_model_info, [model_dd], [ckpt_info_html])
    vae_dd.change(ns.get_model_info, [vae_dd], [vae_info_html])
    lora_dd.change(ns.get_model_info, [lora_dd], [lora_info1])
    lora_dd2.change(ns.get_model_info, [lora_dd2], [lora_info2])
    lora_dd3.change(ns.get_model_info, [lora_dd3], [lora_info3])

    # ── Trigger words / top training tags ─────────────────────────────────
    # (Trigger words now appear as clickable keyword chips — see on_keywords below.)

    # ── Token counter + tidy ──────────────────────────────────────────────
    def _tokenizer():
        return getattr(getattr(ns.sd, "pipe", None), "tokenizer", None)

    def _triggers_of(*loras):
        out = []
        for v in loras:
            kw = ns.lora_keywords(v) if v and v != "none" else None
            if kw:
                out += kw.triggers + kw.likely
        return out

    def on_prompt_tokens(pos, neg, l1=None, l2=None, l3=None):
        return ns.token_report_html(pos or "", neg or "", _tokenizer(), _triggers_of(l1, l2, l3))

    _tok_in = [prompt_txt, neg_prompt_txt, lora_dd, lora_dd2, lora_dd3]
    for _t in _tok_in:
        _t.change(on_prompt_tokens, _tok_in, [token_html], queue=False, trigger_mode="always_last")

    def do_tidy(pos, neg):
        new_pos, d1 = ns.tidy_prompt(pos or "")
        new_neg, d2 = ns.tidy_prompt(neg or "")
        merged = d1 + [f"(neg) {d}" for d in d2]
        note = ('<p style="font-size:13px;color:#a6e3a1;margin:2px 0;">🧹 Merged: '
                + html.escape("; ".join(merged)) + "</p>") if merged else \
            '<p style="font-size:13px;color:#a5a3ad;margin:2px 0;">🧹 No duplicate tags.</p>'
        return new_pos, new_neg, ns.token_report_html(new_pos, new_neg, _tokenizer()) + note
    tidy_btn.click(do_tidy, [prompt_txt, neg_prompt_txt], [prompt_txt, neg_prompt_txt, token_html],
                   queue=False)

    # ── Keyword chips (checkpoint + 3 LoRA slots) ─────────────────────────
    def on_keywords(model_val, l1, l2, l3):
        slots = [(lbl, v) for lbl, v in (("Model", model_val), ("S1", l1), ("S2", l2), ("S3", l3))
                 if v and v != "none"]
        try:
            samples, tags, note = ns.chips_for(slots)
        except Exception as e:
            print(f"[Keywords] {e}")
            samples, tags, note = [], [], ""
        has = bool(samples)
        return (gr.update(samples=samples or [["-"]], visible=has), tags, note,
                gr.update(visible=any(ns.lora_keywords(v) and (ns.lora_keywords(v).triggers or ns.lora_keywords(v).tags)
                                      for lbl, v in slots if lbl != "Model")))
    _kw_in = [model_dd, lora_dd, lora_dd2, lora_dd3]
    for _c in _kw_in:
        _c.change(on_keywords, _kw_in, [kw_ds, kw_tags_state, kw_note, kw_core_btn])

    def on_keyword_click(idx, tags, pos):
        if idx is None or not tags or not 0 <= idx < len(tags):
            return gr.update()
        tag, front = tags[idx]
        # trigger words / creator prompts go right after the quality tags (the first chunk
        # steers the image most); ordinary tags are merged in at the end
        return ns.insert_after_quality(pos or "", tag) if front else ns.merge_prompts(pos or "", tag)

    kw_ds.click(on_keyword_click, [kw_ds, kw_tags_state, prompt_txt], [prompt_txt])

    def do_core_tags(pos, l1, l2, l3):
        add = []
        for v in (l1, l2, l3):
            kw = ns.lora_keywords(v) if v and v != "none" else None
            if kw:
                add += kw.core()
        return ns.insert_after_quality(pos or "", ", ".join(add)) if add else gr.update()
    kw_core_btn.click(do_core_tags, [prompt_txt, lora_dd, lora_dd2, lora_dd3], [prompt_txt])

    # ── Fetch trigger words from Civitai (hash lookup, no re-download) ────
    def do_fetch_triggers(model_val, lora_val, progress=gr.Progress()):
        import config as _cfg
        from backend.model_manager import list_checkpoints, list_loras
        from backend.trigger_reader import batch_fetch_sidecars

        all_paths = [p for _, p in list_checkpoints()] + [p for _, p in list_loras()]
        if not all_paths:
            return '<p style="color:#f9e2af;">No local models found.</p>', ""

        progress(0, desc="Hashing files and querying Civitai…")
        results = batch_fetch_sidecars(
            all_paths,
            api_key=_cfg.CIVITAI_API_KEY or "",
            on_progress=lambda done, total, name: progress(
                done / total if total else 0,
                desc=f"[{done}/{total}] {name}",
            ),
        )
        ok  = sum(1 for v in results.values() if "✅" in v)
        nf  = sum(1 for v in results.values() if "not on Civitai" in v)
        err = sum(1 for v in results.values() if "❌" in v)
        status = (
            f'<p style="color:#a6e3a1;">✅ Fetched {ok} sidecar(s) | '
            f'⚠️ {nf} not on Civitai | ❌ {err} errors</p>'
        )
        return status, ""

    fetch_triggers_btn.click(
        do_fetch_triggers,
        [model_dd, lora_dd],
        [fetch_triggers_status, triggers_html],
    ).then(on_keywords, [model_dd, lora_dd, lora_dd2, lora_dd3],
           [kw_ds, kw_tags_state, kw_note, kw_core_btn])

    # ── Prompt presets ─────────────────────────────────────────────────────
    def do_replace_preset(preset_name):
        p = ns._PROMPT_PRESETS.get(preset_name, {})
        pos = p.get("pos", "")
        neg = p.get("neg", "")
        # Also apply recommended generation settings if the preset includes them
        out = [pos, neg]
        out.append(gr.update(value=p["steps"]) if "steps" in p else gr.update())
        out.append(gr.update(value=p["cfg"]) if "cfg" in p else gr.update())
        out.append(gr.update(value=p["width"]) if "width" in p else gr.update())
        out.append(gr.update(value=p["height"]) if "height" in p else gr.update())
        return out

    def do_append_preset(preset_name, cur_pos, cur_neg):
        p = ns._PROMPT_PRESETS.get(preset_name, {})
        add_pos = p.get("pos", "")
        add_neg = p.get("neg", "")
        # every tag once, at its strongest weight — presets that share tags don't stack them
        return ns.merge_prompts(cur_pos, add_pos), ns.merge_prompts(cur_neg, add_neg)

    preset_replace_btn.click(do_replace_preset, [preset_dd],
                             [prompt_txt, neg_prompt_txt, steps_sl, cfg_sl, width_sl, height_sl])
    preset_append_btn.click(do_append_preset,  [preset_dd, prompt_txt, neg_prompt_txt], [prompt_txt, neg_prompt_txt])

    # ── My Saved Prompts wiring ───────────────────────────────────────────
    def do_load_user_preset(name):
        if not name:
            return gr.update(), ""
        text = ns._load_user_preset(name)
        return gr.update(value=text) if text else gr.update(), ""

    def do_save_user_preset(name, prompt):
        status = ns._save_user_preset(name, prompt)
        new_choices = ns._list_user_presets()
        return gr.update(choices=new_choices, value=name), status

    def do_delete_user_preset(name):
        status = ns._delete_user_preset(name)
        new_choices = ns._list_user_presets()
        return gr.update(choices=new_choices, value=None), status

    user_load_btn.click(do_load_user_preset, [user_preset_dd], [prompt_txt, user_preset_status])
    user_save_btn.click(do_save_user_preset, [user_preset_name, prompt_txt], [user_preset_dd, user_preset_status])
    user_delete_btn.click(do_delete_user_preset, [user_preset_dd], [user_preset_dd, user_preset_status])

    # ── Settings save/load wiring ─────────────────────────────────────────
    _EXTRA_KEYS = ["clip_skip", "var_seed", "var_strength", "hires_on", "hires_scale", "hires_denoise", "hires_steps",
                   "hires_upscaler", "fd_on", "fd_denoise", "fd_mode", "fd_prompt", "pag_scale", "freeu", "cfg_rescale",
                   "hd_on", "hd_denoise", "ed_on", "ed_denoise", "md_on", "cs",
                   "pc_on", "pc_pose", "pc_strength", "pc_model", "pc_legs", "pc_type", "polish"]

    def do_save_settings(prompt, neg, sched, steps, cfg, w, h, batch, seed, name,
                         model, vae, l1, w1, l2, w2, l3, w3, auto_q, sel_img, imgs, *extras):
        target = sel_img if sel_img is not None else (imgs[0] if imgs else None)
        example = (getattr(target, "info", None) or {}).get("saved_path") if target is not None else None
        status = ns._save_generation_settings(prompt, neg, sched, steps, cfg, w, h, batch, seed, name,
                                           model=model, vae=vae, lora_slots=[(l1, w1), (l2, w2), (l3, w3)],
                                           auto_quality=auto_q, extra=dict(zip(_EXTRA_KEYS, extras)),
                                           example=example)
        if status.startswith("❌"):
            return gr.update(), status
        new_choices = ns._list_saved_settings()
        sname = ns._settings_name(name.strip() or "last_settings")   # the file's real name (Load looks it up)
        return gr.update(choices=new_choices, value=sname), status

    def do_load_settings(name):
        updates = ns._load_generation_settings(name)
        if not name:
            return updates + [gr.update()] * (1 + 6 + 2 + len(_EXTRA_KEYS)) + [""]
        model_upd, notes = gr.update(), []
        try:
            d = _json.loads((ns.SETTINGS_DIR / f"{ns._settings_name(name)}.json").read_text(encoding="utf-8"))
        except Exception:
            d = {}
        saved_model = d.get("model") or ""
        if saved_model:
            # match by file name: saved paths may come from another PC / folder
            want = Path(saved_model).name.lower()
            match = next((p for n, p in ns.list_checkpoints() if n.lower() == want), None)
            if match:
                model_upd = match
                notes.append(f"model <b>{Path(match).stem}</b>")
            else:
                notes.append(f'⚠ model <b>{Path(saved_model).stem}</b> not found locally')
        # LoRA slots + weights (format 2), else the names older files list (+ "lora_weights" if any)
        lora_ups = [gr.update()] * 6
        slots = d.get("lora_slots")
        if not isinstance(slots, list) and d.get("loras"):
            lw = d.get("lora_weights") if isinstance(d.get("lora_weights"), dict) else {}
            slots = [[n, next((v for k, v in lw.items() if Path(k).stem.lower() == Path(str(n)).stem.lower()), 0.8)]
                     for n in d["loras"] if isinstance(n, str)]
        if isinstance(slots, list):
            local = ns.list_loras()
            vals, missing = [], []
            for item in (slots + [["none", 0.8]] * 3)[:3]:
                n, w = (item + [0.8])[:2] if isinstance(item, list) and item else ("none", 0.8)
                if not n or n == "none":
                    vals += ["none", gr.update()]
                    continue
                want = Path(str(n)).stem.lower()
                path = next((pth for fn, pth in local if Path(fn).stem.lower() == want), None)
                if path:
                    vals += [path, min(1.5, max(0.1, float(ns._num(w, 0.8))))]
                else:
                    missing.append(Path(str(n)).stem); vals += ["none", gr.update()]
            lora_ups = vals
            used = [Path(str(v)).stem for v in vals[0::2] if isinstance(v, str) and v != "none"]
            if used:
                notes.append("LoRAs " + ", ".join(used))
            if missing:
                notes.append("⚠ LoRA not found: " + ", ".join(missing))
        vae_upd = gr.update()
        if d.get("vae"):
            vae_upd = "none" if d["vae"] == "none" else next(
                (pth for fn, pth in ns.list_vaes() if fn.lower() == str(d["vae"]).lower()), gr.update())
        aq_upd = bool(d["auto_quality"]) if isinstance(d.get("auto_quality"), bool) else gr.update()
        extra_ups = [gr.update()] * len(_EXTRA_KEYS)
        if isinstance(d.get("extra"), dict):
            ex = ns._clean_extra(d["extra"])
            extra_ups = [ex[k] for k in _EXTRA_KEYS]
            on = [lbl for k, lbl in (("hires_on", "hires fix"), ("fd_on", "face detail"), ("hd_on", "hand detail"),
                                        ("ed_on", "eye detail"), ("freeu", "FreeU")) if ex[k]]
            if ex["pag_scale"]:
                on.append(f"PAG {ex['pag_scale']:g}")
            if on:
                notes.append(", ".join(on))
        msg = f"✅ Loaded '{name}'" + (" · " + " · ".join(notes) if notes else "")
        return updates + [model_upd, *lora_ups, vae_upd, aq_upd, *extra_ups, msg]

    _settings_extra = [clip_skip_rb, var_seed_num, var_strength_sl, hires_cb, hires_scale_sl, hires_denoise_sl,
                       hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, fd_mode_rb, fd_prompt_txt,
                       pag_sl, freeu_cb, cfg_rescale_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb, cs_sl, pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd, polish_dd]
    settings_save_btn.click(
        do_save_settings,
        [prompt_txt, neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl,
         width_sl, height_sl, batch_sl, seed_num, settings_name_txt,
         model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, auto_quality_cb,
         selected_gallery_image, last_generated_images, *_settings_extra],
        [settings_dd, settings_status],
    )

    def on_settings_pick(name):
        """Thumbnail of the image a saved setting made (its "example_image" in outputs/)."""
        try:
            d = _json.loads((ns.SETTINGS_DIR / f"{ns._settings_name(name)}.json").read_text(encoding="utf-8")) if name else {}
        except Exception:
            d = {}
        ex = Path(str(d.get("example_image") or "")).name if isinstance(d, dict) else ""
        f = ns.OUTPUTS_DIR / ex if ex else None
        return gr.update(value=str(f), visible=True) if f and f.is_file() else gr.update(value=None, visible=False)

    settings_dd.change(on_settings_pick, [settings_dd], [settings_preview])

    def on_settings_card(name):
        """What the picked setting will do, in plain words (backend/settings_info.py): model, recipe, Polish, passes, wildcards, time."""
        from backend import settings_info as _SI
        sname = ns._settings_name(name) if name else ""
        d = _SI.read(ns.SETTINGS_DIR, sname)
        if not d:
            return ""
        meas = _SI.measured_seconds([ns.SETTINGS_DIR / "loop", ns.OUTPUTS_DIR / "loop"]).get(sname)
        return _SI.card_html(sname, d, [n for n, _ in ns.list_checkpoints()], [n for n, _ in ns.list_loras()], meas)

    settings_dd.change(on_settings_card, [settings_dd], [settings_card], api_name=False)
    settings_load_btn.click(
        do_load_settings,
        [settings_dd],
        [prompt_txt, neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl,
         width_sl, height_sl, batch_sl, seed_num, model_dd,
         lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, vae_dd, auto_quality_cb,
         *_settings_extra, settings_status],
    )

    # ── Quick tag chips ────────────────────────────────────────────────────
    def _make_tag_appender(tag: str):
        def _append(target: str, pos: str, neg: str):
            # merged, not appended: a tag already there keeps its place (and the stronger weight)
            if "Positive" in target:
                return ns.merge_prompts(pos, tag), neg
            return pos, ns.merge_prompts(neg, tag)
        return _append

    for _btn, _tag in _tag_btn_list:
        _btn.click(
            _make_tag_appender(_tag),
            [tag_target, prompt_txt, neg_prompt_txt],
            [prompt_txt, neg_prompt_txt],
        )

    # i2i enhancer tags always append to positive prompt
    def _i2i_append(tag, pos):
        return ns.merge_prompts(pos, tag)

    for _btn, _tag in _i2i_btn_list:
        _btn.click(
            lambda pos, t=_tag: _i2i_append(t, pos),
            [prompt_txt],
            [prompt_txt],
        )

    danbooru_meta_btn.click(
        lambda: ns.fetch_danbooru_tags_html(category_id=5, limit=50),
        [],
        [danbooru_tags_html],
    )
    danbooru_general_btn.click(
        lambda: ns.fetch_danbooru_tags_html(category_id=0, limit=60),
        [],
        [danbooru_tags_html],
    )

    def _norm_vae(v):
        return None if (not v or v == "none") else v

    def _effective_vae(model_path, vae_path):
        """(VAE to load, warning): a VAE of the other family (an SD 1.5 VAE with an SDXL checkpoint or the
        other way round) loads without an error but decodes garbage — the checkpoint's own VAE is used then.
        The dropdown keeps its value across model switches, so this happened silently."""
        from backend.model_manager import vae_family
        from backend.sd_pipeline import _is_sdxl
        vae = _norm_vae(vae_path)
        if not vae or not model_path:
            return vae, ""
        fam = vae_family(vae)
        want = "sdxl" if _is_sdxl(model_path) else "sd1"
        if fam and fam != want:
            return None, (f'<br><span style="color:#f9e2af;">⚠ {html.escape(Path(str(vae)).name)} is an '
                          f'{"SDXL" if fam == "sdxl" else "SD 1.5"} VAE and this is an '
                          f'{"SDXL" if want == "sdxl" else "SD 1.5"} checkpoint — using the checkpoint\'s own VAE '
                          f'(a mismatched VAE decodes garbage). Set VAE to none or pick a matching one.</span>')
        return vae, ""

    def _load_desc(model_path) -> str:
        """What's about to happen when this checkpoint loads (a HF repo not yet cached downloads first)."""
        gb = ns._hf_download_gb(model_path)
        if gb:
            return (f"Downloading {model_path} from Hugging Face (~{gb:g} GB, one time only) — "
                    f"progress shows in the launcher console window…")
        is_repo = not Path(str(model_path)).exists() and "/" in str(model_path)
        name = str(model_path) if is_repo else Path(str(model_path)).stem
        if ns._kernel_cache_note():
            return (f"Loading {name}… First run on this PC: the GPU is compiling its kernels once "
                    f"— the first image can take 10–15 minutes. Later ones take seconds.")
        return f"Loading {name}… (first load of a model takes 20–40 s)"

    def _ensure_model(model_path, vae_path, progress=None):
        """Load the checkpoint/VAE selected in the UI if it isn't the active one.
        Returns (ok, status_html_or_update)."""
        if not model_path:
            return False, '<p style="color:#f38ba8;">❌ Pick a checkpoint first.</p>'
        if (ns.sd.pipe is not None and ns.sd.current_model == model_path
                and _norm_vae(ns.sd._last_vae_path) == _effective_vae(model_path, vae_path)[0]):
            return True, gr.update()
        if progress is not None:
            progress(0, desc=_load_desc(model_path))
        status_html, _ = do_load_model(model_path, vae_path, _from_generate=True)
        return ns.sd.pipe is not None and ns.sd.current_model == model_path, status_html

    _ARCH_LABEL = {"sd1": "SD 1.5", "sd2": "SD 2.x", "sdxl": "SDXL / Pony / Illustrious"}

    def _lora_mismatch(lora_path) -> str:
        """Plain-English error if a LoRA can't work with the loaded model ('' if fine/unknown)."""
        from backend.model_manager import lora_arch
        arch = lora_arch(lora_path)
        if arch is None or ns.sd.pipe is None:
            return ""
        model_arch = "sdxl" if isinstance(ns.sd, ns.SDXLPipeline) else "sd1"
        if (arch == "sdxl") == (model_arch == "sdxl"):
            return ""
        return (f"<b>{Path(lora_path).stem}</b> is a {_ARCH_LABEL[arch]} LoRA, but the loaded model "
                f"<b>{Path(str(ns.sd.current_model)).stem}</b> is {_ARCH_LABEL[model_arch]}. "
                f"Pick a matching LoRA or checkpoint.")

    def _short_err(e) -> str:
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        return msg if len(msg) <= 240 else msg[:240] + "…"

    def _sync_loras(specs, progress=None):
        """Make the active LoRAs match the three slot dropdowns + weights, so choosing
        a LoRA (or moving its weight) takes effect without pressing Apply.
        Returns an error string, or "" when OK. One reload, only if something changed."""
        want = {i: (Path(p).name, p, float(w)) for i, (p, w) in enumerate(specs)
                if p and p != "none"}
        norm = lambda d: {k: (v[1], round(v[2], 3)) for k, v in d.items()}
        if norm(want) == norm(ns.sd._lora_adapters):
            return ""
        for slot, (_, path, _) in sorted(want.items()):
            bad = _lora_mismatch(path)
            if bad:
                return f"Slot {slot + 1}: {bad}"
        if progress is not None:
            progress(0, desc="Applying LoRAs…")
        if want and ns.sd._clean_unet_state is None:
            ns.sd._snapshot_clean_state()          # model is still LoRA-free here
        old = dict(ns.sd._lora_adapters)
        ns.sd._lora_adapters = want
        try:
            ns.sd._reload_all_loras()
            return ""
        except Exception as e:
            ns.sd._lora_adapters = old
            try:
                ns.sd._reload_all_loras()
            except Exception:
                pass
            return _short_err(e)

    def do_generate_ui(model_path, vae_path, lora1, w1, lora2, w2, lora3, w3,
                       auto_quality, prompt, neg_prompt, scheduler,
                       steps, cfg, width, height, batch, seed, init_img, strength, use_i2i,
                       clip_skip=1, var_seed=-1, var_strength=0, hires_on=False, hires_scale=1.5,
                       hires_denoise=0.45, hires_steps=15, hires_upscaler="Lanczos",
                       fd_on=False, fd_denoise=0.4, fd_mode="auto", fd_prompt="",
                       pag_scale=0.0, freeu=False, cfg_rescale=0.0, hd_on=False, hd_denoise=0.35, ed_on=False, ed_denoise=0.4, md_on=False, cs=1.0, pc_on=False, pc_pose="", pc_strength=0.8, pc_model="", pc_legs=False, pc_type=ns._pose.TYPE_POSE, polish="(off)",
                       progress=gr.Progress()):
        ns._generation_abort.clear()          # a new run starts; Stop from here on counts
        extra = ns._clean_extra(dict(clip_skip=clip_skip, var_seed=var_seed, var_strength=var_strength,
                                  hires_on=hires_on, hires_scale=hires_scale, hires_denoise=hires_denoise,
                                  hires_steps=hires_steps, hires_upscaler=hires_upscaler, fd_on=fd_on,
                                  fd_denoise=fd_denoise, fd_mode=fd_mode, fd_prompt=fd_prompt,
                                  pag_scale=pag_scale, freeu=freeu, cfg_rescale=cfg_rescale,
                                  hd_on=hd_on, hd_denoise=hd_denoise, ed_on=ed_on, ed_denoise=ed_denoise, md_on=md_on, cs=cs, pc_on=pc_on, pc_pose=pc_pose, pc_strength=pc_strength, pc_model=pc_model, pc_legs=pc_legs, pc_type=pc_type, polish=polish))
        w1, w2, w3 = (ns._num(w, 0.8) for w in (w1, w2, w3))
        ok, status = _ensure_model(model_path, vae_path, progress)
        if ns._generation_abort.is_set():
            return ([], '<p style="color:#fab387;">⏹ Stopped (the model is loaded and ready).</p>',
                    [], status, gr.update(), _active_loras_html())
        if not ok:
            return ([], status if isinstance(status, str) else "", [], status, gr.update(),
                    _active_loras_html())
        err = _sync_loras([(lora1, w1), (lora2, w2), (lora3, w3)], progress)
        if err:
            msg = f'<p style="color:#f38ba8;">❌ LoRA problem: {err}</p>'
            return [], msg, [], status, gr.update(), _active_loras_html()
        imgs, info_html, last = do_generate(
            prompt, neg_prompt, scheduler, steps, cfg, width, height, batch, seed,
            init_img, strength, use_i2i, auto_quality=auto_quality, extra=extra, progress=progress)
        steps, cfg, width, height, batch, seed, _, _ = ns._clean_gen_args(
            steps, cfg, width, height, batch, seed)
        ns._write_last_session(dict(
            model=model_path, vae=vae_path or "none", prompt=prompt, negative_prompt=neg_prompt,
            scheduler=scheduler, steps=steps, cfg_scale=cfg, width=width,
            height=height, batch_size=batch, seed=seed,
            auto_quality=bool(auto_quality),
            loras=[[lora1 or "none", float(w1)], [lora2 or "none", float(w2)], [lora3 or "none", float(w3)]],
            clip_skip=extra["clip_skip"], hires_on=extra["hires_on"], hires_scale=extra["hires_scale"],
            hires_denoise=extra["hires_denoise"], hires_steps=extra["hires_steps"],
            hires_upscaler=extra["hires_upscaler"], fd_on=extra["fd_on"], fd_denoise=extra["fd_denoise"],
            fd_mode=extra["fd_mode"], fd_prompt=extra["fd_prompt"],
            pag_scale=extra["pag_scale"], freeu=extra["freeu"], cfg_rescale=extra["cfg_rescale"],
            hd_on=extra["hd_on"], hd_denoise=extra["hd_denoise"],
            ed_on=extra["ed_on"], ed_denoise=extra["ed_denoise"], md_on=extra["md_on"], cs=extra["cs"],
            pc_on=extra["pc_on"], pc_pose=extra["pc_pose"], pc_strength=extra["pc_strength"], pc_model=extra["pc_model"], pc_legs=extra["pc_legs"], pc_type=extra["pc_type"], polish=extra["polish"],
        ))
        seeds = getattr(ns.sd, "last_seeds", None) or []
        return (imgs, info_html, last, status, (list(seeds) if imgs else gr.update()),
                _active_loras_html())

    _gen_inputs = [
        model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3,
        auto_quality_cb,
        prompt_txt, neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl,
        width_sl, height_sl, batch_sl, seed_num,
        init_image, strength_sl, use_i2i_cb,
        clip_skip_rb, var_seed_num, var_strength_sl, hires_cb, hires_scale_sl, hires_denoise_sl,
        hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, fd_mode_rb, fd_prompt_txt,
        pag_sl, freeu_cb, cfg_rescale_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb, cs_sl, pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd, polish_dd,
    ]
    gen_event = generate_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_generate_ui, _gen_inputs,
        [output_gallery, gen_info, last_generated_images, model_status, last_seed_state,
         active_loras_html],
    )
    # Stop only sets the abort flag (no cancels=): cancelling the task handed the GPU slot to the next
    # job while this one was still running. The job ends at its next step / phase check.
    stop_btn.click(do_stop, [], [gen_info])

    def do_xy_grid(model_path, vae_path, lora1, w1, lora2, w2, lora3, w3, auto_quality, prompt, neg_prompt,
                   scheduler, steps, cfg, width, height, batch, seed, init_img, strength, use_i2i,
                   clip_skip, var_seed, var_strength, hires_on, hires_scale, hires_denoise, hires_steps,
                   hires_upscaler, fd_on, fd_denoise, fd_mode, fd_prompt, pag_scale, freeu, cfg_rescale,
                   hd_on, hd_denoise, ed_on, ed_denoise, md_on, cs, pc_on, pc_pose, pc_strength, pc_model, pc_legs, pc_type, polish, x_axis, x_text, y_axis, y_text,
                   progress=gr.Progress()):
        import random
        ns._generation_abort.clear()
        w1, w2, w3 = (ns._num(w, 0.8) for w in (w1, w2, w3))     # cleared boxes arrive as None
        err_html = lambda m: ([], f'<p style="color:#f38ba8;">❌ {m}</p>', gr.update(), gr.update(), gr.update(),
                              gr.update())
        xs, e1 = ns._xy_values(x_axis, x_text)
        ys, e2 = ns._xy_values(y_axis, y_text)
        if e1 or e2 or x_axis in (None, "none"):
            return err_html(e1 or e2 or "Pick an X axis.")
        if len(xs) * len(ys) > 48:
            return err_html(f"{len(xs)} × {len(ys)} = {len(xs) * len(ys)} images — keep it at 48 or fewer.")
        for axis, vals in ((x_axis, xs), (y_axis, ys)):
            if axis == "Prompt S/R" and vals[0] not in (prompt or ""):
                return err_html(f"Prompt S/R: “{html.escape(vals[0])}” isn't in the prompt.")
            if axis == "Negative S/R" and vals[0] not in (neg_prompt or ""):
                return err_html(f"Negative S/R: “{html.escape(vals[0])}” isn't in the negative prompt.")
            if axis == "LoRA 1 weight" and (not lora1 or lora1 == "none"):
                return err_html("LoRA 1 weight: pick a LoRA in slot 1 first.")
            if axis == "Pose strength" and pc_type == ns._pose.TYPE_COMP and not ns._comp.has_current():
                return err_html("Pose strength: upload a picture in the 🧍 box first (Composition control uses its depth map).")
            if axis == "Pose strength" and pc_type != ns._pose.TYPE_COMP and not str(pc_pose or "").strip():
                return err_html("Pose strength: choose a pose in the 🧍 Pose control box first.")
            if axis == "Pose" and pc_type == ns._pose.TYPE_COMP:
                return err_html("The Pose axis compares skeleton poses — switch the 🧍 control type to Pose (skeleton) or use the strength axis.")
        ok, status = _ensure_model(model_path, vae_path, progress)
        if not ok:
            return [], (status if isinstance(status, str) else ""), status, gr.update(), gr.update(), gr.update()
        seed = int(ns._num(seed, -1))
        seed = random.randint(0, 2**32 - 1) if seed < 0 else seed
        base_extra = dict(clip_skip=clip_skip, var_seed=var_seed, var_strength=var_strength, hires_on=hires_on,
                          hires_scale=hires_scale, hires_denoise=hires_denoise, hires_steps=hires_steps,
                          hires_upscaler=hires_upscaler, fd_on=fd_on, fd_denoise=fd_denoise, fd_mode=fd_mode,
                          fd_prompt=fd_prompt, pag_scale=pag_scale, freeu=freeu, cfg_rescale=cfg_rescale,
                          hd_on=hd_on, hd_denoise=hd_denoise, ed_on=ed_on, ed_denoise=ed_denoise, md_on=md_on, cs=cs, pc_on=pc_on, pc_pose=pc_pose, pc_strength=pc_strength, pc_model=pc_model, pc_legs=pc_legs, pc_type=pc_type, polish=polish)
        cells, t0, lora_w_now, model_now = [], ns.time.time(), None, model_path
        cell_seeds = []
        total = len(xs) * len(ys)
        try:
            for yi, yv in enumerate(ys):
                for xi, xv in enumerate(xs):
                    if ns._generation_abort.is_set():
                        raise ns._GenerationAborted()
                    p = dict(prompt=prompt or "", neg=neg_prompt or "", scheduler=scheduler, steps=steps, cfg=cfg, seed=seed,
                             extra=dict(base_extra), lw=w1, model=model_path)
                    for axis, v, vals in ((x_axis, xv, xs), (y_axis, yv, ys)):
                        if axis == "CFG": p["cfg"] = v
                        elif axis == "Steps": p["steps"] = v
                        elif axis == "Sampler": p["scheduler"] = v
                        elif axis == "Seed": p["seed"] = v
                        elif axis == "LoRA 1 weight": p["lw"] = v
                        elif axis == "CLIP skip": p["extra"]["clip_skip"] = v
                        elif axis == "Hires denoise": p["extra"].update(hires_on=True, hires_denoise=v, polish="(off)")
                        elif axis == "Face denoise": p["extra"].update(fd_on=True, fd_denoise=v, polish="(off)")
                        elif axis == "Hand denoise": p["extra"].update(hd_on=True, hd_denoise=v, polish="(off)")
                        elif axis == "Eye denoise": p["extra"].update(ed_on=True, ed_denoise=v, polish="(off)")
                        elif axis == "PAG scale": p["extra"]["pag_scale"] = v
                        elif axis == "CFG rescale": p["extra"]["cfg_rescale"] = v
                        elif axis == "Colour strength": p["extra"]["cs"] = v
                        elif axis == "Pose strength": p["extra"].update(pc_on=True, pc_strength=v)
                        elif axis == "Pose": p["extra"].update(pc_on=False) if v == "none" else p["extra"].update(pc_on=True, pc_pose=v)
                        elif axis == "Prompt S/R": p["prompt"] = ns._sr_replace(p["prompt"], vals[0], v)
                        elif axis == "Negative S/R": p["neg"] = ns._sr_replace(p["neg"], vals[0], v)
                        elif axis == "Checkpoint": p["model"] = v
                    if p["model"] != model_now:           # Checkpoint axis: switch models
                        progress((len(cells)) / total, desc=f"Loading {Path(str(p['model'])).stem}…")
                        ok_m, st_m = _ensure_model(p["model"], vae_path, progress)
                        if not ok_m:
                            return err_html(f"Could not load {html.escape(Path(str(p['model'])).stem)}")
                        model_now, lora_w_now = p["model"], None
                    if p["lw"] != lora_w_now:
                        err = _sync_loras([(lora1, p["lw"]), (lora2, w2), (lora3, w3)], progress)
                        if err:
                            return err_html(f"LoRA problem: {err}")
                        lora_w_now = p["lw"]
                    n = len(cells) + 1
                    progress((n - 1) / total, desc=f"Grid {n}/{total}")
                    imgs, info, _ = do_generate(p["prompt"], p["neg"], p["scheduler"], p["steps"], p["cfg"],
                                                width, height, 1, p["seed"], init_img, strength, use_i2i,
                                                auto_quality=auto_quality, extra=p["extra"])
                    if not imgs:
                        return [], info, gr.update(), gr.update(), gr.update(), gr.update()
                    cells.append(imgs[0])
                    cell_seeds.append((getattr(ns.sd, "last_seeds", None) or [p["seed"]])[0])
        except ns._GenerationAborted:
            if not cells:
                return ([], '<p style="color:#fab387;">⏹ Grid stopped.</p>', gr.update(), gr.update(), gr.update(),
                        gr.update())
        finally:
            if lora_w_now is not None and lora_w_now != w1:
                _sync_loras([(lora1, w1), (lora2, w2), (lora3, w3)])
        fmt = lambda a, v: "" if a in (None, "none") else Path(str(v)).stem[:24] if a == "Checkpoint" else str(v).replace("★ ", "") if a == "Pose" else \
            f"{a} {v:g}" if isinstance(v, float) else f"{v}" if a in ("Sampler", "Prompt S/R", "Pose") else \
            f"neg: {v}" if a == "Negative S/R" else f"{a} {v}"
        sr_lab = lambda a, v, vals: (("neg: " if a == "Negative S/R" else "") + f"without {vals[0]}"[:40]) if a in ns._XY_SR and v == "" else fmt(a, v)
        xl = [sr_lab(x_axis, v, xs) for v in xs]
        yl = [sr_lab(y_axis, v, ys) for v in ys]
        cols = len(xs)
        n_real = len(cells)
        while len(cells) % cols:                  # stopped mid-row: pad with blanks (for the grid picture only)
            from PIL import Image as _I
            cells.append(_I.new("RGB", cells[0].size, (30, 30, 46)))
        # (a varied seed / checkpoint is in the axis labels — the base value would be wrong here)
        axes_used = {x_axis, y_axis}
        title = " · ".join([*([f"seed {seed}"] if "Seed" not in axes_used else []),
                            *([Path(str(ns.sd.current_model)).stem] if "Checkpoint" not in axes_used else []),
                            f"X: {x_axis}"]) + (f" · Y: {y_axis}" if y_axis not in (None, "none") else "")
        grid = ns._xy_grid(cells, xl, yl[: len(cells) // cols], title)
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("parameters", f"{prompt}\nNegative prompt: {neg_prompt}\nX/Y grid: {title}; "
                      f"X values: {', '.join(xl)}" + (f"; Y values: {', '.join(yl)}" if any(yl) else ""))
        gpath = ns._unique_output(f"grid_{int(ns.time.time())}")
        grid.save(gpath, pnginfo=info)
        grid.info["saved_path"] = str(gpath)
        msg = (f'<p style="color:#a6e3a1;font-size:13px;">📊 Grid of {n_real} images in '
               f'{ns._fmt_elapsed(ns.time.time() - t0)} — saved as {gpath.name} (each cell is saved too)'
               + (" — ⏹ stopped early" if ns._generation_abort.is_set() else "") + '.</p>')
        # the gallery shows the grid first, then the cells: keep the image list and seeds aligned with it
        # (Send to img2img / Show in folder / Last seed used the previous run's list before)
        shown = [grid] + cells[:n_real]
        return (shown, msg, status, _active_loras_html(), shown,
                [cell_seeds[0] if cell_seeds else seed] + cell_seeds)

    from backend.ui_inpaint import build_handlers as _build_inpaint_handlers      # the 🖌 / 🦋 / 🖐 handlers live in backend/ui_inpaint.py (round 16)
    do_inpaint_ui, do_swap_ui, do_hand_redraw_ui = _build_inpaint_handlers(ns)

    inp_hand_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_hand_redraw_ui,
        [model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, prompt_txt,
         neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl, seed_num, clip_skip_rb, inp_editor, inp_hand_tries],
        [output_gallery, gen_info, model_status, last_generated_images, last_seed_state],
    )

    inp_swap_event = inp_swap_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_swap_ui,
        [model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, prompt_txt,
         neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl, seed_num, clip_skip_rb, inp_editor, inp_pad_sl, inp_swap_txt],
        [output_gallery, gen_info, model_status, last_generated_images, last_seed_state],
    )

    inp_event = inp_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_inpaint_ui,
        [model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3, prompt_txt,
         neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl, seed_num, clip_skip_rb, inp_editor, inp_denoise_sl,
         inp_pad_sl],
        [output_gallery, gen_info, model_status, last_generated_images, last_seed_state],
    )

    xy_event = xy_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_xy_grid, _gen_inputs + [xy_x_axis, xy_x_vals, xy_y_axis, xy_y_vals],
        [output_gallery, gen_info, model_status, active_loras_html, last_generated_images, last_seed_state],
    )
    # Recreate a dropped image: the same run as Generate, with img2img switched off
    rec_event = recreate_btn.click(
        lambda: (False, None, 0), None, [use_i2i_cb, selected_gallery_image, selected_idx_state],
    ).then(
        do_generate_ui, _gen_inputs,
        [output_gallery, gen_info, last_generated_images, model_status, last_seed_state,
         active_loras_html],
    )

    # ── Seed / size helpers ──────────────────────────────────────────────
    seed_random_btn.click(lambda: -1, None, seed_num)
    def do_reuse_seed(seeds, idx):
        """Seed of the gallery image you clicked (the first one if none was clicked)."""
        if not seeds:
            return gr.update(), '<p style="color:#f5c6a0;font-size:13px;">Generate something first.</p>'
        i = idx if isinstance(idx, int) and 0 <= idx < len(seeds) else 0
        return seeds[i], (f'<p style="color:#a6e3a1;font-size:13px;">♻️ Seed {seeds[i]} '
                          f'(image {i + 1} of {len(seeds)}) — the first image of your next run will match it.</p>')
    seed_reuse_btn.click(do_reuse_seed, [last_seed_state, selected_idx_state], [seed_num, gal_status])

    def do_more_like(seeds, idx, cur_strength):
        """Same seed + a random variation seed: the next run keeps the picked image's
        composition and changes details (raise Variation strength for bigger changes)."""
        if not seeds:
            return (gr.update(),) * 4 + ('<p style="color:#f5c6a0;font-size:13px;">Generate something first.</p>',)
        i = idx if isinstance(idx, int) and 0 <= idx < len(seeds) else 0
        st = cur_strength if cur_strength and 0 < float(cur_strength) <= 0.5 else 0.1
        return (seeds[i], -1, st, False,
                f'<p style="color:#a6e3a1;font-size:13px;">🔀 Seed {seeds[i]} + variation strength {st:g} — '
                f'press Generate (a batch gives several variations at once).</p>')
    gal_more_btn.click(do_more_like, [last_seed_state, selected_idx_state, var_strength_sl],
                       [seed_num, var_seed_num, var_strength_sl, use_i2i_cb, gal_status])
    swap_size_btn.click(lambda w, h: (h, w), [width_sl, height_sl], [width_sl, height_sl])

    def on_size_preset(label):
        wh = ns._parse_size_preset(label)
        return (wh[0], wh[1]) if wh else (gr.update(), gr.update())
    size_preset_dd.change(on_size_preset, [size_preset_dd], [width_sl, height_sl])

    # ✨ Polish: the detail passes' controls take the recipe for the picture's framing (backend/polish.py)
    _polish_outs = [hires_cb, hires_scale_sl, hires_denoise_sl, hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, hd_cb,
                    hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb]
    _polish_keys = ["hires_on", "hires_scale", "hires_denoise", "hires_steps", "hires_upscaler", "fd_on", "fd_denoise",
                    "hd_on", "hd_denoise", "ed_on", "ed_denoise", "md_on"]

    def on_polish(choice, prompt, pose_on=False):
        from backend import polish as _pl
        from backend import wildcards as _wc_n
        if _pl.is_auto(choice) and _wc_n.is_dynamic(prompt or ""):
            # round 50: a dynamic prompt has no framing yet — every picture gets the recipe of its own resolved prompt when it is made; the controls stay as they are
            return [gr.update()] * len(_polish_outs) + ['<p style="color:#a6e3a1;font-size:13px;">✨ Auto: each picture gets the recipe for its own prompt (framing tags, a gesture pose, 🧍 pose control) when it is made — the recipe that ran is named under the picture and in its record.</p>']
        name = _pl.auto_pick(choice, prompt, pose=pose_on) if _pl.is_auto(choice) else choice
        r = _pl.recipe(name)
        if not r:
            return [gr.update()] * len(_polish_outs) + [""]
        again = " Auto picks again for every picture when it is made." if _pl.is_auto(choice) else ""
        return ([gr.update(value=r[k]) if k in r else gr.update() for k in _polish_keys]
                + [f'<p style="color:#a6e3a1;font-size:13px;">✨ {html.escape(name)}: {html.escape(_pl.summary(name))} '
                   f'— about {_pl.time_factor(name):g}× the time of the plain picture.{again}</p>'])
    _polish_evt = polish_dd.input(on_polish, [polish_dd, prompt_txt], _polish_outs + [polish_note])

    # round 36: with 🧍 pose control on, Auto also takes the '— hands' recipe (cowboy / full body). on_polish's inputs are API (unchanged), so this is a second, API-less listener that sees the checkbox:
    # it runs right after on_polish (a Polish choice) and when the user ticks or clears the checkbox (not a programmatic change: Send to Generate must not be overwritten) while the dropdown says Auto; every other choice is left as it is
    def on_polish_pose(choice, prompt, pose_on, ptype=None):
        if not _polish.is_auto(choice):
            return [gr.update()] * (len(_polish_outs) + 1)
        return on_polish(choice, prompt, bool(pose_on) and ns._pose.clean_type(ptype) == ns._pose.TYPE_POSE)       # round 37: only the skeleton mode (Composition was not measured with the hand pass)
    _polish_evt.then(on_polish_pose, [polish_dd, prompt_txt, pc_cb, pc_type_rd], _polish_outs + [polish_note], api_name=False)
    pc_cb.input(on_polish_pose, [polish_dd, prompt_txt, pc_cb, pc_type_rd], _polish_outs + [polish_note], api_name=False)
    pc_type_rd.input(on_polish_pose, [polish_dd, prompt_txt, pc_cb, pc_type_rd], _polish_outs + [polish_note], api_name=False)

    # ⚡ Use the measured recipe: Sampler / Steps / CFG / PAG for the checkpoint's family, only where a recipe was measured (backend/recipes.py); nothing else is touched
    def on_measured_recipe(model_path):
        from backend import recipes as _rc
        family = None
        try:
            if model_path and str(model_path) not in ("None", ""):
                from backend.sd_pipeline import _model_family
                family = _model_family(str(model_path))
        except Exception:
            family = None
        if not family and getattr(ns.sd, "pipe", None) is not None:
            family = getattr(ns.sd, "model_family", None)
        keep = [gr.update()] * 4
        if not family:
            return keep + ['<p style="color:#f9e2af;font-size:13px;">⚡ No checkpoint is selected or loaded, so there is no family to look up; current settings kept.</p>']
        r = _rc.recipe_for(family)
        if r is None:
            return keep + [f'<p style="color:#f9e2af;font-size:13px;">⚡ No measured recipe for {html.escape(_rc.family_label(family))} yet; current settings kept.</p>']
        from backend import prompt_syntax as _ps
        weights = ("" if _ps.EMPHASIS.get("mode") != "compel" else
                   ' <span style="color:#f9e2af;">⚠ Settings → Prompt weights is “Compel”; the recipe was measured with A1111 weights.</span>')
        return ([gr.update(value=r["scheduler"]), gr.update(value=r["steps"]), gr.update(value=r["cfg"]), gr.update(value=r["pag"])]
                + [f'<p style="color:#a6e3a1;font-size:13px;">⚡ {html.escape(_rc.family_label(family))}: {html.escape(_rc.summary(r))} — {html.escape(r["basis"])}. '
                   f'Prompt, size, LoRAs and seed untouched.{weights}</p>'])
    recipe_btn.click(on_measured_recipe, [model_dd], [scheduler_dd, steps_sl, cfg_sl, pag_sl, recipe_note])

    # ── Dropping an image into img2img brings back how it was made ───────────
    _restore_outputs = [prompt_txt, neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl, width_sl, height_sl,
                        batch_sl, seed_num, model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2,
                        lora_dd3, lora_weight3, strength_sl, use_i2i_cb, i2i_restore_html,
                        clip_skip_rb, var_seed_num, var_strength_sl, hires_cb, hires_scale_sl,
                        hires_denoise_sl, hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, fd_mode_rb,
                        fd_prompt_txt, pag_sl, freeu_cb, cfg_rescale_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb, cs_sl, pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd, polish_dd, recreate_btn]

    def on_i2i_drop(img, restore):
        keep = [gr.update()] * 18
        # the extras between the note and the Recreate button: derived, not counted by hand (a hand-kept 27 missed the Polish control of round 50,
        # so every drop of a picture without settings errored)
        tail = [gr.update()] * (len(_restore_outputs) - 21) + [gr.update(visible=False)]
        if img is None:
            return (*keep, gr.update(), "", *tail)
        if not restore:
            return (*keep, True, "", *tail)
        try:
            meta = ns.read_png_info(img)
        except Exception:
            meta = {}
        if not (meta.get("prompt") or meta.get("imagegen")):
            return (*keep, True, '<p style="font-size:13px;color:#a5a3ad;">No generation settings in this image '
                                  '— img2img mode is on; write a prompt for it.</p>', *tail)
        return _i2i_restore_outputs(ns._restore_plan(meta))

    def _i2i_restore_outputs(plan, source_note="", strength_value=None):
        """The _restore_outputs values for a restore plan (a dropped picture's own record, or a run manifest's record)."""
        u = lambda v: gr.update() if v is None else v
        lora_ups = [gr.update()] * 6
        if plan["loras"] is not None:
            slots = (plan["loras"] + [("none", None)] * 3)[:3]
            lora_ups = [v for path, w in slots for v in (path, gr.update() if w is None else w)]
        if plan["mode"] == "img2img":
            how = ("It was itself an img2img result, so to recreate it exactly you need its source image "
                   "(and strength " + str(plan.get("strength")) + "); ")
        elif plan["mode"] == "inpaint":      # a txt2img run isn't the inpainted picture (audit F-20)
            how = ("It is an inpaint result: recreating it needs its source image and the painted mask; ")
        else:
            how = ("<b>To recreate it exactly:</b> untick “Use img2img mode” and press Generate. "
                   "Keep it ticked to make variations of it (strength 0.3–0.5 keeps the composition); ")
        note = ('<p style="font-size:13px;color:#a6e3a1;margin:4px 0;">📋 Restored '
                + (source_note or ("exactly (NaviDiffusion record)" if plan["exact"] else "from its A1111-style parameters"))
                + ": " + ns._plan_summary(plan) + '</p><p style="font-size:13px;color:#a5a3ad;margin:2px 0;">'
                + how + "batch size was set to 1 so the seed matches.</p>")
        strength = gr.update()
        if strength_value is not None:
            strength = strength_value
        elif plan["mode"] not in ("img2img", "inpaint"):
            strength = gr.update()                      # keep the user's variation strength
        elif plan.get("strength") is not None:
            strength = min(1.0, max(0.1, float(plan["strength"])))
        return (u(plan["prompt"]), u(plan["negative_prompt"]), u(plan["scheduler"]), u(plan["steps"]),
                u(plan["cfg_scale"]), u(plan["width"]), u(plan["height"]), 1, u(plan["seed"]),
                u(plan["model"]), u(plan["vae"]), *lora_ups, strength, True, note,
                *ns._plan_extra_updates(plan), gr.update(visible=plan["mode"] not in ("img2img", "inpaint")))

    def on_i2i_manifest(img, name, restore):
        """A dropped picture with no parameters of its own, made by a run that lists its recipes in manifest files (Settings → Run
        manifest folders; backend/run_manifests.py): restore that run's txt2img settings, suggest what a 12 GB card should change,
        put img2img at 0.4 (close to it) and offer the save name for keeping it as a base. Everything unchanged when nothing matches."""
        none = [gr.update()] * (len(_restore_outputs) + 1)
        if img is None or not restore:
            return none
        hit = ns._manifest_hit(img, name)              # None for a picture with its own parameters (on_i2i_drop restored those)
        if not hit:
            return none
        rec = hit["record"]
        meta, adv = ns._manifest_advice(hit)
        plan = ns._restore_plan(meta)
        src = (f"from its run's manifest (<code>{html.escape(hit['run'].name)}</code>, {html.escape(hit['name'])}"
               + (", matched by its pixels" if hit["how"].startswith("pixels") else "")
               + (" — a different version of that scene" if "differs" in hit["how"] else "") + ")")
        outs = list(_i2i_restore_outputs(plan, source_note=src, strength_value=0.4))
        extra = ('<p style="font-size:13px;color:#cba6f7;margin:2px 0;">🧭 img2img is on at 0.4 (close to it: 0.2–0.3 closer, 0.5+ looser; Batch Size N = N variations). '
                 "🔁 Recreate runs its txt2img settings with its seed (another GPU and runtime: close, not identical). "
                 "💾 Save Settings under the name below keeps it as a base for txt2img and the Studio Loop.</p>"
                 + "".join(f'<p style="font-size:13px;color:#f9e2af;margin:2px 0;">⚠ {html.escape(a)}</p>' for a in adv))
        i_note = _restore_outputs.index(i2i_restore_html)
        outs[i_note] = outs[i_note] + extra
        scene = re.sub(r"[^\w\- ]+", " ", str(rec.get("scene") or hit["name"])).strip().replace("_", " ")[:50]
        return outs + [f"fork/{scene}" if scene else gr.update()]

    # the dropped file's own name lives only in the browser (Gradio's PIL value has lost it): the js runs before on_i2i_manifest
    # and hands it over as the second input (a js-only step does not trigger a following .then in Gradio)
    init_image.upload(on_i2i_drop, [init_image, restore_cb], _restore_outputs).then(
        on_i2i_manifest, [init_image, i2i_name_tb, restore_cb], _restore_outputs + [settings_name_txt], api_name=False,
        js="(im, name, r) => { let n = ''; if (im) { n = im.orig_name || ''; if (!n) { const s = String(im.path || ''); "
           "n = s.substring(Math.max(s.lastIndexOf('/'), s.lastIndexOf(String.fromCharCode(92))) + 1); } } return [im, n, r]; }")

    def on_model_pick(model_path, w, h):
        """Switching between SD 1.5 and SDXL-class models: move the size to that
        family's native resolution if the current one clearly belongs to the other."""
        from backend.sd_pipeline import _is_sdxl
        try:
            w, h = int(w), int(h)
            xl = _is_sdxl(model_path) if model_path else None
        except Exception:
            return gr.update(), gr.update()
        if xl and max(w, h) <= 768:
            return (832, 1216) if h > w else (1216, 832) if w > h else (1024, 1024)
        if xl is False and min(w, h) >= 1024:
            return (512, 768) if h > w else (768, 512) if w > h else (512, 512)
        return gr.update(), gr.update()
    model_dd.change(on_model_pick, [model_dd, width_sl, height_sl], [width_sl, height_sl])
    # Matching LoRAs first in all three slots (selected values are kept)
    model_dd.change(lambda m: (gr.update(choices=ns._lora_choices(m)),) * 3,
                    [model_dd], [lora_dd, lora_dd2, lora_dd3], queue=False)

    def do_open_outputs(sel=None, imgs=None):
        """Open Explorer with the selected (else first) image highlighted, or just the folder."""
        target = sel if sel is not None else (imgs[0] if imgs else None)
        saved = getattr(target, "info", {}).get("saved_path") if target is not None else None
        try:
            if saved and Path(saved).is_file():
                import subprocess
                subprocess.Popen(f'explorer /select,"{Path(saved)}"')
            else:
                os.startfile(str(ns.OUTPUTS_DIR))   # Windows Explorer
            return ""
        except Exception as e:
            return f'<p style="color:#f38ba8;font-size:13px;">Could not open folder: {e}<br>{ns.OUTPUTS_DIR}</p>'
    open_outputs_btn.click(do_open_outputs, [selected_gallery_image, last_generated_images], gal_status)

    # ── Gallery actions wiring ───────────────────────────────────────────
    def on_gallery_select(evt: gr.SelectData, imgs, seeds):
        i = evt.index if isinstance(evt.index, int) else 0
        img = imgs[i] if imgs and i < len(imgs) else None
        note = (f'<p style="color:#a5a3ad;font-size:13px;">Image {i + 1} selected — seed '
                f'<b>{seeds[i]}</b>. ♻️ Last seed reuses it; Send to… sends it.</p>'
                if seeds and i < len(seeds) else "")
        return img, i, note

    output_gallery.select(on_gallery_select, [last_generated_images, last_seed_state],
                          [selected_gallery_image, selected_idx_state, gal_status])

    def do_send_gal_to_i2i(sel, imgs):
        target = sel if sel is not None else (imgs[0] if imgs else None)
        if target is None:
            return (gr.update(), gr.update(),
                    '<p style="color:#f38ba8;font-size:13px;">⚠ No image available to send.</p>')
        return (target, True,
                '<p style="color:#a6e3a1;font-size:13px;">✅ Image sent to img2img — img2img mode is on '
                '(see the open Image-to-Image section). Adjust Denoise Strength, then Generate.</p>')

    gal_send_i2i_btn.click(
        do_send_gal_to_i2i,
        [selected_gallery_image, last_generated_images],
        [init_image, use_i2i_cb, gal_status],
    ).then(None, None, None, js=ns._OPEN_I2I_JS)

    # ── Auto-Loop wiring ─────────────────────────────────────────────────
    loop_event = loop_start_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_autoloop,
        [
            model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3,
            auto_quality_cb,
            prompt_txt, neg_prompt_txt, scheduler_dd, steps_sl, cfg_sl,
            width_sl, height_sl, batch_sl, seed_num,
            init_image, strength_sl, use_i2i_cb,
            loop_max_batches, loop_delay,
            clip_skip_rb, var_seed_num, var_strength_sl, hires_cb, hires_scale_sl, hires_denoise_sl,
            hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, fd_mode_rb, fd_prompt_txt,
            pag_sl, freeu_cb, cfg_rescale_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb, cs_sl, pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd, polish_dd,
        ],
        [output_gallery, gen_info, loop_status, last_generated_images, last_seed_state],
    )
    # no cancels=: a cancelled task gives its GPU slot away while its thread still runs
    loop_stop_btn.click(do_stop_loop, [], [loop_status])
    refresh_btn.click(do_refresh, [model_dd], [model_dd, lora_dd, lora_dd2, lora_dd3, vae_dd])

    def _update_gen_vram(model, width, height, batch, lora, vae, use_i2i):
        used = ns.estimate_generate(
            model_name=model or "",
            width=int(ns._num(width, 512)), height=int(ns._num(height, 512)), batch=int(ns._num(batch, 1)),
            use_lora=(lora and lora != "none"),
            use_external_vae=(vae and vae != "none"),
            use_img2img=bool(use_i2i),
        )
        return ns.vram_bar_html(used, _gen_total_mb, "Est. VRAM")

    _gen_vram_inputs = [model_dd, width_sl, height_sl, batch_sl, lora_dd, vae_dd, use_i2i_cb]
    for _w in _gen_vram_inputs:
        _w.change(_update_gen_vram, _gen_vram_inputs, [_gen_vram_bar])

    # ── Danbooru tag autocomplete ──────────────────────────────────────────
    _tag_list_loading = []

    def _partial_tag(prompt):
        """The tag being typed: text after the last comma / line break (None if it's done)."""
        p = prompt or ""
        if not p or p[-1] in ",\n)]>}":
            return None
        cut = max(p.rfind(","), p.rfind("\n"))
        part = p[cut + 1:].lstrip(" (")
        return part if 2 <= len(part) <= 40 and "<" not in part and "__" not in part and "{" not in part else None

    def do_tag_suggest(prompt):
        from backend import danbooru_tags as dt
        part = _partial_tag(prompt)
        if part is None:
            return gr.update(visible=False), []
        if not dt.load(download=False):
            if not _tag_list_loading:          # fetch the ~300 KB list once, in the background
                _tag_list_loading.append(1)
                threading.Thread(target=dt.load, daemon=True).start()
            return gr.update(visible=False), []
        sug = [(t, n) for t, n in dt.suggest(part) if t != part.strip().lower()]
        if not sug:
            return gr.update(visible=False), []
        fmt = lambda n: f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n)
        return (gr.update(samples=[[f"{t}  ·  {fmt(n)}"] for t, n in sug], visible=True),
                [t for t, _ in sug])

    def do_tag_complete(prompt, idx, tags):
        try:
            tag = tags[int(idx)]
        except (TypeError, ValueError, IndexError):
            return gr.update(), gr.update(visible=False), []
        part = _partial_tag(prompt)
        head = (prompt or "")[: len(prompt or "") - len(part)] if part else (prompt or "")
        # keep a "(" the user opened for weighting; escape brackets inside the tag itself
        esc = tag.replace("(", "\\(").replace(")", "\\)")
        return head + esc + ", ", gr.update(visible=False), []

    def do_fix_spellings(pos, neg):
        from backend.prompt_tools import apply_danbooru_fixes
        p2, f1 = apply_danbooru_fixes(pos or "")
        n2, f2 = apply_danbooru_fixes(neg or "")
        fixes = f1 + f2
        note = ('<p style="font-size:13px;color:#a6e3a1;margin:2px 0;">💡 Fixed: '
                + ", ".join(f"{html.escape(a)} → <b>{html.escape(b)}</b>" for a, b in fixes) + "</p>") if fixes else \
            '<p style="font-size:13px;color:#a5a3ad;margin:2px 0;">💡 No near-miss Danbooru tags found.</p>'
        return p2, n2, note

    spell_btn.click(do_fix_spellings, [prompt_txt, neg_prompt_txt], [prompt_txt, neg_prompt_txt, gen_info])

    prompt_txt.input(do_tag_suggest, [prompt_txt], [tag_ac_ds, tag_ac_state],
                     trigger_mode="always_last", show_progress="hidden")
    tag_ac_ds.click(do_tag_complete, [prompt_txt, tag_ac_ds, tag_ac_state], [prompt_txt, tag_ac_ds, tag_ac_state])

    # ── Wildcards ───────────────────────────────────────────────────────────
    def do_wc_add(prompt, idx, names):
        try:
            tag = str(names[int(idx)]).strip()
        except (TypeError, ValueError, IndexError):
            return gr.update()
        return ns.merge_prompts(prompt or "", tag) if tag else gr.update()

    def do_wc_preview(prompt, neg):
        from backend import wildcards as _wc
        import random as _r
        if not (_wc.is_dynamic(prompt) or _wc.is_dynamic(neg)):
            return ('<p style="color:#a5a3ad;font-size:13px;">No {a|b} groups or __wildcards__ in the prompt — '
                    'every image gets the same prompt.</p>')
        rows, missing = [], []
        for _ in range(4):
            sd_ = _r.randint(0, 2**32 - 1)
            rows.append(f'<li><code>{html.escape(_wc.resolve(prompt, sd_, missing))}</code></li>')
        warn = ("<br>⚠ Unknown: " + ", ".join(f"<code>__{html.escape(m)}__</code>" for m in missing)
                if missing else "")
        return f'<ul style="font-size:13px;color:#ecebf0;margin:2px 0;">{"".join(rows)}</ul>{warn}'

    def do_wc_refresh():
        from backend.wildcards import list_wildcards
        names = [f"__{n}__" for n in list_wildcards()]
        return gr.update(samples=[[n] for n in names] or [["-"]]), names

    wc_ds.click(do_wc_add, [prompt_txt, wc_ds, wc_names_state], [prompt_txt])
    wc_preview_btn.click(do_wc_preview, [prompt_txt, neg_prompt_txt], [wc_preview_html])
    wc_refresh_btn.click(do_wc_refresh, [], [wc_ds, wc_names_state])

    # ── WD14 interrogate ────────────────────────────────────────────────────
    def do_interrogate(img, prompt, thr, progress=gr.Progress()):
        if img is None:
            return gr.update(), '<p style="color:#f9e2af;font-size:13px;">⚠ Drop an image first.</p>'
        try:
            from backend.wd_tagger import tag_image, tags_text
            res = tag_image(img, general_threshold=float(thr or 0.35), progress=progress)
        except Exception as e:
            import traceback; traceback.print_exc()
            return gr.update(), f'<p style="color:#f38ba8;font-size:13px;">❌ Tagger failed: {html.escape(str(e))}</p>'
        tags = tags_text(res)
        rating = max(res["rating"].items(), key=lambda kv: kv[1])[0] if res["rating"] else "?"
        chars = ", ".join(f"{t} {p:.0%}" for t, p in res["character"]) or "none recognised"
        old = (f'<details><summary>previous prompt</summary><code>{html.escape(prompt)}</code></details>'
               if (prompt or "").strip() else "")
        return tags, (f'<p style="color:#a6e3a1;font-size:13px;margin:2px 0;">🏷 {len(res["general"])} tags · '
                      f'character: {html.escape(chars)} · rating: {rating}</p>{old}')

    tag_i2i_btn.click(do_interrogate, [init_image, prompt_txt, tag_thr_sl], [prompt_txt, tag_i2i_html])

    # ── Character cards ─────────────────────────────────────────────────────
    _NO_OUTFIT = "(no outfit tags)"

    def _card_summary(card) -> str:
        if not card:
            return ""
        loras = ", ".join(f"{Path(l['file']).stem} ×{l['weight']:g}" for l in card["loras"]) or "no LoRA"
        return (f'<p style="color:#a5a3ad;font-size:13px;margin:2px 0;">🎴 <b>{html.escape(card["name"])}</b> · '
                f'{html.escape(card.get("checkpoint") or "current checkpoint")} · {html.escape(loras)} · '
                f'{len(card["outfits"])} outfit(s)'
                + (f' · 📌 {len(card["profiles"])} checkpoint profile(s)' if card.get("profiles") else "")
                + (f' · 🧬 face learned from {card["identity"]["n"]} pictures' if card.get("identity") else "")
                + f'<br><code>{html.escape(card["tags"])}</code></p>')

    def on_card_pick(name):
        from backend.character_cards import load_card
        card = load_card(name) if name and name != "(none)" else None
        if not card:
            return gr.update(choices=[_NO_OUTFIT], value=_NO_OUTFIT), gr.update(), ""
        outs = [_NO_OUTFIT] + list(card["outfits"])
        return (gr.update(choices=outs, value=outs[1] if len(outs) > 1 else _NO_OUTFIT),
                card["name"], _card_summary(card))

    def _find_file(fname, items):
        want = (fname or "").lower()
        return next((path for n, path in items if n.lower() == want), None) if want else None

    def do_card_load(name, outfit, scene, neg, cur_model=None):
        from backend.character_cards import load_card, card_prompt, card_for_checkpoint
        from backend.model_manager import list_checkpoints, list_loras, list_vaes
        n_out = 26
        card = load_card(name) if name and name != "(none)" else None
        if not card:
            return (*[gr.update()] * n_out, '<p style="color:#f9e2af;font-size:13px;">⚠ Pick a card first.</p>')
        card, profile = card_for_checkpoint(card, cur_model)    # the checkpoint selected now may have its own profile
        notes = []
        model = gr.update()
        if card.get("checkpoint") and not profile:               # a profile keeps the checkpoint the user picked
            path = _find_file(card["checkpoint"], list_checkpoints())
            if path:
                model = path
            else:
                notes.append(f"checkpoint {card['checkpoint']} isn't installed (kept the current one)")
        vae = gr.update()
        if card.get("vae"):
            vae = _find_file(card["vae"], list_vaes()) or gr.update()
        lora_vals = []
        loras = list_loras()
        for l in (card["loras"] + [None] * 3)[:3]:
            if l is None:
                lora_vals += ["none", gr.update()]
                continue
            path = _find_file(l["file"], loras)
            if not path:
                notes.append(f"LoRA {l['file']} isn't installed")
                lora_vals += ["none", gr.update()]
            else:
                lora_vals += [path, max(0.1, min(1.5, l["weight"]))]
        prompt = card_prompt(card, outfit if outfit != _NO_OUTFIT else None, scene or "")
        negative = ns.merge_prompts(neg or "", card["negative"]) if card.get("negative") else gr.update()
        g = lambda k: card[k] if k in card else gr.update()
        # boosters only when the profile has them (face / hand detail: 0 = off, else the denoise strength)
        fd, hd, ed = card.get("face_detail"), card.get("hand_detail"), card.get("eye_detail")
        boost = [g("pag"), g("cfg_rescale"), g("freeu"),
                 gr.update() if fd is None else fd > 0, gr.update() if not fd else fd,
                 gr.update() if hd is None else hd > 0, gr.update() if not hd else hd,
                 gr.update() if ed is None else ed > 0, gr.update() if not ed else ed]
        if card.get("eye_style"):                                  # the card's own eye look (round / natural); absent = leave the current one
            from backend.detail_tools import set_eye_style
            notes.append(f"👁 eye style {set_eye_style(card['eye_style'])}")
        msg = (f'<p style="color:#a6e3a1;font-size:13px;margin:2px 0;">✅ Loaded {html.escape(card["name"])}'
               + (f' — {html.escape(outfit)}' if outfit and outfit != _NO_OUTFIT else "")
               + (f' · 📌 profile for {html.escape(profile)}' if profile else "") + "</p>"
               + (f'<p style="color:#f9e2af;font-size:13px;margin:2px 0;">⚠ {html.escape("; ".join(notes))}</p>'
                  if notes else ""))
        return (model, vae, *lora_vals, prompt, negative, g("width"), g("height"), g("cfg"), g("steps"),
                g("scheduler") if card.get("scheduler") in ns.SCHEDULER_MAP else gr.update(),
                g("clip_skip") if card.get("clip_skip") in (1, 2) else gr.update(), *boost, g("colour"), msg)

    def _card_choices(value):
        from backend.character_cards import list_cards
        return gr.update(choices=["(none)"] + list_cards(), value=value)

    def do_card_save(name, model, vae, l1, w1, l2, w2, l3, w3, prompt, neg, w, h, cfg, steps, sched, cs):
        from backend.character_cards import load_card, save_card, safe_name
        n = safe_name(name)
        if not n:
            return gr.update(), gr.update(), '<p style="color:#f9e2af;font-size:13px;">⚠ Enter a card name.</p>'
        old = load_card(n) or {}
        card = {"name": n, "checkpoint": Path(str(model)).name if model and Path(str(model)).is_file() else None,
                "vae": Path(str(vae)).name if vae and vae != "none" and Path(str(vae)).is_file() else None,
                "loras": [{"file": Path(str(l)).name, "weight": wt} for l, wt in ((l1, w1), (l2, w2), (l3, w3))
                          if l and l != "none"],
                "tags": prompt or "", "outfits": old.get("outfits") or {}, "negative": neg or "",
                "width": w, "height": h, "cfg": cfg, "steps": steps, "scheduler": sched, "clip_skip": cs,
                "profiles": old.get("profiles") or {}, "identity": old.get("identity"), "notes": old.get("notes"), "colour": old.get("colour")}
        try:
            save_card(card)
        except (OSError, ValueError) as e:
            return gr.update(), gr.update(), f'<p style="color:#f38ba8;font-size:13px;">❌ {html.escape(str(e))}</p>'
        outs = [_NO_OUTFIT] + list(card["outfits"])
        return (_card_choices(n), gr.update(choices=outs, value=_NO_OUTFIT),
                f'<p style="color:#a6e3a1;font-size:13px;">💾 Saved card <b>{html.escape(n)}</b> (the whole '
                f'prompt is its tags; outfits kept). Edit settings/characters/{html.escape(n)}.json to fine-tune.</p>')

    def _eye_style_now() -> str:
        from backend.detail_tools import EYE_STYLE
        return EYE_STYLE["mode"]

    def do_card_profile(name, model, vae, l1, w1, l2, w2, l3, w3, neg, w, h, cfg, steps, sched, cs,
                        pag, freeu, rescale, fd_on, fd_den, hd_on, hd_den, ed_on=False, ed_den=0.4, colour=1.0):
        """Remember the current LoRA weights, settings and boosters as the card's profile for the selected
        checkpoint (🎴 Load applies it whenever that checkpoint is selected)."""
        from backend.character_cards import load_card, save_card
        card = load_card(name) if name and name != "(none)" else None
        if not card:
            return '<p style="color:#f9e2af;font-size:13px;">⚠ Pick a card first.</p>'
        if not (model and Path(str(model)).is_file()):
            return '<p style="color:#f9e2af;font-size:13px;">⚠ Select the checkpoint this profile is for first.</p>'
        key = Path(str(model)).name
        card["profiles"] = {**(card.get("profiles") or {}), key: {
            "loras": [{"file": Path(str(l)).name, "weight": wt} for l, wt in ((l1, w1), (l2, w2), (l3, w3)) if l and l != "none"],
            "vae": Path(str(vae)).name if vae and vae != "none" and Path(str(vae)).is_file() else None,
            "negative": neg or "", "width": w, "height": h, "cfg": cfg, "steps": steps, "scheduler": sched,
            "clip_skip": cs, "pag": pag or 0.0, "freeu": bool(freeu), "cfg_rescale": rescale or 0.0,
            "face_detail": (fd_den or 0.0) if fd_on else 0.0, "hand_detail": (hd_den or 0.0) if hd_on else 0.0,
            "eye_detail": (ed_den or 0.0) if ed_on else 0.0, "eye_style": _eye_style_now(), "colour": ns._colour.clamp_strength(colour)}}
        try:
            save_card(card)
        except (OSError, ValueError) as e:
            return f'<p style="color:#f38ba8;font-size:13px;">❌ {html.escape(str(e))}</p>'
        return (f'<p style="color:#a6e3a1;font-size:13px;">📌 Saved the profile of <b>{html.escape(card["name"])}</b> for '
                f'<b>{html.escape(key)}</b> — 🎴 Load applies it whenever this checkpoint is selected.</p>')

    def do_card_identity(name, files, progress=gr.Progress()):
        """🧬 Learn the selected card's look from pictures of the character (CPU: anime face detector + CCIP); the ⭐ rating of an
        outfit batch then flags a face that is further from them than her own pictures are. The first use downloads CCIP (150 MB, OpenRAIL)."""
        from PIL import Image as _I
        from backend.character_cards import load_card, save_card
        from backend import ccip as _ccip, identity_score as _ids
        warn = lambda m: f'<p style="color:#f9e2af;font-size:13px;">⚠ {m}</p>'
        card = load_card(name) if name and name != "(none)" else None
        if not card:
            return warn("Pick a card first.")
        paths = [getattr(f, "name", f) for f in (files or [])]
        if len(paths) < _ids.MIN_REFS:
            return warn(f"Add at least {_ids.MIN_REFS} pictures of her.")
        if not _ccip.available():
            progress(0, desc=f"Downloading CCIP ({_ccip.SIZE_MB} MB, once)…")
            try:
                _ccip.download()
            except Exception as e:
                return warn(f"Could not download CCIP: {html.escape(str(e).splitlines()[0][:160] if str(e) else type(e).__name__)}")

        def pictures():
            for i, p in enumerate(paths):
                progress(i / len(paths), desc=f"Reading picture {i + 1}/{len(paths)}")
                try:
                    with _I.open(p) as im:
                        yield im.convert("RGB")
                except Exception:
                    continue
        ident = _ids.build_identity(pictures())
        if not ident:
            return warn(f"Fewer than {_ids.MIN_REFS} of those pictures have a face of at least {_ids.MIN_FACE_PX} px that the anime face "
                        f"detector finds — nothing learned.")
        card["identity"] = ident
        try:
            save_card(card)
        except (OSError, ValueError) as e:
            return f'<p style="color:#f38ba8;font-size:13px;">❌ {html.escape(str(e))}</p>'
        return (f'<p style="color:#a6e3a1;font-size:13px;">🧬 Learned <b>{html.escape(card["name"])}</b> from {ident["n"]} of {len(paths)} '
                f'pictures (no face, or under {_ids.MIN_FACE_PX} px, are skipped; they agree to {ident["mean"]:.2f} ± {ident["sd"]:.2f}). '
                f'“🎴▶ Generate every outfit” now flags a face that is further from her than her own pictures are — about 1 in 30 of hers, '
                f'up to 1 in 5 of a no-LoRA look-alike, another girl every time.</p>')

    def do_card_build(name, lora, weight, model):
        from backend.character_cards import card_from_lora, load_card, save_card, safe_name
        if not lora or lora == "none":
            return gr.update(), gr.update(), gr.update(), \
                '<p style="color:#f9e2af;font-size:13px;">⚠ Pick the character LoRA in slot 1 first.</p>'
        card = card_from_lora(lora, float(weight or 0.8),
                              model if model and Path(str(model)).is_file() else None,
                              name=safe_name(name) or None)
        if not card:
            return gr.update(), gr.update(), gr.update(), \
                '<p style="color:#f38ba8;font-size:13px;">❌ Could not read that LoRA.</p>'
        if load_card(card["name"]):
            return gr.update(), gr.update(), gr.update(), (
                f'<p style="color:#f9e2af;font-size:13px;">⚠ A card called {html.escape(card["name"])} already '
                f'exists — type another name to build a new one.</p>')
        save_card(card)
        outs = [_NO_OUTFIT] + list(card["outfits"])
        return (_card_choices(card["name"]), gr.update(choices=outs, value=outs[1] if len(outs) > 1 else _NO_OUTFIT),
                card["name"], _card_summary(card).replace("🎴", "🧩 Built"))

    # .input, not .change: Save/Build set the dropdown themselves and report their own result
    card_dd.input(on_card_pick, [card_dd], [outfit_dd, card_name_txt, card_status])
    card_load_btn.click(
        do_card_load,
        [card_dd, outfit_dd, card_scene_txt, neg_prompt_txt, model_dd],
        [model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3,
         prompt_txt, neg_prompt_txt, width_sl, height_sl, cfg_sl, steps_sl, scheduler_dd, clip_skip_rb,
         pag_sl, cfg_rescale_sl, freeu_cb, fd_cb, fd_denoise_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, cs_sl,
         card_status])
    card_profile_btn.click(
        do_card_profile,
        [card_dd, model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3,
         neg_prompt_txt, width_sl, height_sl, cfg_sl, steps_sl, scheduler_dd, clip_skip_rb,
         pag_sl, freeu_cb, cfg_rescale_sl, fd_cb, fd_denoise_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, cs_sl],
        [card_status])
    card_save_btn.click(
        do_card_save,
        [card_name_txt, model_dd, vae_dd, lora_dd, lora_weight, lora_dd2, lora_weight2, lora_dd3, lora_weight3,
         prompt_txt, neg_prompt_txt, width_sl, height_sl, cfg_sl, steps_sl, scheduler_dd, clip_skip_rb],
        [card_dd, outfit_dd, card_status])
    card_ident_btn.click(do_card_identity, [card_dd, card_ident_files], [card_status])
    card_build_btn.click(do_card_build, [card_name_txt, lora_dd, lora_weight, model_dd],
                         [card_dd, outfit_dd, card_name_txt, card_status])

    # ── Outfit batch: every outfit of a card × N seeds as one job (resumable) ──
    @ns.gpu_job
    def do_card_batch(card_name, scene, seeds_per, resume, model_path, vae_path, lora1, w1, lora2, w2, lora3, w3,
                      auto_quality, prompt, neg_prompt, scheduler, steps, cfg, width, height, batch, seed, init_img,
                      strength, use_i2i, clip_skip, var_seed, var_strength, hires_on, hires_scale, hires_denoise,
                      hires_steps, hires_upscaler, fd_on, fd_denoise, fd_mode, fd_prompt, pag_scale, freeu,
                      cfg_rescale, hd_on, hd_denoise, ed_on=False, ed_denoise=0.4, md_on=False, cs=1.0, pc_on=False, pc_pose="", pc_strength=0.8, pc_model="", pc_legs=False, pc_type=ns._pose.TYPE_POSE, polish="(off)", progress=gr.Progress()):
        """Generate every outfit of the card with the current settings (after 🎴 Load) and the same seeds for
        each outfit, then a labelled contact sheet. Finished outfit/seed pairs are remembered per card
        (outputs/card_batches/<card>.json) and skipped next time while the settings are unchanged."""
        import hashlib, random
        from PIL import Image as _I
        from backend.character_cards import load_card, card_prompt, safe_name
        ns._generation_abort.clear()
        keep = gr.update()
        say = lambda m, c="#f38ba8": [gr.update(), f'<p style="color:{c};font-size:13px;">{m}</p>', keep, keep,
                                      keep, keep]
        card = load_card(card_name) if card_name and card_name != "(none)" else None
        if not card:
            yield say("❌ Pick a character card first.")
            return
        outfits = list(card.get("outfits") or {}) or [None]
        n_seeds = int(min(8, max(1, ns._num(seeds_per, 2))))
        if len(outfits) * n_seeds > 96:
            yield say(f"❌ {len(outfits)} outfits × {n_seeds} seeds = {len(outfits) * n_seeds} images — keep it at 96 "
                      f"or fewer.")
            return
        w1, w2, w3 = (ns._num(w, 0.8) for w in (w1, w2, w3))
        ok, status = _ensure_model(model_path, vae_path, progress)
        if not ok:
            yield [gr.update(), status if isinstance(status, str) else "", keep, keep, status, keep]
            return
        err = _sync_loras([(lora1, w1), (lora2, w2), (lora3, w3)], progress)
        if err:
            yield say(f"❌ LoRA problem: {err}")
            return
        extra = ns._clean_extra(dict(clip_skip=clip_skip, var_seed=var_seed, var_strength=var_strength, hires_on=hires_on,
                                  hires_scale=hires_scale, hires_denoise=hires_denoise, hires_steps=hires_steps,
                                  hires_upscaler=hires_upscaler, fd_on=fd_on, fd_denoise=fd_denoise, fd_mode=fd_mode,
                                  fd_prompt=fd_prompt, pag_scale=pag_scale, freeu=freeu, cfg_rescale=cfg_rescale,
                                  hd_on=hd_on, hd_denoise=hd_denoise, ed_on=ed_on, ed_denoise=ed_denoise, md_on=md_on, cs=cs, pc_on=pc_on, pc_pose=pc_pose, pc_strength=pc_strength, pc_model=pc_model, pc_legs=pc_legs, pc_type=pc_type, polish=polish))
        idx_path = ns.OUTPUTS_DIR / "card_batches" / f"{safe_name(card['name']) or 'card'}.json"
        try:
            index = _json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}
        except Exception:
            index = {}
        same = _json.dumps([Path(str(model_path)).name, vae_path, [(Path(str(l)).name, w) for l, w in
                            ((lora1, w1), (lora2, w2), (lora3, w3)) if l and l != "none"], neg_prompt, scheduler,
                            steps, cfg, width, height, bool(auto_quality), extra], sort_keys=True, default=str)
        # seed -1 picks a random base seed — which made "Skip pairs already made" useless after a Stop or a
        # crash (every run drew new seeds). While a batch of these exact settings is unfinished, its base seed
        # is remembered in the index ("__pending__") and reused when Skip is on; a finished batch forgets it.
        pend = index.get("__pending__") if isinstance(index.get("__pending__"), dict) else {}
        pend_key = hashlib.sha1(f"{same}|{card['name']}|{scene or ''}|{n_seeds}".encode("utf-8")).hexdigest()[:16]
        user_seed = int(ns._num(seed, -1))
        track = user_seed < 0 and bool(resume)          # a random base seed that Skip should be able to find again
        if user_seed >= 0:
            base = user_seed
        elif resume and str(pend.get(pend_key, "")).isdigit():
            base = int(pend[pend_key]) % 2**32
        else:
            base = random.randint(0, 2**32 - 1)
        seeds = [(base + k) % 2**32 for k in range(n_seeds)]
        if track:
            pend[pend_key] = base
            index["__pending__"] = pend
            idx_path.parent.mkdir(parents=True, exist_ok=True)
            ns.safe_write.write_text(idx_path, _json.dumps(index, indent=1))
        cells, cell_seeds, t0, made, reused = [], [], ns.time.time(), 0, 0
        total = len(outfits) * n_seeds
        try:
            for oi, outfit in enumerate(outfits):
                p = card_prompt(card, outfit, scene or "")
                for s_ in seeds:
                    if ns._generation_abort.is_set():
                        raise ns._GenerationAborted()
                    key = hashlib.sha1(f"{same}|{p}|{s_}".encode("utf-8")).hexdigest()[:16]
                    old = ns.OUTPUTS_DIR / index.get(key, "~")
                    if resume and key in index and old.is_file():
                        im = _I.open(old); im.load(); im.info["saved_path"] = str(old)
                        cells.append(im); cell_seeds.append(s_); reused += 1
                        continue
                    progress(len(cells) / total, desc=f"{outfit or card['name']} · seed {s_} "
                                                      f"({len(cells) + 1}/{total})")
                    imgs, info, _ = do_generate(p, neg_prompt, scheduler, steps, cfg, width, height, 1, s_, None,
                                                0.5, False, auto_quality=auto_quality, extra=dict(extra))
                    if not imgs:
                        if ns._generation_abort.is_set():
                            raise ns._GenerationAborted()
                        yield [cells or gr.update(), info, keep, keep, keep, keep]
                        return
                    im = imgs[0]
                    cells.append(im); cell_seeds.append(s_); made += 1
                    saved = (getattr(im, "info", None) or {}).get("saved_path")
                    # a Stop / error inside hires, hand or face detail leaves the previous stage's image saved
                    # ("…saved the images from before it"): show it, but don't remember it as done — Skip would
                    # keep it without that pass for good
                    if saved and "saved the images from before it" not in info:
                        index[key] = Path(saved).name
                        idx_path.parent.mkdir(parents=True, exist_ok=True)
                        ns.safe_write.write_text(idx_path, _json.dumps(index, indent=1))
                    yield [list(cells), f'<p style="color:#89dceb;font-size:13px;">🎴 {len(cells)}/{total} · '
                                        f'{html.escape(outfit or card["name"])} · seed {s_}</p>',
                           list(cells), list(cell_seeds), keep, keep]
        except ns._GenerationAborted:
            if not cells:
                yield say("⏹ Outfit batch stopped.", "#fab387")
                return
        if track and not ns._generation_abort.is_set() and len(cells) == total and pend.pop(pend_key, None) is not None:
            ns.safe_write.write_text(idx_path, _json.dumps(index, indent=1))      # finished: forget the seed
        rows = (len(cells) + n_seeds - 1) // n_seeds
        n_real = len(cells)
        # ⭐ rating (CPU, only the checks whose models are already cached): one face / ≤ 2 hands, the card's hair / eye
        # colours and hair pin on the head crop (scene colour leaking into the eyes was the first thing to go), colour
        # noise. Written onto the contact sheet; the pictures themselves stay clean.
        scored, sheet_cells, looked, face_checked = [], list(cells), False, False
        score_pause = ns._score_pause(progress)
        try:
            from backend import image_score as _is
            can = _is.available()
            if n_real and any(can.values()):
                scored = _is.score_images(cells[:n_real], card.get("tags", ""), identity=card.get("identity"), pause=score_pause,
                                          identity_z=ns._identity_margins(card, outfits, n_seeds, n_real))
                sheet_cells = [_is.badge(c, r) for c, r in zip(cells, scored)]
                looked = bool(can["look"] and _is.ic.traits(card.get("tags", "")))
                from backend import identity_score as _ids
                face_checked = bool(card.get("identity") and card["identity"].get("model") == _ids.MODEL_TAG
                                    and can.get("identity") and can.get("faces"))      # learned with another model: not judged, so no "match"
        except Exception as e:
            print(f"[Score] skipped: {e}")
        while len(cells) % n_seeds:                     # stopped mid-row: pad with blanks (contact sheet only)
            cells.append(_I.new("RGB", cells[0].size, (30, 30, 46)))
            sheet_cells.append(cells[-1])
        labels = [o or "(no outfit)" for o in outfits][:rows]      # rows follow the outfit order
        sheet = ns._xy_grid(sheet_cells, [f"seed {s_}" for s_ in seeds], labels,
                         f"{card['name']} · {len(labels)} outfit(s) × {n_seeds} seed(s)")
        spath = ns._unique_output(f"outfits_{safe_name(card['name']) or 'card'}_{int(ns.time.time())}")
        sheet.save(spath)
        sheet.info["saved_path"] = str(spath)
        shown = [sheet] + cells[:n_real]
        ident = ""
        if scored:
            bad = [(outfits[i // n_seeds] or card["name"], cell_seeds[i], r["flags"]) for i, r in enumerate(scored)
                   if r["flags"] and i < len(cell_seeds)]
            ident = f"<br>⭐ {sum(r['stars'] for r in scored) / len(scored):.1f}/5 on average"
            if bad:
                ident += ('<br><span style="color:#f9e2af;">⚠ possibly off-model or damaged: '
                          + "; ".join(f'{html.escape(str(o))} · seed {s_} ({html.escape(ns._flag_text(card, o, f))})' for o, s_, f in bad[:8])
                          + (f" … and {len(bad) - 8} more" if len(bad) > 8 else "") + "</span>")
            elif looked and face_checked:
                ident += f"<br>✅ hair / eye colours (WD14) and faces (CCIP) match the card in all {n_real} image(s)"
            elif looked:
                ident += f"<br>✅ hair / eye colours match the card in all {n_real} image(s) (WD14)"
            elif face_checked:
                ident += f"<br>✅ faces match the card in all {n_real} image(s) (CCIP)"
            ident += ns._speck_note(scored) + ns._hand_note(scored)
            if score_pause.waited[0] >= 1:
                ident += f"<br>🌡 the rating paused {score_pause.waited[0]:.0f} s while the laptop cooled down"
        msg = (f'<p style="color:#a6e3a1;font-size:13px;">🎴 {html.escape(card["name"])}: {made} new + {reused} '
               f'reused image(s) in {ns._fmt_elapsed(ns.time.time() - t0)} — contact sheet {spath.name}'
               + (" (stopped early)" if ns._generation_abort.is_set() else "") + ident + "</p>")
        yield [shown, msg, shown, [cell_seeds[0] if cell_seeds else base] + cell_seeds, status, _active_loras_html()]

    card_batch_btn.click(
        lambda: (None, 0), None, [selected_gallery_image, selected_idx_state],
    ).then(
        do_card_batch, [card_dd, card_scene_txt, card_batch_seeds, card_batch_resume] + _gen_inputs,
        [output_gallery, gen_info, last_generated_images, last_seed_state, model_status, active_loras_html],
    )

    gen_controls = {
        "model": model_dd,
        "vae": vae_dd,
        "extra": [clip_skip_rb, var_seed_num, var_strength_sl, hires_cb, hires_scale_sl,
                  hires_denoise_sl, hires_steps_sl, hires_up_dd, fd_cb, fd_denoise_sl, fd_mode_rb,
                  fd_prompt_txt, pag_sl, freeu_cb, cfg_rescale_sl, hd_cb, hd_denoise_sl, ed_cb, ed_denoise_sl, md_cb, cs_sl, pc_cb, pc_pose_dd, pc_str_sl, pc_model_dd, pc_legs_cb, pc_type_rd, polish_dd],
        "lora_dd1": lora_dd,
        "lora_w1": lora_weight,
        "lora_w2": lora_weight2,
        "lora_w3": lora_weight3,
        "lora_dd2": lora_dd2,
        "lora_dd3": lora_dd3,
        "prompt": prompt_txt,
        "neg_prompt": neg_prompt_txt,
        "scheduler": scheduler_dd,
        "steps": steps_sl,
        "cfg": cfg_sl,
        "width": width_sl,
        "height": height_sl,
        "seed": seed_num,
        "init_image": init_image,
        "use_i2i": use_i2i_cb,
        "gallery": output_gallery,
        "last_images": last_generated_images,
        "selected_image": selected_gallery_image,
        "gal_send_up_btn": gal_send_up_btn,
        "gal_status": gal_status,
    }
    # 🪄 一键出图 (backend/ui_simple.py) runs the same Generate (the raw function: its own event holds the GPU lock) and fills these controls on "Open in Generate"
    ns._GEN_HELPERS.update(ensure_model=_ensure_model, sync_loras=_sync_loras, generate_ui=do_generate_ui, stop=do_stop, gen_inputs=list(_gen_inputs),
                        gen_outputs=[output_gallery, gen_info, last_generated_images, model_status, last_seed_state, active_loras_html])
    return model_dd, lora_dd, vae_dd, gen_controls
