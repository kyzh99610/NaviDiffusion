"""
tab_train.py: the Train LoRA tab.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns, gen_lora_dds=()):
    # Default base model = the one last used in Generate; resolution follows its family
    from backend.sd_pipeline import _is_sdxl
    _tr_last_model = ns._read_last_session().get("model") or ""
    _tr_default_res = ("512 (SD 1.5)" if _tr_last_model and not _is_sdxl(_tr_last_model)
                       else "1024 (SDXL / Pony / Illustrious)")
    from backend.model_manager import list_checkpoints

    with gr.Tab("🎓 Train LoRA"):
        # ── Header ─────────────────────────────────────────────────────────
        gr.HTML(
            ns._TRAIN_CSS +
            '<div style="background:#26262b;padding:12px 16px;border-radius:8px;margin-bottom:6px">'
            '<span style="color:#cba6f7;font-size:16px;font-weight:700">'
            '🎓 LoRA Training Studio</span><br>'
            '<span style="color:#a5a3ad;font-size:13px">'
            'Train your own LoRA (Low-Rank Adaptation) weights for SD 1.5 or SDXL / Pony / Illustrious. '
            'The trained LoRA is saved as a standard <code>.safetensors</code> file that works with '
            'the Generate tab, Civitai community LoRAs, and other tools like ComfyUI.</span>'
            '</div>'
        )
        gr.HTML(
            '<div class="tr-note">'
            '<b>How LoRA training works — the short version:</b><br>'
            '① Collect 10–200 images of a character / style / concept.<br>'
            '② Caption each image with a trigger word + description tags.<br>'
            '③ The trainer injects tiny "adapter" matrices into the frozen base model, '
            'then teaches <em>only those adapters</em> to reproduce your images when the trigger word is used.<br>'
            '④ Result: a small .safetensors file (5–200 MB) you load in the Generate tab.'
            '</div>'
        )

        # ════════════════════════════════════════════════════════════════════
        # STEP 1 — Dataset
        # ════════════════════════════════════════════════════════════════════
        with gr.Accordion("📁 Step 1 — Prepare Dataset", open=True):
            gr.HTML(
                '<div class="tr-tip">'
                '<b>What makes a good training dataset?</b><br>'
                '• <b>Character LoRA:</b> 15–50 images of the character in varied poses, '
                'angles, outfits, and backgrounds. Solo images work best — '
                'crop out other characters.<br>'
                '• <b>Style LoRA:</b> 30–200 images in the target art style. '
                'Consistent style matters more than quantity.<br>'
                '• <b>Concept LoRA:</b> 10–30 images of the concept (e.g., a specific item, '
                'location, composition).'
                '</div>'
            )
            gr.HTML(
                '<div class="tr-tip">'
                '<b>🛏️ Body pillows & extreme aspect ratios:</b> '
                'Images are <em>not</em> forced to a square crop! This tool uses '
                '<b>aspect-ratio bucketing</b> — each image is assigned to a resolution bucket '
                'that matches its shape (e.g., a 16:5 body pillow → 832×256 for SD 1.5, 1856×576 for SDXL). '
                'What doesn\'t fit exactly is cropped a little at the edges, usually 1–3 %. <b>Your wide/tall images are preserved.</b>'
                '</div>'
            )
            with gr.Row():
                # Folders (≤2 levels, e.g. my_character/raw) that directly hold images;
                # skips the generated _prepared_* folders
                _ds_root = ns.APP_DIR / "training_datasets"
                _img_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
                _ds_choices = sorted(
                    str(d) for d in ([*_ds_root.glob("*"), *_ds_root.glob("*/*")] if _ds_root.exists() else [])
                    if d.is_dir() and not d.name.startswith("_")
                    and any(f.suffix.lower() in _img_ext for f in d.iterdir()))
                train_folder = gr.Dropdown(
                    label="📂 Image folder",
                    choices=_ds_choices,
                    value=_ds_choices[0] if _ds_choices else "",   # never None: crashes the Gradio filter
                    allow_custom_value=True,
                    info=T("Pick a folder from training_datasets/, or paste the path of any folder with your training pictures (.png, .jpg, .webp …).", "从 training_datasets/ 里选一个文件夹，或者粘贴任何放训练图片的文件夹路径（.png、.jpg、.webp……）。"),
                    scale=4)
                scan_btn = gr.Button("🔍 Scan", scale=1)
            scan_status = gr.HTML("")

            with gr.Row():
                trigger_word_txt = gr.Textbox(
                    label="✨ Trigger word",
                    placeholder=T("my_character", "my_character"),
                    info=T("A made-up word put at the start of every caption. Type it in your prompt later to call up the LoRA.", "放在每条标注开头的一个自创词。以后在提示词里写上它就能调出这个 LoRA。"),
                    scale=2)
                train_res_dd = gr.Dropdown(
                    label="Target resolution",
                    choices=["512 (SD 1.5)", "768 (SD 1.5 hi-res)", "1024 (SDXL / Pony / Illustrious)"],
                    value=_tr_default_res,
                    info=T("Set by itself from the base model (Step 3). 768 = SD 1.5 high resolution.", "根据第 3 步的底模自动设置。768 = SD 1.5 的高分辨率。"),
                    scale=2)
            gr.HTML(
                '<div class="tr-note">'
                '<b>Trigger word tips:</b><br>'
                '• Pick something that doesn\'t appear in normal English — '
                'e.g. a character name like <code>my_character</code>, or an invented word like <code>xyz_style</code>.<br>'
                '• <b>Character LoRAs:</b> also include trait tags in each caption — '
                '<code>my_character, green eyes, blonde hair, long hair, dress</code> — '
                'so the model learns to associate the trigger with those features.<br>'
                '• The trigger word will be auto-prepended to every caption.'
                '</div>'
            )
            bucket_stats_html = gr.HTML("")
            prepare_btn = gr.Button("✅ Prepare Dataset (resize + write captions)", variant="primary")
            prepare_status = gr.HTML("")

        # ════════════════════════════════════════════════════════════════════
        # STEP 2 — Captioning
        # ════════════════════════════════════════════════════════════════════
        with gr.Accordion("🏷️ Step 2 — Caption / Tag Images", open=False):
            gr.HTML(
                '<div class="tr-tip">'
                '<b>Why captions matter:</b><br>'
                '• Each training image needs a <code>.txt</code> file describing its content.<br>'
                '• The model learns: <em>"when the user types these words → produce this image."</em><br>'
                '• <b>Character LoRA rule of thumb:</b> start with the trigger word, '
                'then list visual elements — hair color, eye color, outfit, pose, background.<br>'
                '• <b>Style LoRA:</b> describe the content (not the style) so the model associates '
                'the trigger with the style, not specific subjects.<br>'
                '• Captions should be <b>comma-separated tags</b> for anime LoRAs '
                '(e.g. <code>my_character, 1girl, green eyes, blonde hair, standing, park</code>) '
                'or <b>natural language</b> for realistic/photo LoRAs '
                '(e.g. <code>my_character, a woman with green eyes and blonde hair standing in a park</code>).'
                '</div>'
            )
            with gr.Row():
                caption_prefix_txt = gr.Textbox(
                    label="BLIP prefix hint",
                    value="an anime character",
                    info=T("Optional words for the captioner, e.g. 'an anime character', 'a photo of'.", "可选，给自动标注一点提示，例如 'an anime character'、'a photo of'。"),
                    scale=2)
                autocap_btn = gr.Button("🤖 Auto-Caption All (BLIP)", scale=1)
                unload_blip_btn = gr.Button("🗑️ Free BLIP RAM", scale=1)
            with gr.Row():
                wdtag_btn = gr.Button("🏷 Auto-Tag All (WD14 Danbooru tags — best for anime)", variant="primary",
                                      scale=3)
                wdtag_thr_sl = gr.Slider(0.2, 0.8, value=0.35, step=0.05, label="Tag threshold", scale=1)
            caption_status = gr.HTML("")
            gr.HTML(
                '<div class="tr-note">'
                '<b>How auto-captioning works:</b> '
                'BLIP (a vision-language model, ~1 GB) generates a natural-language description '
                'for each image. The trigger word is auto-prepended. '
                'You can then edit individual captions below. '
                'After captioning, click <b>Free BLIP RAM</b> to reclaim memory before training.'
                '</div>'
            )
            with gr.Row():
                caption_img_dd = gr.Dropdown(
                    label="Select image to edit caption",
                    choices=[], interactive=True, scale=3)
                caption_refresh_btn = gr.Button("🔄 Refresh", scale=0, min_width=110)
            caption_preview = gr.Image(label="Preview", height=256, interactive=False)
            caption_txt = gr.Textbox(
                label="Caption (editable)",
                lines=3,
                info=T("The text for the picture you clicked. It is saved as a .txt file next to the picture.", "你点中的图片的标注文字，会存成图片旁边的 .txt 文件。"))
            caption_save_btn = gr.Button("💾 Save Caption")
            cap_save_status = gr.HTML("")

        # ════════════════════════════════════════════════════════════════════
        # STEP 3 — Training Config
        # ════════════════════════════════════════════════════════════════════
        with gr.Accordion("⚙️ Step 3 — Training Configuration", open=False):
            gr.HTML(
                '<div class="tr-note">'
                '<b>Quick-start recommendations</b> (character LoRA on SDXL):<br>'
                'Rank 16 · Alpha 16 · LR 1e-4 · 300–800 steps (images × epochs: 16 images → 20–50 epochs) · Train text encoder ON · Cosine scheduler.<br>'
                'For SD 1.5: same settings but resolution 512.'
                '</div>'
            )
            with gr.Row():
                _tr_ckpts = ns._train_model_choices()
                _tr_last = _tr_last_model
                train_model_dd = gr.Dropdown(
                    label="🧠 Base model (checkpoint)",
                    choices=_tr_ckpts,
                    value=(_tr_last if _tr_last in [p for _, p in _tr_ckpts]
                           else (_tr_ckpts[0][1] if _tr_ckpts else "")),
                    info=T("The model the LoRA is trained on. Use the same family you'll generate with (Illustrious for Illustrious checkpoints, and so on).", "LoRA 训练时用的底模。要和以后出图用的模型同一类（例如 Illustrious 模型就用 Illustrious 训练）。"),
                    scale=3)
                train_model_refresh = gr.Button("🔄 Refresh", scale=0, min_width=110)

            with gr.Row():
                lora_rank_sl = gr.Slider(
                    4, 128, value=16, step=4,
                    label="LoRA Rank (dim)",
                    info=T("How much the LoRA can learn: 8 = light, 16 = usual, 32+ = detailed styles (bigger file).", "LoRA 能学多少东西：8 = 轻量，16 = 常用，32 以上 = 细致的画风（文件更大）。"))
                lora_alpha_sl = gr.Slider(
                    1, 128, value=16, step=1,
                    label="LoRA Alpha",
                    info=T("Usually the same as the rank. Higher alpha against the rank = a stronger LoRA at the same weight.", "一般和秩设成一样。alpha 比秩越高，同样权重下 LoRA 越强。"))

            with gr.Row():
                lr_num = gr.Number(
                    value=1e-4, label="Learning rate",
                    info=T("How fast it learns. 1e-4 is a safe default. Too high copies the pictures; too low and the LoRA does nothing.", "学习速度。1e-4 是稳妥的默认值。太高会照抄训练图；太低 LoRA 没效果。"))
                te_lr_num = gr.Number(
                    value=5e-5, label="Text encoder LR",
                    info=T("Learning rate of the text encoder, usually half of the one above. It teaches the model what the trigger word means.", "文本编码器的学习率，一般是上面的一半。它让模型学会触发词的意思。"))

            with gr.Row():
                epochs_sl = gr.Slider(
                    1, 100, value=10, step=1,
                    label="Epochs",
                    info=T("What counts is steps = pictures × epochs. A 16-picture character looked right from about 320 steps (20 epochs).", "关键看步数 = 图片数 × 轮数。16 张图的角色大约 320 步（20 轮）就像了。"))
                train_te_cb = gr.Checkbox(
                    value=True, label="Train text encoder",
                    info=T("On for character LoRAs (teaches the trigger word). Off for pure style LoRAs.", "角色 LoRA 打开（教会触发词）。纯画风 LoRA 关掉。"))

            gr.HTML(
                '<div class="tr-tip">'
                '<b>Understanding epochs vs. steps:</b><br>'
                'If you have 30 images and set 10 epochs, the trainer runs 30 × 10 = 300 steps. Character LoRAs usually need several hundred to ~1000 steps. '
                'Each step processes one image. More images with fewer epochs often generalises better '
                'than few images with many epochs (which risks <em>overfitting</em> — the LoRA memorises '
                'your images pixel-for-pixel instead of learning the concept).'
                '</div>'
            )

            with gr.Accordion("🔧 Advanced Settings", open=False):
                gr.HTML(
                    '<div class="tr-note">'
                    'These defaults work well for most LoRAs. Only change them if you '
                    'know what you\'re doing or want to experiment.'
                    '</div>'
                )
                with gr.Row():
                    target_dd = gr.Dropdown(
                        label="Target layers",
                        choices=["attn (attention only — fast, standard)",
                                 "full (attention + convolutions — more thorough)"],
                        value="attn (attention only — fast, standard)",
                        info=T("'attn' trains the attention layers. 'full' also trains the conv layers, for richer detail.", "'attn' 只训练注意力层。'full' 也训练卷积层，细节更丰富。"))
                    sched_dd = gr.Dropdown(
                        label="LR scheduler",
                        choices=["cosine", "constant", "linear"],
                        value="cosine",
                        info=T("How the learning rate changes while training. 'cosine' lowers it gently and is usually best.", "训练过程中学习率怎么变化。'cosine' 慢慢降低，一般效果最好。"))
                with gr.Row():
                    grad_accum_sl = gr.Slider(
                        1, 8, value=1, step=1,
                        label="Gradient accumulation",
                        info=T("Acts like a bigger batch: 2 = learns from 2 pictures before each update.", "相当于更大的批量：2 = 每看 2 张图更新一次。"))
                    warmup_sl = gr.Slider(
                        0.0, 0.2, value=0.05, step=0.01,
                        label="Warmup ratio",
                        info=T("Share of the steps where the learning rate ramps up slowly. 0.05 = the first 5 %.", "学习率慢慢升起来的那段占总步数的比例。0.05 = 前 5 %。"))
                with gr.Row():
                    grad_ckpt_cb = gr.Checkbox(
                        value=True, label="Gradient checkpointing",
                        info=T("Uses much less memory for ~15 % more time. Keep it on.", "多花约 15 % 时间，换来少得多的内存占用。保持打开。"))
                    train_clip_skip_rb = gr.Radio(
                        [1, 2], value=2, label="CLIP skip (SD 1.5)",
                        info=T("2 = what anime SD 1.5 models are made for (generate with CLIP skip 2 too). SDXL ignores it.", "2 = 动漫 SD 1.5 模型的常用值（出图时也用 2）。SDXL 不受影响。"))
                    flip_cb = gr.Checkbox(
                        value=False, label="Random horizontal flip",
                        info=T("Mirrors pictures at random, which doubles the variety. Turn it off for one-sided things (text, logos, a hand that must be on one side).", "随机左右翻转图片，相当于素材翻倍。有方向性的内容要关掉（文字、logo、必须在某一侧的手）。"))
                with gr.Row():
                    save_every_sl = gr.Slider(
                        0, 50, value=0, step=1,
                        label="Save checkpoint every N epochs",
                        info=T("0 = save only the final LoRA. More than 0 = also save in between, to compare.", "0 = 只保存最后的 LoRA。大于 0 = 中途也保存，方便对比。"))
                    seed_num = gr.Number(
                        value=42, label="Training seed",
                        info=T("The same seed and the same pictures give the same LoRA.", "同样的种子加同样的图片，会训练出同样的 LoRA。"))
                with gr.Row():
                    train_device_dd = gr.Dropdown(
                        label="Training device",
                        choices=["auto", "cuda", "cpu", "directml"],
                        value="auto",
                        info=T("Auto = the graphics card if there is one, else the CPU. The card is ~5× faster. CPU always works (uses your RAM).", "自动 = 有显卡就用显卡，否则用 CPU。显卡快约 5 倍。CPU 一定能用（占用内存）。"))

            with gr.Row():
                output_name_txt = gr.Textbox(
                    value="my_lora", label="Output filename",
                    info=T("Saved as models/loras/<name>.safetensors", "保存为 models/loras/<名称>.safetensors"),
                    scale=2)

            with gr.Row():
                drop_shared_cb = gr.Checkbox(
                    value=False, label="Let the trigger carry the character (leave out the tags shared by most captions)",
                    info=T("The auto-tagger writes the character's hair, eye colour and ornament into every caption, so those tags (not the trigger) end up carrying them. On: tags in at least N % of the captions are left out when you press Prepare (the files stay as they are), so the trigger word learns them. Off (default): captions are used as they are.", "自动打标签会把角色的发色、瞳色、发饰写进每条标注，结果是这些标签（而不是触发词）记住了角色的特征。打开：按“准备”时，出现在至少 N % 标注里的标签会被省略（文件本身不改），让触发词去学它们。关闭（默认）：标注原样使用。"),
                    scale=3)
                drop_pct_sl = gr.Slider(
                    50, 100, value=80, step=5, label="N % of the captions",
                    info=T("Lower = more tags left out (also scene tags most pictures share, like 'standing', 'smile').", "越低省略的标签越多（也包括大多数图片共有的场景标签，例如 'standing'、'smile'）。"),
                    scale=1)

            gr.HTML(
                '<div class="tr-warn">'
                '<b>⚠ Memory & time estimates (CPU training):</b><br>'
                '• <b>SD 1.5 LoRA</b> — ~4 GB RAM, ~2–5 sec/step → 30 images × 10 epochs ≈ 15–25 min<br>'
                '• <b>SDXL LoRA</b> — ~12 GB RAM, ~10–30 sec/step → 30 images × 10 epochs ≈ 50–150 min<br>'
                'GPU training on an RX 9070 XT (native ROCm): SD 1.5 ~0.6 s per step, SDXL ~1.1 s (≈ 8 GB VRAM). On an RX 6800M laptop (ZLUDA): 0.7–1.4 s (≈ 7 GB) and 3–6 s (≈ 10 GB, Prepare ~7 min); '
                'the first run there compiles kernels for ~6 minutes. SDXL training needs a GPU with at least 11 GB.'
                '</div>'
            )

        # ════════════════════════════════════════════════════════════════════
        # STEP 4 — Train
        # ════════════════════════════════════════════════════════════════════
        with gr.Accordion("🚀 Step 4 — Train!", open=False):
            gr.HTML(
                '<div class="tr-note">'
                '<b>Training flow:</b><br>'
                '① <b>Prepare</b> — loads the base model, injects LoRA adapters, '
                'pre-encodes all images with the VAE (latent caching), '
                'and pre-encodes all captions with the text encoder. This takes 1–5 min.<br>'
                '② <b>Start Training</b> — the training loop runs. You\'ll see loss values decrease '
                'over time. When done the LoRA is saved to <code>models/loras/</code>.<br>'
                '③ <b>Use it!</b> — go to the Generate tab, select your new LoRA from the dropdown, '
                'type your trigger word in the prompt, and generate!'
                '</div>'
            )
            with gr.Row():
                train_prepare_btn = gr.Button("📦 Prepare (load model + cache)", variant="secondary", scale=1)
                train_start_btn = gr.Button("🚀 Start Training", variant="primary", scale=1)
                train_stop_btn = gr.Button("⏹ Stop", variant="stop", scale=0)
            train_progress = gr.HTML("")
            train_log = gr.HTML("")

            gr.HTML(
                '<div class="tr-tip">'
                '<b>After training completes:</b><br>'
                '• Your LoRA is saved as '
                '<code>models/loras/&lt;output_name&gt;.safetensors</code><br>'
                '• Go to <b>🎨 Generate</b> → select it from the LoRA dropdown<br>'
                '• Type your trigger word (e.g. <code>my_character</code>) in the positive prompt<br>'
                '• <b>Pro tip:</b> start with weight 0.7–0.8 and increase to 1.0 if the effect is subtle. '
                'If images look "fried" / oversaturated, lower the weight or reduce epochs.'
                '</div>'
            )
            gr.HTML(
                '<div class="tr-warn">'
                '<b>Troubleshooting trained LoRAs:</b><br>'
                '• <b>LoRA has no visible effect:</b> '
                'Check that you\'re using the trigger word in your prompt. Try weight 1.0. '
                'Make sure the base model matches the training base '
                '(e.g., don\'t use an Illustrious-trained LoRA on a Pony model).<br>'
                '• <b>Images look exactly like training data:</b> '
                'Overfitting — reduce epochs, lower learning rate, or add more training images.<br>'
                '• <b>Colors / anatomy are broken:</b> '
                'Learning rate too high — try 5e-5. '
                'Or the training data had inconsistent quality.<br>'
                '• <b>LoRA only works at weight 1.0:</b> '
                'Alpha is too low relative to rank. Try alpha = rank × 2.'
                '</div>'
            )

        # ════════════════════════════════════════════════════════════════════
        # EVENT HANDLERS
        # ════════════════════════════════════════════════════════════════════

        # the handlers live in backend/ui_train.py (round 28: moved out of app.py, no behaviour change)
        from backend.ui_train import build_handlers as _build_train_handlers
        (do_scan, do_prepare, do_autocaption, do_wdtag, do_unload_blip, do_refresh_cap_list, do_select_caption, do_save_caption,
         do_refresh_models, do_train_prepare, do_train_start, do_train_stop, on_train_model) = _build_train_handlers(ns, len(gen_lora_dds))

        # ── Wiring ─────────────────────────────────────────────────────────
        train_model_dd.change(on_train_model, [train_model_dd, train_res_dd], [train_res_dd])

        scan_btn.click(do_scan, [train_folder, train_res_dd],
                       [scan_status, bucket_stats_html])
        prepare_btn.click(do_prepare, [train_folder, trigger_word_txt, train_res_dd],
                          [prepare_status])

        wdtag_btn.click(do_wdtag, [train_folder, trigger_word_txt, wdtag_thr_sl], [caption_status])
        autocap_btn.click(
            do_autocaption,
            [train_folder, trigger_word_txt, caption_prefix_txt],
            [caption_status])
        unload_blip_btn.click(do_unload_blip, [], [caption_status])

        caption_refresh_btn.click(do_refresh_cap_list, [train_folder], [caption_img_dd])
        scan_btn.click(do_refresh_cap_list, [train_folder], [caption_img_dd])
        caption_img_dd.change(do_select_caption, [train_folder, caption_img_dd],
                              [caption_preview, caption_txt])
        caption_save_btn.click(do_save_caption,
                               [train_folder, caption_img_dd, caption_txt],
                               [cap_save_status])

        train_model_refresh.click(do_refresh_models, [], [train_model_dd])

        _train_config_inputs = [
            train_folder, trigger_word_txt, train_res_dd, train_model_dd,
            lora_rank_sl, lora_alpha_sl, lr_num, te_lr_num,
            epochs_sl, train_te_cb,
            target_dd, sched_dd, grad_accum_sl, warmup_sl,
            grad_ckpt_cb, flip_cb, save_every_sl, seed_num,
            train_device_dd, output_name_txt, train_clip_skip_rb,
            drop_shared_cb, drop_pct_sl,
        ]
        train_prepare_btn.click(do_train_prepare, _train_config_inputs,
                                [train_progress, train_log])
        train_start_btn.click(do_train_start, [], [train_progress, train_log, *gen_lora_dds])
        train_stop_btn.click(do_train_stop, [], [train_progress])
