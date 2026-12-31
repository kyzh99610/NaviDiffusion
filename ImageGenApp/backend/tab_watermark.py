"""
tab_watermark.py: the Watermark Remover tab: OCR + LaMa, single pictures and folders.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from backend.i18n import L, T          # 中文 / English (backend/i18n.py)


def build_tab(ns):
    from backend.watermark_remover import (
        detect_all, build_mask, merge_masks,
        overlay_detections, regions_to_text,
        inpaint_opencv, inpaint_lama, inpaint_sd, SD_INPAINT_PROMPT,
        is_ocr_available, is_lama_available,
    )

    _ocr_note = (
        L("✅ EasyOCR installed — text detection enabled.", "✅ EasyOCR 已安装——可以检测文字。")
        if is_ocr_available() else
        L("⚠ EasyOCR not installed. Install with:  <code>pip install easyocr</code>  Corner-watermark heuristic is still available.",
          "⚠ 没有安装 EasyOCR。安装命令：<code>pip install easyocr</code>　角落水印的检测仍然可用。")
    )
    _lama_note = (
        L("✅ LaMa ONNX available (auto-downloads ~100 MB on first use).", "✅ LaMa ONNX 可用（第一次用时自动下载约 100 MB）。")
        if is_lama_available() else
        L("⚠ onnxruntime not found — LaMa unavailable.", "⚠ 找不到 onnxruntime——LaMa 用不了。")
    )

    with gr.Tab("🗑️ Watermark Remover"):
        gr.HTML(
            '<p style="color:#a5a3ad;font-size:13px;">'
            'Detect and remove watermarks, logos, and embedded text from images. '
            'Uses OCR scanning to find text regions plus an edge-density heuristic '
            'for corner logos. <b>LaMa</b> (default) gives the cleanest result for almost all '
            'watermarks; OpenCV is instant but only suits thin text; SD repaints the area with '
            'your loaded model and may invent new details.</p>'
            f'<p style="color:#a5a3ad;font-size:13px;">{_ocr_note}&nbsp; {_lama_note}</p>'
        )

        # ── State: detected regions list ─────────────────────────────────────
        _regions_state = gr.State(value=[])

        with gr.Row():
            # ── Left column: controls ─────────────────────────────────────────
            with gr.Column(scale=1):
                wm_input = gr.ImageEditor(
                    label="Input Image — draw over regions to remove",
                    type="pil",
                    sources=["upload", "clipboard"],
                    transforms=[],
                    brush=gr.Brush(default_size=20, colors=["#ff0000"],
                                   default_color="#ff0000",
                                   color_mode="fixed"),
                    eraser=gr.Eraser(default_size=20),
                )
                gr.HTML(
                    '<p style="color:#a5a3ad;font-size:13px;">'
                    '🖌️ Upload an image, then <b>paint red</b> over any '
                    'extra areas you want removed. Auto-Detect finds text '
                    'automatically; your brush marks are merged with it.</p>'
                )

                with gr.Accordion("🔎 Detection Settings", open=True):
                    wm_manual_only = gr.Checkbox(
                        value=False,
                        label="✏️ Manual mask only (no auto-detect)",
                        info=T("Only your brush strokes are removed: no text search, no corner scan. Good for manga or pictures where some text should stay.", "只去掉你用画笔涂的地方：不找文字、不扫角落。适合漫画，或者想保留部分文字的图。"),
                    )
                    wm_conf   = gr.Slider(0.1, 0.9, value=0.3, step=0.05,
                                          label="OCR Confidence Threshold",
                                          info=T("How sure the text finder must be. Lower finds more, but also things that aren't text.", "文字检测要多确定才算数。越低找到的越多，但也可能把不是文字的东西算进去。"))
                    wm_corner = gr.Slider(0.05, 0.30, value=0.12, step=0.01,
                                          label="Corner Scan Area (% of image edge)",
                                          info=T("How far in from each corner to look for logos. 12 % = the outer 12 % of each edge.", "从每个角往里找 logo 的范围。12 % = 每条边最外面的 12 %。"))
                    wm_langs  = gr.Dropdown(
                        # EasyOCR combines English with ONE of these scripts only — "en+ch_sim+ja+ko"
                        # always raised (audit F-22)
                        choices=["en", "en+ch_sim", "en+ja", "en+ko"],
                        value="en",
                        label="OCR Languages",
                        info=T("Add a language if the watermark text isn't English.", "水印文字不是英文时，加上对应的语言。"),
                    )
                    wm_use_ocr    = gr.Checkbox(value=True,  label="Use OCR text detection",
                                                info=T("Finds text and logos with EasyOCR (on the GPU; ~1 s after the first run).", "用 EasyOCR 找文字和 logo（用 GPU；第一次之后约 1 秒）。"))
                    wm_use_corner = gr.Checkbox(value=True,  label="Use corner heuristic",
                                                info=T("Looks for logos and copyright marks in the corners. Very fast.", "在角落里找 logo 和版权标记。非常快。"))

                    # Hide OCR-related controls when manual-only is checked
                    def _toggle_detect_controls(manual):
                        vis = gr.update(visible=not manual)
                        return vis, vis, vis, vis, vis
                    wm_manual_only.change(
                        _toggle_detect_controls, [wm_manual_only],
                        [wm_conf, wm_corner, wm_langs, wm_use_ocr, wm_use_corner],
                    )

                detect_btn = gr.Button("🔍 Auto-Detect Watermarks", variant="secondary")
                wm_detect_info = gr.Textbox(
                    label="Detected Regions",
                    value="Upload an image and click Auto-Detect.",
                    lines=5, interactive=False,
                )

                gr.Markdown("---")
                gr.Markdown("### 🗑️ Removal Settings")

                wm_dilation = gr.Slider(0, 60, value=20, step=1,
                                        label="Mask Dilation (px) — expands each region",
                                        info=T("How far each found area is widened, so the whole watermark and its halo are covered. 20 is a good start; more for big logos.", "把每块找到的区域向外扩多少像素，确保整个水印和它的光晕都盖住。一般 20；大 logo 调大一点。"))
                wm_method = gr.Dropdown(
                    choices=[
                        "OpenCV TELEA (fast)",
                        "OpenCV NS (smoother)",
                        "LaMa ONNX (high quality)",
                        "SD Inpainting (creative — may add detail)",
                    ],
                    value="LaMa ONNX (high quality)" if is_lama_available()
                          else "OpenCV TELEA (fast)",
                    label="Removal Method",
                    info=T("LaMa: best for most watermarks (~7 s). OpenCV: instant, only for thin text, smears big areas. SD: repaints with the Generate tab's model (~10 s), may invent objects.", "LaMa：大多数水印效果最好（约 7 秒）。OpenCV：瞬间完成，只适合细文字，大块会糊。SD：用生成页的模型重画（约 10 秒），可能画出多余的东西。"),
                )
                wm_sd_prompt = gr.Textbox(
                    label="SD Inpainting Prompt (SD method only)",
                    value=SD_INPAINT_PROMPT,
                    visible=False,
                    info=T("What should be there instead of the watermark (SD method only).", "水印去掉后那里应该画什么（只有 SD 方法用）。"),
                )
                wm_method.change(
                    lambda m: gr.update(visible="SD" in m),
                    [wm_method], [wm_sd_prompt],
                )

                _wm_total_mb = ns.get_total_vram_mb()
                _wm_vram_bar = gr.HTML(
                    ns.vram_bar_html(
                        ns.estimate_watermark("LaMa ONNX (high quality)"),
                        _wm_total_mb,
                        "Est. VRAM",
                    )
                )

                remove_btn = gr.Button("🗑️ Remove Watermark", variant="primary")
                wm_info    = gr.HTML("")
                with gr.Accordion("📁 Batch — clean a whole folder (auto-detect)", open=False):
                    wm_folder = gr.Textbox(
                        label="Folder with images",
                        placeholder=T("D:\\datasets\\my_character\\raw", "D:\\datasets\\my_character\\raw"),
                        info=T("Every PNG / JPG / WebP: found with the settings above, removed with the method above (LaMa recommended). Pictures with nothing found are copied as they are. Results go to outputs/cleaned_<folder>/, handy for LoRA training sets.", "处理每张 PNG / JPG / WebP：用上面的设置查找，用上面的方法去除（推荐 LaMa）。什么都没找到的图原样复制。结果存到 outputs/cleaned_<文件夹名>/，整理 LoRA 训练集很方便。"))
                    wm_batch_btn = gr.Button("📁 Clean folder", variant="secondary")
                    wm_batch_info = gr.HTML("")

            # ── Right column: previews ────────────────────────────────────────
            with gr.Column(scale=1):
                wm_preview = gr.Image(
                    label="Detection Preview (cyan = OCR, orange = corner)",
                    type="pil",
                )
                wm_output  = gr.Image(
                    label="Cleaned Output",
                    type="pil",
                    buttons=["download", "fullscreen"],
                )

    # ── Helpers to extract bg image and brush mask from ImageEditor ──────────
    def _extract_bg(editor_val):
        """Return the background PIL image from an ImageEditor value."""
        if editor_val is None:
            return None
        if isinstance(editor_val, dict):
            bg = editor_val.get("background")
            if bg is not None:
                return bg.convert("RGB") if hasattr(bg, "convert") else None
            return None
        # Plain PIL image (shouldn't happen but be safe)
        return editor_val.convert("RGB") if hasattr(editor_val, "convert") else None

    def _extract_drawn_mask(editor_val):
        """
        Merge all brush layers from ImageEditor into a single L-mode mask.
        Any non-transparent pixel in any layer → white in the mask.
        Returns None if nothing was drawn.
        """
        if not isinstance(editor_val, dict):
            return None
        layers = editor_val.get("layers") or []
        bg = editor_val.get("background")
        if not layers or bg is None:
            return None
        import numpy as _np
        W, H = bg.size
        combined = _np.zeros((H, W), dtype=_np.uint8)
        for layer in layers:
            if layer is None:
                continue
            rgba = layer.convert("RGBA").resize((W, H), ns.Image.LANCZOS)
            alpha = _np.array(rgba)[:, :, 3]
            combined = _np.maximum(combined, (alpha > 10).astype(_np.uint8) * 255)
        if combined.max() == 0:
            return None
        return ns.Image.fromarray(combined, mode="L")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def do_detect(editor_val, conf, corner_pct, langs_str, use_ocr, use_corner,
                  manual_only):
        if manual_only:
            return (
                [], None,
                '<p style="color:#89dceb;">✏️ Manual mask only — '
                'draw red over the areas you want removed, then click Remove. '
                'Auto-detect is disabled.</p>',
                "Manual mask mode — no auto-detection.",
            )
        image = _extract_bg(editor_val)
        if image is None:
            return (
                [], None,
                '<p style="color:#f38ba8;">Please upload an image first.</p>',
                "Upload an image and click Auto-Detect.",
            )
        # Parse language string (e.g. "en+ch_sim" → ["en", "ch_sim"])
        langs = ns._ocr_langs(langs_str)

        try:
            regions = detect_all(
                image,
                min_confidence=conf,
                corner_pct=corner_pct,
                languages=langs if use_ocr else None,
                use_ocr=use_ocr,
                use_corner=use_corner,
            )
        except Exception as e:
            msg = html.escape((str(e).strip().splitlines() or [type(e).__name__])[0][:300])
            return (
                [], None,
                f'<p style="color:#f38ba8;">❌ Detection failed: {msg}. Untick OCR (the first OCR run '
                f'downloads its model, so it needs internet) or draw the areas with the brush.</p>',
                "Detection failed.",
            )
        preview = overlay_detections(image, regions) if regions else image
        info_txt = regions_to_text(regions)
        status   = (
            f'<p style="color:#a6e3a1;">✅ Detected {len(regions)} region(s). '
            f'Adjust settings if needed, then click Remove.</p>'
            if regions else
            '<p style="color:#f5c6a0;">⚠ No regions detected. '
            'Try lowering the confidence threshold, '
            'or use the Manual Mask to draw regions.</p>'
        )
        return regions, preview, status, info_txt

    detect_btn.click(
        do_detect,
        [wm_input, wm_conf, wm_corner, wm_langs,
         wm_use_ocr, wm_use_corner, wm_manual_only],
        [_regions_state, wm_preview, wm_info, wm_detect_info],
    )

    def do_remove(editor_val, regions, dilation, method, sd_prompt,
                  manual_only, progress=gr.Progress()):
        image = _extract_bg(editor_val)
        manual_mask = _extract_drawn_mask(editor_val)
        if image is None:
            return None, '<p style="color:#f38ba8;">Please upload an image.</p>'

        def prog_cb(pct, msg):
            progress(pct, desc=msg)

        if manual_only:
            # Manual-only: use ONLY the brush-drawn mask, ignore auto-detected regions
            mask = manual_mask
            if mask is None:
                from PIL import Image as _PILImage
                mask = _PILImage.new("L", image.size, 0)
        else:
            # Build mask from detected regions + merge with brush strokes
            auto_mask = build_mask(image, regions or [], dilation=int(ns._num(dilation, 8)))
            mask = merge_masks(auto_mask, manual_mask)

        # Check that mask is non-empty
        import numpy as _np
        if _np.array(mask).max() == 0:
            hint = ("Draw red over the areas you want removed."
                    if manual_only else
                    "Run Auto-Detect first or draw regions manually.")
            return image, (
                f'<p style="color:#f5c6a0;">⚠ Mask is empty — no regions to remove. '
                f'{hint}</p>'
            )

        try:
            m = method.lower()
            if "lama" in m:
                out = inpaint_lama(image, mask, progress_callback=prog_cb)
            elif "sd" in m:
                out = inpaint_sd(image, mask, ns.sd, prompt=sd_prompt,
                                 progress_callback=prog_cb)
            elif "ns" in m:
                out = inpaint_opencv(image, mask, method="ns")
            else:
                out = inpaint_opencv(image, mask, method="telea")
        except Exception as e:
            return image, f'<p style="color:#f38ba8;">❌ Removal failed: {e}</p>'

        # Auto-save (named after the source image when it came from this app)
        src = (getattr(image, "info", {}) or {}).get("saved_path")
        path = ns._unique_output(f"{Path(src).stem}_clean" if src else f"dewatermark_{int(ns.time.time())}")
        out.save(path, pnginfo=ns._carry_params(image, f"Watermark removed: {method}"))

        return out, (
            f'<p style="color:#a6e3a1;">✅ Watermark removed using {method}. '
            f'Saved to outputs/{path.name}</p>'
        )

    def do_remove_folder(folder, conf, corner_pct, langs_str, use_ocr, use_corner, dilation, method,
                         sd_prompt, progress=gr.Progress()):
        from PIL import Image as _Image
        src = Path(str(folder or "").strip().strip('"'))
        if not str(folder or "").strip() or not src.is_dir():
            return '<p style="color:#f38ba8;">❌ Enter an existing folder.</p>'
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if not files:
            return '<p style="color:#f38ba8;">❌ No PNG / JPG / WebP images in that folder.</p>'
        if not (use_ocr or use_corner):
            return '<p style="color:#f38ba8;">❌ Turn on OCR and/or the corner heuristic — batch mode can only auto-detect.</p>'
        langs = ns._ocr_langs(langs_str)
        dest = ns.OUTPUTS_DIR / f"cleaned_{ns._safe_name(src.name) or 'folder'}"
        dest.mkdir(parents=True, exist_ok=True)
        cleaned, untouched, failed, t0 = 0, 0, [], ns.time.time()
        m = (method or "").lower()
        for i, f in enumerate(files):
            progress(i / len(files), desc=f"{i + 1}/{len(files)}: {f.name}")
            try:
                with _Image.open(f) as im:
                    im.load()
                    img = im.convert("RGB")
                    img.info = dict(im.info)
                regions = detect_all(img, min_confidence=float(conf), corner_pct=float(corner_pct),
                                     languages=langs if use_ocr else None, use_ocr=bool(use_ocr),
                                     use_corner=bool(use_corner))
                target = dest / f"{f.stem}.png"
                if not regions:
                    img.save(target, pnginfo=ns._carry_params(img, None))
                    untouched += 1
                    continue
                mask = build_mask(img, regions, dilation=int(ns._num(dilation, 8)))
                if "lama" in m:
                    out = inpaint_lama(img, mask)
                elif "sd" in m:
                    out = inpaint_sd(img, mask, ns.sd, prompt=sd_prompt)
                elif "ns" in m:
                    out = inpaint_opencv(img, mask, method="ns")
                else:
                    out = inpaint_opencv(img, mask, method="telea")
                out.save(target, pnginfo=ns._carry_params(img, f"Watermark removed: {method}"))
                cleaned += 1
            except Exception as e:
                failed.append(f"{f.name} ({html.escape(str(e)[:60])})")
        msg = (f'<p style="color:#a6e3a1;font-size:13px;">✅ {cleaned} cleaned, {untouched} had nothing to remove '
               f'(copied as-is) — {ns._fmt_elapsed(ns.time.time() - t0)} → <code>outputs/{dest.name}/</code></p>')
        if failed:
            msg += '<p style="color:#f38ba8;font-size:13px;">Failed: ' + ", ".join(failed[:10]) + "</p>"
        return msg

    wm_batch_btn.click(
        do_remove_folder,
        [wm_folder, wm_conf, wm_corner, wm_langs, wm_use_ocr, wm_use_corner, wm_dilation, wm_method, wm_sd_prompt],
        [wm_batch_info],
    )

    remove_btn.click(
        do_remove,
        [wm_input, _regions_state, wm_dilation, wm_method,
         wm_sd_prompt, wm_manual_only],
        [wm_output, wm_info],
    )

    def _update_wm_vram(method, editor_val):
        img = _extract_bg(editor_val)
        w, h = (img.size if img is not None else (1024, 1024))
        used = ns.estimate_watermark(method or "", w, h)
        return ns.vram_bar_html(used, _wm_total_mb, "Est. VRAM")

    wm_method.change(_update_wm_vram, [wm_method, wm_input], [_wm_vram_bar])
    wm_input.change(_update_wm_vram, [wm_method, wm_input], [_wm_vram_bar])
