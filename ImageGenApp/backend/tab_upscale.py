"""
tab_upscale.py: the Upscale tab: Real-ESRGAN / Lanczos, the SD detail pass, 🔬 Sharpen eyes, whole folders.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns):
    with gr.Tab("🔍 Upscale", id="upscale"):
        gr.HTML(
            '<p style="color:#a5a3ad;font-size:13px;">'
            'Upscale any image 2×–8× using Lanczos (CPU) or '
            'Real-ESRGAN (ONNX/PyTorch, auto-downloads ~67 MB model on first use).</p>'
        )

        with gr.Row():
            with gr.Column():
                up_input   = gr.Image(label="Input Image", type="pil")
                up_scale   = gr.Radio([2, 4, 8], value=4, label="Scale Factor",
                                      info=T("How many times bigger. 4× on a 512 px picture gives 2048 px.", "放大几倍。512 像素的图放大 4 倍得到 2048 像素。"))
                up_method  = gr.Dropdown(
                    choices=ns.upscaler.available_methods(),
                    value=ns.upscaler.available_methods()[-1],
                    label="Upscale Method",
                    info=T("Lanczos = fast, on the CPU. Real-ESRGAN = AI upscaler with sharper lines.", "Lanczos = 快，用 CPU。Real-ESRGAN = AI 放大，线条更清晰。"),
                )
                _up_total_mb = ns.get_total_vram_mb()
                _up_vram_bar = gr.HTML(
                    ns.vram_bar_html(
                        ns.estimate_upscale(512, 512, 4, ns.upscaler.available_methods()[-1]),
                        _up_total_mb,
                        "Est. VRAM",
                    )
                )
                with gr.Row():
                    up_sd_cb = gr.Checkbox(
                        value=False, label="✨ SD detail pass (tiled, loaded model)", scale=2,
                        info=T("After upscaling, redraws the picture tile by tile at low strength with the Generate tab's model: real detail instead of smooth enlarging. Uses the picture's own prompt when it has one. ~10–30 s a tile.", "放大之后，用生成页的模型分块轻微重画：画出真正的细节，而不只是平滑放大。图片里有提示词就用它自己的。每块约 10–30 秒。"))
                    up_sd_den = gr.Slider(0.15, 0.5, value=0.3, step=0.05, label="Detail denoise", scale=1,
                                          info=T("0.25 = subtle, 0.35 = more detail; higher can draw faces into the tiles.", "0.25 = 轻微，0.35 = 细节更多；再高可能在分块里画出多余的脸。"))
                upscale_btn = gr.Button("🔍 Upscale", variant="primary")
                sharpen_btn = gr.Button("🔬 Sharpen eyes — Real-ESRGAN 2× + eye pass (uses the picture's own settings)", variant="secondary")
                up_info     = gr.HTML("")
                with gr.Accordion("📁 Batch — upscale a whole folder", open=False):
                    up_folder = gr.Textbox(label="Folder with images",
                                           placeholder=T("D:\\pictures\\to_upscale  (PNG / JPG / WebP)", "D:\\pictures\\to_upscale（PNG / JPG / WebP）"),
                                           info=T("Uses the size and method above. Results go to outputs/upscaled_<folder>/ with the originals' settings kept. 🔬 Sharpen eyes writes to outputs/sharpened_<folder>/ (2× pictures; pictures without a face are skipped).", "用上面的倍数和方法。结果存到 outputs/upscaled_<文件夹名>/，保留原图的参数。🔬 锐化眼睛存到 outputs/sharpened_<文件夹名>/（2 倍大小；没有脸的图跳过）。"))
                    up_batch_btn = gr.Button("📁 Upscale folder", variant="secondary")
                    with gr.Row():
                        sharpen_folder_btn = gr.Button("🔬 Sharpen eyes for every picture in this folder", variant="secondary", scale=3)
                        sharpen_stop_btn = gr.Button("⏹ Stop after this picture", size="sm", scale=1)
                    up_batch_info = gr.HTML("")

            with gr.Column():
                up_output = gr.Image(label="Upscaled Output", type="pil", buttons=["download", "fullscreen"])

    def do_upscale(image, scale, method, sd_detail=False, sd_denoise=0.3, progress=gr.Progress()):
        if image is None:
            return None, '<p style="color:#f38ba8;">Please upload an image.</p>'

        def prog_cb(pct, msg):
            progress(pct, desc=msg)

        scale = max(1, int(ns._num(scale, 2)))
        ow, oh = image.size[0] * scale, image.size[1] * scale
        # Beyond ~64 MP the result is a multi-hundred-MB PNG that Pillow itself refuses to
        # reopen (decompression-bomb guard at 89 MP) — and it would take many minutes.
        if ow * oh > 64_000_000:
            return None, (f'<p style="color:#f38ba8;">❌ {image.size[0]}×{image.size[1]} at {scale}× would be '
                          f'{ow}×{oh} ({ow * oh / 1e6:.0f} MP) — too large. Use a smaller scale or '
                          f'a smaller image (up to ~64 MP output).</p>')
        if image.mode not in ("RGB", "RGBA", "L"):
            image = image.convert("RGB")
        try:
            out, info = ns.upscaler.upscale(image, int(scale), method, prog_cb)
        except Exception as e:
            msg = html.escape((str(e).strip().splitlines() or [type(e).__name__])[0][:300])
            hint = " Try a smaller scale or Lanczos." if "memory" in msg.lower() else ""
            return None, f'<p style="color:#f38ba8;">❌ Upscale failed: {msg}.{hint}</p>'
        detail_note = ""
        if sd_detail:
            if ns.sd.pipe is None:
                detail_note = ('<br><span style="color:#f9e2af;">✨ SD detail pass skipped: load a model on the '
                               'Generate tab first.</span>')
            elif out.size[0] * out.size[1] > 16_000_000:
                detail_note = ('<br><span style="color:#f9e2af;">✨ SD detail pass skipped: over 16 MP would take '
                               'too many tiles — use a smaller scale.</span>')
            else:
                from backend.detail_tools import tiled_detail
                from backend.png_info import read_image_metadata
                m = read_image_metadata(image) if getattr(image, "info", None) else {}
                prompt = m.get("prompt") or "masterpiece, best quality, highres, detailed"
                neg = m.get("negative_prompt") or "lowres, blurry, worst quality"
                sched = m.get("sampler") if m.get("sampler") in ns.SCHEDULER_MAP else "DPM++ 2M"
                seed = int(ns._num(m.get("seed"), 0)) % 2**32
                t1 = ns.time.time()
                ns._generation_abort.clear()

                def tcb(k, n, s_, t_):
                    if ns._generation_abort.is_set():
                        raise ns._GenerationAborted()
                    progress((k + s_ / max(1, t_)) / n, desc=f"Detail tile {k + 1}/{n}: step {s_}/{t_}")
                try:
                    out = tiled_detail(ns.sd, out, prompt, neg, denoise=float(ns._num(sd_denoise, 0.3)), steps=20,
                                       cfg=6.0, seed=seed, scheduler=sched, clip_skip=int(ns._num(m.get("clip_skip"), 1)),
                                       step_callback=tcb)
                    method = f"{method} + SD detail {float(ns._num(sd_denoise, 0.3)):g}"
                    detail_note = (f'<br>✨ SD detail pass ({Path(str(ns.sd.current_model)).stem}) · '
                                   f'{ns.time.time() - t1:.0f}s')
                except ns._GenerationAborted:
                    detail_note = '<br><span style="color:#fab387;">⏹ SD detail pass stopped — saved the plain upscale.</span>'
                except Exception as e:
                    detail_note = (f'<br><span style="color:#f38ba8;">✨ SD detail pass failed: '
                                   f'{html.escape(str(e).splitlines()[0][:160] if str(e) else type(e).__name__)}</span>')
        # Auto-save, keeping the source's generation settings (A1111 text + our record) in the PNG
        src_info = getattr(image, "info", {}) or {}
        meta = ns._carry_params(image, f"Upscaled: {int(scale)}× {method}")
        # Name it after the generated source when known: 1790…_seed42_0_4x.png
        src = src_info.get("saved_path")
        base = f"{Path(src).stem}_{int(scale)}x" if src else f"upscale_{int(ns.time.time())}"
        path = ns._unique_output(base)
        out.save(path, pnginfo=meta)
        out.info["saved_path"] = str(path)
        return out, (f'<p style="color:#a5a3ad;font-size:13px;">{info}{detail_note}<br>'
                     f'Saved: outputs/{path.name}</p>')

    upscale_btn.click(do_upscale, [up_input, up_scale, up_method, up_sd_cb, up_sd_den], [up_output, up_info])

    @ns.gpu_job
    def do_sharpen_eyes(image, progress=gr.Progress()):
        """🔬 Sharpen eyes of an existing picture (round 15): Real-ESRGAN 2× + the eye pass, with the picture's own record (see _sharpen_eyes)."""
        return ns._sharpen_eyes(image, progress)

    sharpen_btn.click(do_sharpen_eyes, [up_input], [up_output, up_info])

    def do_upscale_folder(folder, scale, method, progress=gr.Progress()):
        from PIL import Image as _Image
        src = Path(str(folder or "").strip().strip('"'))
        if not str(folder or "").strip() or not src.is_dir():
            return '<p style="color:#f38ba8;">❌ Enter an existing folder.</p>'
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if not files:
            return '<p style="color:#f38ba8;">❌ No PNG / JPG / WebP images in that folder.</p>'
        scale = max(1, int(ns._num(scale, 2)))
        dest = ns.OUTPUTS_DIR / f"upscaled_{ns._safe_name(src.name) or 'folder'}"
        dest.mkdir(parents=True, exist_ok=True)
        done, skipped, t0 = 0, [], ns.time.time()
        for i, f in enumerate(files):
            progress(i / len(files), desc=f"{i + 1}/{len(files)}: {f.name}")
            try:
                with _Image.open(f) as im:
                    im.load()
                    meta = ns._carry_params(im, f"Upscaled: {scale}× {method}")
                    img = im.convert("RGB")
                if img.width * img.height * scale * scale > 64_000_000:
                    skipped.append(f"{f.name} (too large)")
                    continue
                out, _ = ns.upscaler.upscale(img, scale, method)
                target = dest / f"{f.stem}_{scale}x.png"
                n = 1
                while target.exists():
                    target = dest / f"{f.stem}_{scale}x_{n}.png"; n += 1
                out.save(target, pnginfo=meta)
                done += 1
            except Exception as e:
                skipped.append(f"{f.name} ({html.escape(str(e)[:60])})")
        msg = (f'<p style="color:#a6e3a1;font-size:13px;">✅ Upscaled {done} of {len(files)} images in '
               f'{ns._fmt_elapsed(ns.time.time() - t0)} → <code>outputs/{dest.name}/</code></p>')
        if skipped:
            msg += ('<p style="color:#f9e2af;font-size:13px;">Skipped: ' + ", ".join(skipped[:10])
                    + (" …" if len(skipped) > 10 else "") + "</p>")
        return msg

    up_batch_btn.click(do_upscale_folder, [up_folder, up_scale, up_method], [up_batch_info])

    @ns.gpu_job
    def do_sharpen_folder(folder, progress=gr.Progress()):
        """🔬 Sharpen eyes for every picture of the folder (round 16; see _sharpen_folder)."""
        return ns._sharpen_folder(folder, progress)

    sharpen_folder_btn.click(do_sharpen_folder, [up_folder], [up_batch_info])
    sharpen_stop_btn.click(lambda: ns._generation_abort.set(), None, None, api_name=False)

    def _update_up_vram(image, scale, method):
        w, h = (image.size if image is not None else (512, 512))
        used = ns.estimate_upscale(w, h, int(scale), method or "")
        return ns.vram_bar_html(used, _up_total_mb, "Est. VRAM")

    for _w in [up_scale, up_method]:
        _w.change(_update_up_vram, [up_input, up_scale, up_method], [_up_vram_bar])
    up_input.change(_update_up_vram, [up_input, up_scale, up_method], [_up_vram_bar])
    return up_input
