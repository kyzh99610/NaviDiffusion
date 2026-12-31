"""
tab_png_info.py: the PNG Info tab: read a picture's settings and send them to Generate.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html

import gradio as gr


def build_tab(ns, gen_controls: dict, up_input: gr.Image):
    with gr.Tab("📄 PNG Info", id="pnginfo"):
        gr.HTML(
            '<p style="color:#a5a3ad;font-size:13px;">'
            'Inspect generation parameters embedded in PNG images, and transfer '
            'them directly to <b>Generate</b>, <b>img2img</b>, or <b>Upscale</b>.</p>'
        )
        with gr.Row():
            with gr.Column(scale=1):
                png_input = gr.Image(label="Source Image", type="pil", sources=["upload", "clipboard"], height=420)
                png_name_tb = gr.Textbox(visible=False)
                with gr.Row():
                    send_gen_btn = gr.Button("🚀 Send to Generate", variant="primary")
                    send_i2i_btn = gr.Button("🖼 Send to img2img", variant="secondary")
                    send_up_btn = gr.Button("🔍 Send to Upscale", variant="secondary")
                png_tag_btn = gr.Button("🏷 Interrogate (WD14) → tags into the Generate prompt", size="sm")
                png_action_status = gr.HTML("")

            with gr.Column(scale=1):
                png_details_html = gr.HTML('<div style="color:#a5a3ad;padding:20px;text-align:center;">Drop or upload an image to inspect its metadata.</div>')
                with gr.Accordion("Raw Parameters", open=False):
                    png_raw_text = gr.Code(label="Raw Chunk Content", language="markdown", lines=8)

        def on_image_change(img):
            if img is None:
                return '<div style="color:#a5a3ad;padding:20px;text-align:center;">Drop or upload an image to inspect its metadata.</div>', ""
            meta = ns.read_png_info(img)
            html = ns.format_png_info_html(meta)
            return html, meta.get("raw_text") or "No parameters chunk found."

        def on_png_manifest(img, name):
            """PNG Info for a picture whose recipe sits in its run's manifest: show it (Send to Generate then uses it)."""
            hit = ns._manifest_hit(img, name)
            if not hit:
                return gr.update(), gr.update()
            meta, adv = ns._manifest_advice(hit)
            head = ('<p style="font-size:13px;color:#cba6f7;margin:4px 0;">📇 No parameters in the file — this is its run’s manifest record '
                    f'(<code>{html.escape(hit["run"].name)}</code>, {html.escape(hit["name"])}'
                    + (", matched by its pixels" if hit["how"].startswith("pixels") else "") + '). ➡ Send to Generate uses it.</p>'
                    + "".join(f'<p style="font-size:13px;color:#f9e2af;margin:2px 0;">⚠ {html.escape(a)}</p>' for a in adv))
            import json as _j
            return head + ns.format_png_info_html(meta), _j.dumps(hit["record"], ensure_ascii=False, indent=1)[:20000]

        png_input.change(on_image_change, [png_input], [png_details_html, png_raw_text]).then(
            on_png_manifest, [png_input, png_name_tb], [png_details_html, png_raw_text], api_name=False,
            js="(im, name) => { let n = ''; if (im) { n = im.orig_name || ''; if (!n) { const s = String(im.path || ''); "
               "n = s.substring(Math.max(s.lastIndexOf('/'), s.lastIndexOf(String.fromCharCode(92))) + 1); } } return [im, n]; }")

        def do_send_to_gen(img):
            if img is None:
                return (*[gr.update()] * 16,
                        '<p style="color:#f38ba8;font-size:13px;">⚠ No image loaded in PNG Info.</p>',
                        *[gr.update()] * len(gen_controls["extra"]))
            meta = ns.read_png_info(img)
            hit = None if meta.get("prompt") else ns._manifest_hit(img)       # a run-manifest picture: the lookup its drop made
            if hit:
                meta = ns._manifest_advice(hit)[0]
            plan = ns._restore_plan(meta)
            u = lambda v: gr.update() if v is None else v
            lora_ups = [gr.update()] * 6
            if plan["loras"] is not None:
                slots = (plan["loras"] + [("none", None)] * 3)[:3]
                lora_ups = [v for path, w in slots for v in (path, gr.update() if w is None else w)]
            status_msg = ('<p style="color:#a6e3a1;font-size:13px;">✅ Sent to Generate'
                          + (f' (from its run’s manifest, {html.escape(hit["name"])})' if hit else "") + ": "
                          + (ns._plan_summary(plan) or "prompt only (no settings in this image)") + "</p>")
            return (u(plan["prompt"]), u(plan["negative_prompt"]), u(plan["scheduler"]), u(plan["steps"]),
                    u(plan["cfg_scale"]), u(plan["width"]), u(plan["height"]), u(plan["seed"]),
                    u(plan["model"]), u(plan["vae"]), *lora_ups, status_msg, *ns._plan_extra_updates(plan))

        send_gen_btn.click(
            do_send_to_gen,
            [png_input],
            [
                gen_controls["prompt"],
                gen_controls["neg_prompt"],
                gen_controls["scheduler"],
                gen_controls["steps"],
                gen_controls["cfg"],
                gen_controls["width"],
                gen_controls["height"],
                gen_controls["seed"],
                gen_controls["model"],
                gen_controls["vae"],
                gen_controls["lora_dd1"], gen_controls["lora_w1"],
                gen_controls["lora_dd2"], gen_controls["lora_w2"],
                gen_controls["lora_dd3"], gen_controls["lora_w3"],
                png_action_status,
                *gen_controls["extra"],
            ],
        )

        def do_png_tags(img, progress=gr.Progress()):
            if img is None:
                return gr.update(), '<p style="color:#f38ba8;font-size:13px;">⚠ No image loaded in PNG Info.</p>'
            try:
                from backend.wd_tagger import tag_image, tags_text
                res = tag_image(img, progress=progress)
            except Exception as e:
                return gr.update(), f'<p style="color:#f38ba8;font-size:13px;">❌ Tagger failed: {html.escape(str(e))}</p>'
            chars = ", ".join(f"{t} {p:.0%}" for t, p in res["character"]) or "none recognised"
            return tags_text(res), (f'<p style="color:#a6e3a1;font-size:13px;">🏷 {len(res["general"])} tags sent '
                                    f'to Generate · character: {html.escape(chars)}</p>')

        png_tag_btn.click(do_png_tags, [png_input], [gen_controls["prompt"], png_action_status])

        def do_send_to_i2i(img):
            if img is None:
                return gr.update(), gr.update(), '<p style="color:#f38ba8;font-size:13px;">⚠ No image loaded in PNG Info.</p>'
            return img, True, '<p style="color:#a6e3a1;font-size:13px;">✅ Sent image to img2img and enabled img2img mode!</p>'

        send_i2i_btn.click(
            do_send_to_i2i,
            [png_input],
            [gen_controls["init_image"], gen_controls["use_i2i"], png_action_status],
        ).then(None, None, None, js=ns._OPEN_I2I_JS)

        def do_send_to_up(img):
            if img is None:
                return gr.update(), '<p style="color:#f38ba8;font-size:13px;">⚠ No image loaded in PNG Info.</p>'
            return img, '<p style="color:#a6e3a1;font-size:13px;">✅ Sent image to Upscale tab!</p>'

        send_up_btn.click(
            do_send_to_up,
            [png_input],
            [up_input, png_action_status],
        )
    return {"to_generate": [send_gen_btn, send_i2i_btn], "to_upscale": [send_up_btn], "input": png_input}
