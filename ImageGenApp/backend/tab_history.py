"""
tab_history.py: the History tab: search every output, ⭐, back to its settings.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns, gen_controls: dict, up_input, png_input) -> dict:
    """🗂 History: browse, search and star everything in outputs/ (index: backend/history.py)."""
    from backend import history as H
    PAGE = 48
    with gr.Tab("🗂 History", id="history") as tab:
        gr.HTML('<p style="color:#a5a3ad;font-size:13px;">Everything in <code>outputs/</code>, newest first. Search '
                'by prompt words, model, LoRA, seed or sampler (all words must match). Click an image for its '
                'settings; ⭐ marks favourites. <b>📄 Open in PNG Info</b> → <b>Send to Generate</b> restores '
                'everything it was made with.</p>')
        with gr.Row():
            h_text = gr.Textbox(label="Search", placeholder=T("red dress beach   or a model number like 9001", "red dress beach   或者模型编号，例如 9001"), scale=4)
            h_model = gr.Dropdown(["All"], value="All", label="Model", scale=2)
            h_lora = gr.Dropdown(["All"], value="All", label="LoRA", scale=2)
            with gr.Column(scale=1, min_width=120):
                h_fav = gr.Checkbox(label="⭐ only", value=False)
                h_refresh = gr.Button("🔄 Search", size="sm", variant="primary")
        h_status = gr.HTML("")
        h_gallery = gr.Gallery(label="Outputs", columns=8, height=620, object_fit="contain", allow_preview=False,
                               show_label=False)
        with gr.Row():
            h_prev = gr.Button("◀ Newer", size="sm")
            h_page = gr.HTML('<p style="text-align:center;color:#a5a3ad;"></p>')
            h_next = gr.Button("Older ▶", size="sm")
        h_names, h_pageno, h_sel = gr.State([]), gr.State(0), gr.State(None)
        h_info = gr.HTML("")
        with gr.Row():
            h_star = gr.Button("⭐ Favourite / unfavourite", size="sm")
            h_png = gr.Button("📄 Open in PNG Info", size="sm", variant="primary")
            h_i2i = gr.Button("🖼 Send to img2img", size="sm")
            h_up = gr.Button("🔍 Send to Upscale", size="sm")
            h_open = gr.Button("📂 Show in folder", size="sm")
        with gr.Row():
            h_sharpen = gr.Button("🔬 Sharpen eyes for every ⭐ favourite", size="sm", scale=3)
            h_sharpen_stop = gr.Button("⏹ Stop after this picture", size="sm", scale=1)
        h_sharpen_info = gr.HTML("")

    def _page(names, page):
        page = max(0, min(int(page or 0), max(0, (len(names) - 1) // PAGE)))
        favs = H.favourites()
        items = []
        for n in names[page * PAGE:(page + 1) * PAGE]:
            t = H.thumbnail(n)
            if t:
                items.append((t, ("⭐ " if n in favs else "") + n.rsplit(".", 1)[0][-22:]))
        label = (f'<p style="text-align:center;color:#a5a3ad;font-size:13px;">page {page + 1} of '
                 f'{max(1, (len(names) + PAGE - 1) // PAGE)} · {len(names)} image(s)</p>')
        return items, label, page

    def do_hist_search(text, model, lora, fav_only):
        idx = H.build_index()
        names = H.search(idx, text, model, lora, bool(fav_only))
        models = sorted({e.get("model") for e in idx.values() if e.get("model")}, key=str.lower)
        loras = sorted({l for e in idx.values() for l in (e.get("loras") or [])}, key=str.lower)
        items, label, page = _page(names, 0)
        status = (f'<p style="color:#a5a3ad;font-size:13px;">{len(names)} of {len(idx)} image(s) match.</p>'
                  if idx else '<p style="color:#a5a3ad;">No images in outputs/ yet.</p>')
        return (items, label, names, page, None, "", status,
                gr.update(choices=["All"] + models, value=model if model in models else "All"),
                gr.update(choices=["All"] + loras, value=lora if lora in loras else "All"))

    def do_hist_page(names, page, delta):
        items, label, page = _page(names, int(page or 0) + delta)
        return items, label, page, None, ""

    def _info(name):
        if not name:
            return ""
        from backend.png_info import read_png_info
        p = ns.OUTPUTS_DIR / name
        if not p.is_file():
            return '<p style="color:#f38ba8;">That file is gone.</p>'
        star = "⭐ favourite · " if name in H.favourites() else ""
        return (f'<p style="color:#ecebf0;font-size:13px;margin:4px 0;">{star}<b>{html.escape(name)}</b></p>'
                + ns.format_png_info_html(read_png_info(str(p))))

    def do_hist_select(names, page, evt: gr.SelectData):
        i = int(page or 0) * PAGE + int(evt.index)
        name = names[i] if 0 <= i < len(names) else None
        return name, _info(name)

    def do_hist_star(name, names, page):
        if not name:
            return gr.update(), "", gr.update()
        H.toggle_favourite(name)
        items, label, _ = _page(names, page)
        return items, _info(name), label

    def _load(name):
        p = ns.OUTPUTS_DIR / str(name or "")
        if not name or not p.is_file():
            return None
        im = ns.Image.open(p); im.load()
        im.info["saved_path"] = str(p)
        return im

    def do_hist_open(name):
        if name:
            p = ns.OUTPUTS_DIR / name
            if p.is_file():
                import subprocess
                subprocess.Popen(f'explorer /select,"{p}"')
        return gr.update()

    search_in = [h_text, h_model, h_lora, h_fav]
    search_out = [h_gallery, h_page, h_names, h_pageno, h_sel, h_info, h_status, h_model, h_lora]
    for ev in (tab.select, h_refresh.click, h_text.submit, h_fav.input, h_model.input, h_lora.input):
        ev(do_hist_search, search_in, search_out)
    h_prev.click(lambda n, p: do_hist_page(n, p, -1), [h_names, h_pageno], [h_gallery, h_page, h_pageno, h_sel, h_info])
    h_next.click(lambda n, p: do_hist_page(n, p, +1), [h_names, h_pageno], [h_gallery, h_page, h_pageno, h_sel, h_info])
    h_gallery.select(do_hist_select, [h_names, h_pageno], [h_sel, h_info])
    h_star.click(do_hist_star, [h_sel, h_names, h_pageno], [h_gallery, h_info, h_page])
    h_open.click(do_hist_open, [h_sel], [h_status])
    h_png.click(lambda n: _load(n) or gr.update(), [h_sel], [png_input])
    h_i2i.click(lambda n: (_load(n) or gr.update(), True) if n else (gr.update(), gr.update()),
                [h_sel], [gen_controls["init_image"], gen_controls["use_i2i"]])
    h_up.click(lambda n: _load(n) or gr.update(), [h_sel], [up_input])

    @ns.gpu_job
    def do_sharpen_favourites(progress=gr.Progress()):
        """🔬 Sharpen eyes for every ⭐ favourite (round 19; see _sharpen_favourites)."""
        return ns._sharpen_favourites(progress)

    h_sharpen.click(do_sharpen_favourites, None, [h_sharpen_info])
    h_sharpen_stop.click(lambda: ns._generation_abort.set(), None, None, api_name=False)
    return {"to_png": h_png, "to_generate": h_i2i, "to_upscale": h_up}
