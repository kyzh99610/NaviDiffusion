"""
tab_civitai.py: the Civitai Hub tab: search, details, downloads.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr

from backend.i18n import T          # 中文 / English (backend/i18n.py)


def build_tab(ns, model_dd, lora_dd, vae_dd, more_lora_dds=()):

    with gr.Tab("🌐 Civitai Hub"):
        gr.HTML(
            '<p style="color:#a5a3ad;font-size:13px;">'
            'Browse and download Stable Diffusion models and LoRAs from Civitai. '
            'An API key is required for NSFW content and higher download speeds.</p>'
        )

        with gr.Row():
            search_box  = gr.Textbox(label="Name search", placeholder=T("Words from the model's name or description", "模型名称或描述里的词"), scale=3)
            tag_box     = gr.Textbox(label="Tag", placeholder=T("soft lighting, smile, cherry blossoms", "soft lighting, smile, cherry blossoms（标签要用英文）"), scale=2,
                                     info=T("Searches Civitai's tags, which is how most models are filed.", "按 Civitai 的标签搜索，大多数模型是按标签归类的。"))
            search_btn  = gr.Button("🔍 Search", variant="primary", scale=1)
        with gr.Row():
            type_dd     = gr.Dropdown(
                ["Checkpoint", "LoRA", "LoCon / LyCORIS", "DoRA", "TextualInversion", "VAE", "Upscaler", "All"],
                value="LoRA", label="Type", scale=1,
                info=T("LoRA = ordinary LoRAs. LoCon / LyCORIS = most SDXL and Illustrious style LoRAs.", "LoRA = 普通 LoRA。LoCon / LyCORIS = 大多数 SDXL、Illustrious 风格 LoRA。"),
            )
            sort_dd     = gr.Dropdown(
                ["Most Downloaded", "Highest Rated", "Newest"],
                value="Most Downloaded", label="Sort", scale=1,
                info=T("How Civitai orders the results.", "Civitai 搜索结果的排序方式。"),
            )
            base_dd     = gr.Dropdown(
                ["", "SD 1.5", "SDXL 1.0", "SD 2.1", "Pony", "Illustrious", "NoobAI", "Flux.1 D", "Flux.1 S"],
                value="", label="Base Model", scale=1,
                info=T("Only models for this base. Empty = all.", "只看这种底模的模型。留空 = 全部。"),
            )
            nsfw_dd     = gr.Dropdown(
                ["SFW only", "R18+ / NSFW", "Explicit (XXX)"],
                value="SFW only", label="Content", scale=1,
                info=T("Adult (R18 / explicit) results need a Civitai API key, set below.", "要看成人（R18 / 露骨）结果，需要在下面填 Civitai API 密钥。"),
            )

        with gr.Row():
            api_key_box = gr.Textbox(
                label="Civitai API Key (required for NSFW/explicit content)",
                # never put the stored key into the component: Gradio serves every value in /config
                placeholder=(T("●●● key saved — paste a new one to replace it, or type clear", "●●● 密钥已保存 — 粘贴新的可替换，输入 clear 可删除")
                             if ns.CIVITAI_API_KEY else T("Paste your key from civitai.com/user/account → API Keys…", "粘贴你在 civitai.com/user/account → API Keys 里的密钥…")),
                type="password",
                value="",
                scale=5,
            )
            api_key_btn = gr.Button("Set Key", scale=1)
        api_key_status = gr.HTML("")

        # Results grid: 4 columns × 5 rows = 20 cards, each with a Select button
        cards = []
        card_btns = []
        for _row in range(5):
            with gr.Row():
                for _col in range(4):
                    with gr.Column(scale=1):
                        cards.append(gr.HTML(""))
                        card_btns.append(gr.Button("📥 Select", size="sm", variant="secondary", visible=False))

        # Pagination controls
        with gr.Row():
            prev_page_btn = gr.Button("◀ Previous Page", size="sm", scale=1, interactive=False)
            with gr.Column(scale=2):
                page_label = gr.HTML('<p style="text-align:center;color:#a5a3ad;font-size:13px;">Page 1</p>')
            next_page_btn = gr.Button("Next Page ▶", size="sm", scale=1, interactive=False)

        gr.Markdown("---")

        # Model detail + version selector— shown after clicking Select on a card
        with gr.Row():
            with gr.Column(scale=2):
                detail_html  = gr.HTML('<p style="color:#a5a3ad;font-size:13px;">Click <b>📥 Select</b> on any card above to load details and choose a version to download.</p>')
            with gr.Column(scale=1):
                version_dd   = gr.Dropdown([""], label="Version", value="", interactive=True)
                dl_btn       = gr.Button("⬇ Download Selected Version", variant="primary")
                dl_status    = gr.HTML("")
                dl_progress  = gr.Slider(0, 1, value=0, label="Download Progress", interactive=False)

        # Model index picker (hidden state to track which card was clicked)
        selected_idx = gr.State(value=-1)

    # ── Search callback ────────────────────────────────────────────────────────
    # Civitai API type values differ from display labels
    _CIVITAI_TYPE = {
        "LoRA": "LORA",
        "LoCon / LyCORIS": "LoCon",
        "TextualInversion": "TextualInversion",
        "All": "",
    }

    def _render_page():
        """Render the current page of _search_all_results into card HTML + pagination."""
        start = ns._search_page * ns._RESULTS_PER_PAGE
        end = start + ns._RESULTS_PER_PAGE
        ns._search_results = ns._search_all_results[start:end]
        total_pages = max(1, -(-len(ns._search_all_results) // ns._RESULTS_PER_PAGE))  # ceil div

        html_updates = []
        btn_updates  = []
        for i in range(ns._RESULTS_PER_PAGE):
            if i < len(ns._search_results):
                html_updates.append(gr.update(value=ns.civitai.format_model_card(ns._search_results[i])))
                btn_updates.append(gr.update(visible=True))
            else:
                html_updates.append(gr.update(value=""))
                btn_updates.append(gr.update(visible=False))

        if ns._search_all_results:
            page_html = (
                f'<p style="text-align:center;color:#a5a3ad;font-size:13px;">'
                f'Page {ns._search_page + 1} / {total_pages}'
                f' &nbsp;({len(ns._search_all_results)} results total)</p>'
            )
        else:
            page_html = (
                '<p style="text-align:center;color:#f5c6a0;font-size:13px;">'
                'No models found — try fewer or different words, another type / base model, '
                'or a wider content rating.</p>'
            )
        prev_upd = gr.update(interactive=(ns._search_page > 0))
        next_upd = gr.update(interactive=(ns._search_page < total_pages - 1))

        return html_updates + btn_updates + [page_html, prev_upd, next_upd]

    def do_search(query, tag, model_type, sort, base_model, nsfw_filter):
        nsfw     = nsfw_filter in ("R18+ / NSFW", "Explicit (XXX)")
        api_type = _CIVITAI_TYPE.get(model_type, model_type)
        q        = query.strip()
        t        = tag.strip()

        # Fetch up to 100 results from Civitai API
        common = dict(model_type=api_type, sort=sort, base_model=base_model,
                      limit=100, nsfw=nsfw)

        try:
            seen: dict[int, dict] = {}

            # ── Call 1: name/description search (+ explicit tag filter if set) ──
            data1 = ns.civitai.search_models(query=q, tag=t, **common)
            for item in data1.get("items", []):
                seen[item["id"]] = item
            total = data1.get("metadata", {}).get("totalItems", 0)

            # ── Call 2: treat the name query as a tag search too ──────────────
            if q and not t:
                try:
                    data2 = ns.civitai.search_models(query="", tag=q, **common)
                    for item in data2.get("items", []):
                        if item["id"] not in seen:
                            seen[item["id"]] = item
                    total = max(total, data2.get("metadata", {}).get("totalItems", 0))
                except Exception:
                    pass

        except Exception as e:
            err = (f'<p style="text-align:center;color:#f38ba8;font-size:13px;">❌ Civitai search failed: '
                   f'{html.escape(ns._civ_scrub(e))}<br>Check your internet connection (or try again — '
                   f'Civitai is sometimes slow).</p>')
            return ([gr.update(value="")] * ns._RESULTS_PER_PAGE + [gr.update(visible=False)] * ns._RESULTS_PER_PAGE
                    + [err, gr.update(interactive=False), gr.update(interactive=False)])

        # Enforce the filters here too: Civitai has changed which parameter names it honours
        # before (type= → types=), and an ignored filter shouldn't leak other kinds of models in.
        if api_type:
            seen = {k: v for k, v in seen.items() if v.get("type") == api_type}
        if base_model:
            seen = {k: v for k, v in seen.items()
                    if any(mv.get("baseModel") == base_model for mv in (v.get("modelVersions") or []))}

        # Sort merged pool according to user's chosen sort order
        if sort == "Highest Rated":
            merged = sorted(seen.values(),
                            key=lambda x: (x.get("stats") or {}).get("thumbsUpCount") or 0,
                            reverse=True)
        elif sort == "Newest":
            merged = sorted(seen.values(),
                            key=lambda x: x.get("publishedAt") or "",
                            reverse=True)
        else:
            merged = sorted(seen.values(),
                            key=lambda x: (x.get("stats") or {}).get("downloadCount") or 0,
                            reverse=True)

        ns._search_all_results = merged
        ns._search_page = 0
        return _render_page()

    def do_next_page():
        # the button is disabled on the last page, but an API call or a quick double click came through: "Page 2 / 1" with empty cards
        ns._search_page = min(ns._search_page + 1, max(0, (len(ns._search_all_results) - 1) // ns._RESULTS_PER_PAGE))
        return _render_page()

    def do_prev_page():
        ns._search_page = max(0, ns._search_page - 1)
        return _render_page()

    _page_outputs = cards + card_btns + [page_label, prev_page_btn, next_page_btn]

    search_btn.click(
        do_search,
        [search_box, tag_box, type_dd, sort_dd, base_dd, nsfw_dd],
        _page_outputs,
    )
    next_page_btn.click(do_next_page, [], _page_outputs)
    prev_page_btn.click(do_prev_page, [], _page_outputs)

    def do_set_api_key(key):
        k = (key or "").strip()
        if not k:        # the box is empty by design (the saved key isn't shown): keep it
            return ('<p style="color:#a5a3ad;">No new key entered — the saved key (if any) stays. '
                    'Type <code>clear</code> to remove it.</p>')
        if k.lower() == "clear":
            ns.civitai.set_api_key("")
            ns._persist_key("civitai", "")
            os.environ.pop("CIVITAI_API_KEY", None)
            return '<p style="color:#a5a3ad;">API key removed.</p>'
        ns.civitai.set_api_key(k)
        ns._persist_key("civitai", k)
        os.environ["CIVITAI_API_KEY"] = k
        return '<p style="color:#a6e3a1;">✅ API key saved (persists across restarts) — NSFW/explicit results unlocked.</p>'

    api_key_btn.click(do_set_api_key, [api_key_box], [api_key_status])

    # ── Card select callbacks ─────────────────────────────────────────────────
    def _make_card_select(idx: int):
        def on_select():
            if idx >= len(ns._search_results):
                return (
                    '<p style="color:#a5a3ad;">No model at this index.</p>',
                    gr.update(choices=[], value=None),
                )
            ns._current_model = ns._search_results[idx]
            choices = ns.civitai.get_version_choices(ns._current_model)
            label_choices = [f"{v} (id={vid})" for v, vid in choices]
            detail = ns.civitai.format_model_card(ns._current_model)
            return detail, gr.update(choices=label_choices, value=label_choices[0] if choices else "")
        return on_select

    for i, btn in enumerate(card_btns):
        btn.click(_make_card_select(i), [], [detail_html, version_dd])

    # ── Download callback ─────────────────────────────────────────────────────
    def do_download(version_label, current_ckpt=None, progress=gr.Progress()):
        _no_update = (gr.update(), gr.update(), gr.update())
        if ns._current_model is None:
            return ('<p style="color:#f38ba8;">Select a model first.</p>', gr.update(value=0), *_no_update,
                    *[gr.update()] * len(more_lora_dds))
        if not version_label:
            return ('<p style="color:#f38ba8;">Select a version.</p>', gr.update(value=0), *_no_update,
                    *[gr.update()] * len(more_lora_dds))

        try:
            # Extract version id from label "(id=12345)"
            vid = int(version_label.split("id=")[-1].rstrip(")"))
        except Exception:
            return ('<p style="color:#f38ba8;">Could not parse version id.</p>', gr.update(value=0), *_no_update,
                    *[gr.update()] * len(more_lora_dds))

        try:
            version_data = ns.civitai.get_model_version(vid)
        except Exception as e:
            return (f'<p style="color:#f38ba8;">API error: {html.escape(ns._civ_scrub(e))}</p>', gr.update(value=0),
                    *_no_update,
                    *[gr.update()] * len(more_lora_dds))

        def prog_cb(pct, msg):
            progress(pct, desc=msg)

        ok, result = ns.civitai.download_model_version(ns._current_model, version_data, prog_cb)

        if ok:
            fname = Path(result).name
            folder = Path(result).parent.name
            companions = getattr(ns.civitai, "last_companion_embeddings", [])
            msg = (
                f'<p style="color:#a6e3a1;">✅ Downloaded: {fname}<br>'
                f'Saved to: <code>{folder}/</code></p>'
            )
            if Path(result).parent.parent.name == "other":
                msg += ('<p style="color:#f9e2af;font-size:13px;margin-top:4px;">'
                        "This type isn't used by NaviDiffusion — it's kept in "
                        f'<code>models/other/{folder}/</code> for other tools.</p>')
            if companions:
                emb_list = ", ".join(f"<code>{n}</code>" for n in companions)
                msg += (
                    f'<p style="color:#89dceb;font-size:13px;margin-top:4px;">'
                    f'📎 Companion embeddings ({len(companions)}): {emb_list}<br>'
                    f'Saved to: <code>embeddings/</code> — auto-loaded when generating.</p>'
                )
            # Auto-refresh Generate tab dropdowns
            _ck = ns._refresh_checkpoints()
            model_upd = gr.update(choices=_ck)
            # First local checkpoint (or the picker still on an HF default)? Select it.
            if (str(Path(result)) in {v for _, v in _ck}
                    and not (current_ckpt and Path(str(current_ckpt)).is_file())):
                model_upd = gr.update(choices=_ck, value=str(Path(result)))
                msg += ('<p style="color:#ff9a6b;font-size:13px;margin-top:4px;">'
                        'Selected as the checkpoint on the 🎨 Generate tab.</p>')
            lora_upd  = gr.update(choices=ns._lora_choices())
            vae_upd   = gr.update(choices=["none"] + ns.list_vaes())
        else:
            msg = f'<p style="color:#f38ba8;">❌ {result}</p>'
            model_upd = gr.update()
            lora_upd  = gr.update()
            vae_upd   = gr.update()

        return (msg, gr.update(value=1.0 if ok else 0.0), model_upd, lora_upd, vae_upd,
                *[lora_upd] * len(more_lora_dds))

    dl_btn.click(do_download, [version_dd, model_dd],
                 [dl_status, dl_progress, model_dd, lora_dd, vae_dd, *more_lora_dds])
