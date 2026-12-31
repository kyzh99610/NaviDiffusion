"""
gen_text.py: the helpers around the prompt boxes of the Generate tab: token counter, tidy, keyword chips, trigger words, presets, saved prompts.
Called from tab_generate.build_tab: `ns` is the app module, `ui` holds what the tab has built so far (its controls and helpers, by name).
"""
from __future__ import annotations

import html
import threading

import gradio as gr


def wire_prompt_tools(ns, ui):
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

    _tok_in = [ui.prompt_txt, ui.neg_prompt_txt, ui.lora_dd, ui.lora_dd2, ui.lora_dd3]
    for _t in _tok_in:
        _t.change(on_prompt_tokens, _tok_in, [ui.token_html], queue=False, trigger_mode="always_last")

    def do_tidy(pos, neg):
        new_pos, d1 = ns.tidy_prompt(pos or "")
        new_neg, d2 = ns.tidy_prompt(neg or "")
        merged = d1 + [f"(neg) {d}" for d in d2]
        note = ('<p style="font-size:13px;color:#a6e3a1;margin:2px 0;">🧹 Merged: '
                + html.escape("; ".join(merged)) + "</p>") if merged else \
            '<p style="font-size:13px;color:#a5a3ad;margin:2px 0;">🧹 No duplicate tags.</p>'
        return new_pos, new_neg, ns.token_report_html(new_pos, new_neg, _tokenizer()) + note
    ui.tidy_btn.click(do_tidy, [ui.prompt_txt, ui.neg_prompt_txt], [ui.prompt_txt, ui.neg_prompt_txt, ui.token_html],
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
    _kw_in = [ui.model_dd, ui.lora_dd, ui.lora_dd2, ui.lora_dd3]
    for _c in _kw_in:
        _c.change(on_keywords, _kw_in, [ui.kw_ds, ui.kw_tags_state, ui.kw_note, ui.kw_core_btn])

    def on_keyword_click(idx, tags, pos):
        if idx is None or not tags or not 0 <= idx < len(tags):
            return gr.update()
        tag, front = tags[idx]
        # trigger words / creator prompts go right after the quality tags (the first chunk
        # steers the image most); ordinary tags are merged in at the end
        return ns.insert_after_quality(pos or "", tag) if front else ns.merge_prompts(pos or "", tag)

    ui.kw_ds.click(on_keyword_click, [ui.kw_ds, ui.kw_tags_state, ui.prompt_txt], [ui.prompt_txt])

    def do_core_tags(pos, l1, l2, l3):
        add = []
        for v in (l1, l2, l3):
            kw = ns.lora_keywords(v) if v and v != "none" else None
            if kw:
                add += kw.core()
        return ns.insert_after_quality(pos or "", ", ".join(add)) if add else gr.update()
    ui.kw_core_btn.click(do_core_tags, [ui.prompt_txt, ui.lora_dd, ui.lora_dd2, ui.lora_dd3], [ui.prompt_txt])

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

    ui.fetch_triggers_btn.click(
        do_fetch_triggers,
        [ui.model_dd, ui.lora_dd],
        [ui.fetch_triggers_status, ui.triggers_html],
    ).then(on_keywords, [ui.model_dd, ui.lora_dd, ui.lora_dd2, ui.lora_dd3],
           [ui.kw_ds, ui.kw_tags_state, ui.kw_note, ui.kw_core_btn])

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

    ui.preset_replace_btn.click(do_replace_preset, [ui.preset_dd],
                             [ui.prompt_txt, ui.neg_prompt_txt, ui.steps_sl, ui.cfg_sl, ui.width_sl, ui.height_sl])
    ui.preset_append_btn.click(do_append_preset,  [ui.preset_dd, ui.prompt_txt, ui.neg_prompt_txt], [ui.prompt_txt, ui.neg_prompt_txt])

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

    ui.user_load_btn.click(do_load_user_preset, [ui.user_preset_dd], [ui.prompt_txt, ui.user_preset_status])
    ui.user_save_btn.click(do_save_user_preset, [ui.user_preset_name, ui.prompt_txt], [ui.user_preset_dd, ui.user_preset_status])
    ui.user_delete_btn.click(do_delete_user_preset, [ui.user_preset_dd], [ui.user_preset_dd, ui.user_preset_status])


def wire_tag_tools(ns, ui):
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

    ui.spell_btn.click(do_fix_spellings, [ui.prompt_txt, ui.neg_prompt_txt], [ui.prompt_txt, ui.neg_prompt_txt, ui.gen_info])

    ui.prompt_txt.input(do_tag_suggest, [ui.prompt_txt], [ui.tag_ac_ds, ui.tag_ac_state],
                     trigger_mode="always_last", show_progress="hidden")
    ui.tag_ac_ds.click(do_tag_complete, [ui.prompt_txt, ui.tag_ac_ds, ui.tag_ac_state], [ui.prompt_txt, ui.tag_ac_ds, ui.tag_ac_state])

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

    ui.wc_ds.click(do_wc_add, [ui.prompt_txt, ui.wc_ds, ui.wc_names_state], [ui.prompt_txt])
    ui.wc_preview_btn.click(do_wc_preview, [ui.prompt_txt, ui.neg_prompt_txt], [ui.wc_preview_html])
    ui.wc_refresh_btn.click(do_wc_refresh, [], [ui.wc_ds, ui.wc_names_state])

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

    ui.tag_i2i_btn.click(do_interrogate, [ui.init_image, ui.prompt_txt, ui.tag_thr_sl], [ui.prompt_txt, ui.tag_i2i_html])
