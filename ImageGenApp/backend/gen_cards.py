"""
gen_cards.py: character cards on the Generate tab: load / save / build / identity, and the outfit batch.
Called from tab_generate.build_tab: `ns` is the app module, `ui` holds what the tab has built so far (its controls and helpers, by name).
"""
from __future__ import annotations

import html
import json as _json
from pathlib import Path

import gradio as gr


def wire_cards(ns, ui):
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
    ui.card_dd.input(on_card_pick, [ui.card_dd], [ui.outfit_dd, ui.card_name_txt, ui.card_status])
    ui.card_load_btn.click(
        do_card_load,
        [ui.card_dd, ui.outfit_dd, ui.card_scene_txt, ui.neg_prompt_txt, ui.model_dd],
        [ui.model_dd, ui.vae_dd, ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2, ui.lora_dd3, ui.lora_weight3,
         ui.prompt_txt, ui.neg_prompt_txt, ui.width_sl, ui.height_sl, ui.cfg_sl, ui.steps_sl, ui.scheduler_dd, ui.clip_skip_rb,
         ui.pag_sl, ui.cfg_rescale_sl, ui.freeu_cb, ui.fd_cb, ui.fd_denoise_sl, ui.hd_cb, ui.hd_denoise_sl, ui.ed_cb, ui.ed_denoise_sl, ui.cs_sl,
         ui.card_status])
    ui.card_profile_btn.click(
        do_card_profile,
        [ui.card_dd, ui.model_dd, ui.vae_dd, ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2, ui.lora_dd3, ui.lora_weight3,
         ui.neg_prompt_txt, ui.width_sl, ui.height_sl, ui.cfg_sl, ui.steps_sl, ui.scheduler_dd, ui.clip_skip_rb,
         ui.pag_sl, ui.freeu_cb, ui.cfg_rescale_sl, ui.fd_cb, ui.fd_denoise_sl, ui.hd_cb, ui.hd_denoise_sl, ui.ed_cb, ui.ed_denoise_sl, ui.cs_sl],
        [ui.card_status])
    ui.card_save_btn.click(
        do_card_save,
        [ui.card_name_txt, ui.model_dd, ui.vae_dd, ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2, ui.lora_dd3, ui.lora_weight3,
         ui.prompt_txt, ui.neg_prompt_txt, ui.width_sl, ui.height_sl, ui.cfg_sl, ui.steps_sl, ui.scheduler_dd, ui.clip_skip_rb],
        [ui.card_dd, ui.outfit_dd, ui.card_status])
    ui.card_ident_btn.click(do_card_identity, [ui.card_dd, ui.card_ident_files], [ui.card_status])
    ui.card_build_btn.click(do_card_build, [ui.card_name_txt, ui.lora_dd, ui.lora_weight, ui.model_dd],
                         [ui.card_dd, ui.outfit_dd, ui.card_name_txt, ui.card_status])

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
        ok, status = ui._ensure_model(model_path, vae_path, progress)
        if not ok:
            yield [gr.update(), status if isinstance(status, str) else "", keep, keep, status, keep]
            return
        err = ui._sync_loras([(lora1, w1), (lora2, w2), (lora3, w3)], progress)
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
                    imgs, info, _ = ui.do_generate(p, neg_prompt, scheduler, steps, cfg, width, height, 1, s_, None,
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
        yield [shown, msg, shown, [cell_seeds[0] if cell_seeds else base] + cell_seeds, status, ui._active_loras_html()]

    ui.card_batch_btn.click(
        lambda: (None, 0), None, [ui.selected_gallery_image, ui.selected_idx_state],
    ).then(
        do_card_batch, [ui.card_dd, ui.card_scene_txt, ui.card_batch_seeds, ui.card_batch_resume] + ui._gen_inputs,
        [ui.output_gallery, ui.gen_info, ui.last_generated_images, ui.last_seed_state, ui.model_status, ui.active_loras_html],
    )
    return _eye_style_now
