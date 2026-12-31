"""
gen_settings.py: the Generate tab's saved settings, and an img2img picture bringing back how it was made.
Called from tab_generate.build_tab: `ns` is the app module, `ui` holds what the tab has built so far (its controls and helpers, by name).
"""
from __future__ import annotations

import html
import json as _json
import os
import re
from pathlib import Path

import gradio as gr


def wire_saved_settings(ns, ui):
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

    _settings_extra = [ui.clip_skip_rb, ui.var_seed_num, ui.var_strength_sl, ui.hires_cb, ui.hires_scale_sl, ui.hires_denoise_sl,
                       ui.hires_steps_sl, ui.hires_up_dd, ui.fd_cb, ui.fd_denoise_sl, ui.fd_mode_rb, ui.fd_prompt_txt,
                       ui.pag_sl, ui.freeu_cb, ui.cfg_rescale_sl, ui.hd_cb, ui.hd_denoise_sl, ui.ed_cb, ui.ed_denoise_sl, ui.md_cb, ui.cs_sl, ui.pc_cb, ui.pc_pose_dd, ui.pc_str_sl, ui.pc_model_dd, ui.pc_legs_cb, ui.pc_type_rd, ui.polish_dd]
    ui.settings_save_btn.click(
        do_save_settings,
        [ui.prompt_txt, ui.neg_prompt_txt, ui.scheduler_dd, ui.steps_sl, ui.cfg_sl,
         ui.width_sl, ui.height_sl, ui.batch_sl, ui.seed_num, ui.settings_name_txt,
         ui.model_dd, ui.vae_dd, ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2, ui.lora_dd3, ui.lora_weight3, ui.auto_quality_cb,
         ui.selected_gallery_image, ui.last_generated_images, *_settings_extra],
        [ui.settings_dd, ui.settings_status],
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

    ui.settings_dd.change(on_settings_pick, [ui.settings_dd], [ui.settings_preview])

    def on_settings_card(name):
        """What the picked setting will do, in plain words (backend/settings_info.py): model, recipe, Polish, passes, wildcards, time."""
        from backend import settings_info as _SI
        sname = ns._settings_name(name) if name else ""
        d = _SI.read(ns.SETTINGS_DIR, sname)
        if not d:
            return ""
        meas = _SI.measured_seconds([ns.SETTINGS_DIR / "loop", ns.OUTPUTS_DIR / "loop"]).get(sname)
        return _SI.card_html(sname, d, [n for n, _ in ns.list_checkpoints()], [n for n, _ in ns.list_loras()], meas)

    ui.settings_dd.change(on_settings_card, [ui.settings_dd], [ui.settings_card], api_name=False)
    ui.settings_load_btn.click(
        do_load_settings,
        [ui.settings_dd],
        [ui.prompt_txt, ui.neg_prompt_txt, ui.scheduler_dd, ui.steps_sl, ui.cfg_sl,
         ui.width_sl, ui.height_sl, ui.batch_sl, ui.seed_num, ui.model_dd,
         ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2, ui.lora_dd3, ui.lora_weight3, ui.vae_dd, ui.auto_quality_cb,
         *_settings_extra, ui.settings_status],
    )


def wire_i2i_restore(ns, ui):
    # ── Dropping an image into img2img brings back how it was made ───────────
    _restore_outputs = [ui.prompt_txt, ui.neg_prompt_txt, ui.scheduler_dd, ui.steps_sl, ui.cfg_sl, ui.width_sl, ui.height_sl,
                        ui.batch_sl, ui.seed_num, ui.model_dd, ui.vae_dd, ui.lora_dd, ui.lora_weight, ui.lora_dd2, ui.lora_weight2,
                        ui.lora_dd3, ui.lora_weight3, ui.strength_sl, ui.use_i2i_cb, ui.i2i_restore_html,
                        ui.clip_skip_rb, ui.var_seed_num, ui.var_strength_sl, ui.hires_cb, ui.hires_scale_sl,
                        ui.hires_denoise_sl, ui.hires_steps_sl, ui.hires_up_dd, ui.fd_cb, ui.fd_denoise_sl, ui.fd_mode_rb,
                        ui.fd_prompt_txt, ui.pag_sl, ui.freeu_cb, ui.cfg_rescale_sl, ui.hd_cb, ui.hd_denoise_sl, ui.ed_cb, ui.ed_denoise_sl, ui.md_cb, ui.cs_sl, ui.pc_cb, ui.pc_pose_dd, ui.pc_str_sl, ui.pc_model_dd, ui.pc_legs_cb, ui.pc_type_rd, ui.polish_dd, ui.recreate_btn]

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
        i_note = _restore_outputs.index(ui.i2i_restore_html)
        outs[i_note] = outs[i_note] + extra
        scene = re.sub(r"[^\w\- ]+", " ", str(rec.get("scene") or hit["name"])).strip().replace("_", " ")[:50]
        return outs + [f"fork/{scene}" if scene else gr.update()]

    # the dropped file's own name lives only in the browser (Gradio's PIL value has lost it): the js runs before on_i2i_manifest
    # and hands it over as the second input (a js-only step does not trigger a following .then in Gradio)
    ui.init_image.upload(on_i2i_drop, [ui.init_image, ui.restore_cb], _restore_outputs).then(
        on_i2i_manifest, [ui.init_image, ui.i2i_name_tb, ui.restore_cb], _restore_outputs + [ui.settings_name_txt], api_name=False,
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
    ui.model_dd.change(on_model_pick, [ui.model_dd, ui.width_sl, ui.height_sl], [ui.width_sl, ui.height_sl])
    # Matching LoRAs first in all three slots (selected values are kept)
    ui.model_dd.change(lambda m: (gr.update(choices=ns._lora_choices(m)),) * 3,
                    [ui.model_dd], [ui.lora_dd, ui.lora_dd2, ui.lora_dd3], queue=False)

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
    ui.open_outputs_btn.click(do_open_outputs, [ui.selected_gallery_image, ui.last_generated_images], ui.gal_status)
