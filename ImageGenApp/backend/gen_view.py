"""gen_view.py — the short and the full view of the Generate tab.

Controls marked `elem_classes=["nd-more"]` belong to the full view. The stylesheet hides them (backend/theme.py), nothing is removed: every value
stays and is used, so what is hidden and switched on is named in a line above the controls. The choice is kept in the browser; until someone
chooses, a copy that has never made a picture starts with the short view and everybody else keeps the full one.
"""
from __future__ import annotations

import html

from backend.i18n import L


def switch_html(new_user: bool) -> str:
    return (f'<div id="nd-view" data-default="{"short" if new_user else "all"}">'
            f'<button type="button" data-view="short">{L("Short", "精简")}</button>'
            f'<button type="button" data-view="all">{L("All controls", "全部控件")}</button></div>')


def hidden_on(v: dict) -> list[tuple[str, str]]:
    """[(English, 中文)] of the hidden controls that change the picture now. `v`: the values by the names used in tab_generate.wire()."""
    def num(key, off):
        try:
            return float(v.get(key) if v.get(key) is not None else off)
        except (TypeError, ValueError):
            return float(off)
    out = [(f"{v.get('scheduler') or '?'}, {num('steps', 0):g} steps, CFG {num('cfg', 0):g}, {num('width', 0):g}×{num('height', 0):g}",) * 2]
    out[0] = (out[0][0], out[0][0].replace(" steps", " 步"))
    if v.get("vae") not in (None, "", "none"):
        out.append(("own VAE", "另选的 VAE"))
    n = sum(v.get(k) not in (None, "", "none") for k in ("lora2", "lora3"))
    if n:
        out.append((f"{n} more LoRA{'s' if n > 1 else ''}", f"另外 {n} 个 LoRA"))
    for key, en, zh in (("hires", "hires fix", "高清修复"), ("face", "face detail", "脸部细化"), ("hand", "hand detail", "手部细化"),
                        ("eye", "eye detail", "眼睛细化"), ("more_detail", "max detail", "最大细节"), ("freeu", "FreeU", "FreeU"),
                        ("pose", "pose control", "姿势控制")):
        if v.get(key):
            out.append((en, zh))
    for key, off, en, zh in (("pag", 0, "PAG {:g}", "PAG {:g}"), ("cfg_rescale", 0, "CFG rescale {:g}", "CFG 重缩放 {:g}"),
                             ("colour", 1, "colour {:g}", "色彩强度 {:g}"), ("variation", 0, "variation {:g}", "变化强度 {:g}"),
                             ("clip_skip", 1, "CLIP skip {:g}", "CLIP skip {:g}")):
        if num(key, off) != off:
            out.append((en.format(num(key, off)), zh.format(num(key, off))))
    return out


def note_html(v: dict) -> str:
    on = hidden_on(v)
    return ('<p style="color:#a5a3ad;font-size:13px;margin:0;">'
            + L("In use but not shown here: " + html.escape(" · ".join(e for e, _ in on)),
                "正在使用、但这里没显示：" + html.escape(" · ".join(z for _, z in on))) + "</p>")


def wire(target, controls: dict) -> None:
    import gradio as gr
    names, comps = list(controls), list(controls.values())

    def hidden_note(*values):
        return note_html(dict(zip(names, values)))

    # one endpoint for all of them; "always_last": a loaded setting changes twenty controls at once
    gr.on([c.change for c in comps], hidden_note, comps, target, queue=False, show_progress="hidden", trigger_mode="always_last", api_name=False)
    target.value = note_html({n: getattr(c, "value", None) for n, c in controls.items()})
