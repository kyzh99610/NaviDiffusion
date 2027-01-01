"""
theme.py: the look of the page (Gradio theme, stylesheet, header, page script).

A darkroom: neutral blacks, because a tinted background changes how the colours of a picture look; one accent (ember) for
the thing to press and the thing selected; the finished picture lights the space around it. The inline colours in the other
modules come from the same palette.
"""
import gradio as gr

from backend.about import version

BG, SURFACE, RAISED, LINE = "#0f0f11", "#18181b", "#26262b", "#3a3a42"
TEXT, SOFT, MUTED = "#ecebf0", "#c2c0ca", "#a5a3ad"
EMBER, EMBER_SOFT, GOLD = "#ff7a45", "#ff9a6b", "#ffc07a"

LOGO = (
    '<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><defs><linearGradient id="ndg" x1="0" y1="0" x2="1" y2="1">'
    f'<stop offset="0" stop-color="{GOLD}"/><stop offset="1" stop-color="{EMBER}"/></linearGradient></defs>'
    '<rect x="1" y="1" width="32" height="32" rx="8" fill="#211a1c" stroke="#4a3a38"/>'
    '<circle cx="22" cy="12.5" r="5" fill="url(#ndg)"/><path d="M12 29 L20 19 L24 23 L27 20 L33 27 V25 A8 8 0 0 1 25 33 H12Z" fill="#8c4a3a"/>'
    + "".join(f'<rect x="{x}" y="{y}" width="4" height="4" fill="{c}"/>' for x, y, c in (
        (5, 6, EMBER), (9, 10, GOLD), (5, 14, "#6d5bd0"), (9, 18, EMBER), (5, 22, GOLD), (13, 6, "#6d5bd0"), (13, 14, EMBER), (9, 26, "#6d5bd0")))
    + '</svg>')


def header_html(badges: str, right: str) -> str:
    return (f'<div id="nd-header">{LOGO}<span class="nd-name">Navi<b>Diffusion</b></span><span class="nd-ver">{version()}</span>{badges}'
            f'<span class="nd-right">{right}</span></div>')


def hints_button_html() -> str:
    """Shows / hides the explanations under the controls (kept in the browser)."""
    return ('<button id="nd-hints-btn" class="nd-head-btn" type="button" aria-pressed="true">'
            '<span class="ig-en">Hints</span><span class="ig-zh">说明</span></button>')


def pill(label: str, dot: str) -> str:
    return f'<span class="nd-pill" style="--dot:{dot}">{label}</span>'


def make_theme() -> gr.themes.Base:
    ember = gr.themes.Color(c50="#fff4ee", c100="#ffe4d6", c200="#ffc9b0", c300="#ffb08d", c400=EMBER_SOFT, c500=EMBER, c600="#f0622b",
                            c700="#c94a1a", c800="#9c3a16", c900="#6f2b13", c950="#3f170a", name="ember")
    ink = gr.themes.Color(c50="#fafafa", c100=TEXT, c200="#d9d7df", c300=SOFT, c400=MUTED, c500="#85838e", c600="#55545d", c700=LINE,
                          c800=RAISED, c900=SURFACE, c950=BG, name="ink")
    look = dict(
        body_background_fill=BG, body_text_color=TEXT, body_text_color_subdued=MUTED, background_fill_primary=SURFACE,
        background_fill_secondary=BG, block_background_fill=SURFACE, block_border_color="#222226", border_color_primary="#2c2c33",
        block_label_background_fill=SURFACE, block_label_text_color=MUTED, block_title_text_color=TEXT, block_info_text_color=SOFT,
        input_background_fill="#111113", input_border_color="#34343b", input_border_color_focus=EMBER, input_placeholder_color="#85838e",
        button_secondary_background_fill=RAISED, button_secondary_background_fill_hover="#313138", button_secondary_text_color=TEXT,
        button_secondary_border_color="#34343b", button_primary_background_fill=f"linear-gradient(100deg, {EMBER}, {GOLD})",
        button_primary_background_fill_hover=f"linear-gradient(100deg, {EMBER_SOFT}, #ffd09b)", button_primary_text_color="#21100a",
        checkbox_background_color="#111113", checkbox_background_color_selected=EMBER, checkbox_border_color="#55545d",
        checkbox_label_background_fill="#1f1f23", checkbox_label_background_fill_selected="#3a241b", checkbox_label_text_color=TEXT,
        checkbox_label_border_color="#2c2c33", checkbox_label_border_color_selected=EMBER, slider_color=EMBER,
        link_text_color=EMBER_SOFT, color_accent_soft="#3a241b")
    both = {**look, **{k + "_dark": v for k, v in look.items()}}
    known = set(gr.themes.Base.set.__code__.co_varnames)
    return gr.themes.Base(
        primary_hue=ember, neutral_hue=ink, radius_size=gr.themes.sizes.radius_lg,
        font=["Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "system-ui", "sans-serif"],      # plain names: local fonts, nothing is fetched
        font_mono=["Cascadia Mono", "Consolas", "monospace"],
    ).set(**{k: v for k, v in both.items() if k in known})


CSS = f"""
/* Gradio puts its own container in front of every selector: a rule written as ".gradio-container something" matches nothing */
:root {{ color-scheme: dark; }}
body, .gradio-container {{ background: {BG} !important; color: {TEXT} !important; }}
.gradio-container {{ max-width: 2200px !important; padding: 0 20px 40px !important; font-size: 15px; overflow: clip !important; }}
main.app, .gradio-container > .main {{ max-width: none !important; padding: 0 !important; }}

/* header */
#nd-header {{ display: flex; align-items: center; gap: 12px; padding: 14px 2px 10px; flex-wrap: wrap; }}
#nd-header .nd-name {{ font-size: 22px; font-weight: 400; letter-spacing: -.01em; color: {TEXT}; margin-right: 6px; }}
#nd-header .nd-name b {{ font-weight: 700; }}
#nd-header .nd-ver {{ font-size: 12.5px; color: {MUTED}; margin-right: 4px; }}
#nd-header .nd-right {{ margin-left: auto; display: flex; gap: 8px; align-items: center; }}
.nd-pill {{ display: inline-flex; align-items: center; gap: 7px; padding: 3px 11px; border-radius: 99px; background: {SURFACE};
            border: 1px solid #2c2c33; color: {SOFT}; font-size: 13px; }}
.nd-pill::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--dot); }}
.nd-head-btn, #ig-lang-btn {{ margin: 0; padding: 5px 13px; border: 1px solid #34343b; border-radius: 99px; background: {SURFACE};
            color: {SOFT}; font-size: 13px; cursor: pointer; }}
.nd-head-btn:hover, #ig-lang-btn:hover {{ border-color: {EMBER}; color: {TEXT}; }}
.nd-head-btn[aria-pressed="true"] {{ color: {EMBER_SOFT}; border-color: #6f3d2a; }}
html[data-nd-hints="off"] .info-text, html[data-nd-hints="off"] .block:has(.nd-hint) {{ display: none !important; }}

/* Generate: the short view (backend/gen_view.py) */
#nd-view {{ display: inline-flex; border: 1px solid #34343b; border-radius: 99px; overflow: hidden; }}
#nd-view button {{ padding: 5px 15px; border: 0; background: {SURFACE}; color: {SOFT}; font-size: 13px; cursor: pointer; }}
html[data-nd-view="short"] #nd-view button[data-view="short"], html:not([data-nd-view="short"]) #nd-view button[data-view="all"] {{ background: #4a2a1c !important; color: {TEXT} !important; }}
html[data-nd-view="short"] .nd-more, html:not([data-nd-view="short"]) .nd-hidden-on {{ display: none !important; }}

/* tabs */
[role="tablist"] button {{ font-size: 14.5px !important; color: {MUTED} !important; border-radius: 9px 9px 0 0; }}
[role="tablist"] button:hover {{ color: {TEXT} !important; background: {SURFACE} !important; }}
[role="tablist"] button[aria-selected="true"] {{ color: {TEXT} !important; font-weight: 600; border-bottom: 2px solid {EMBER} !important; }}
[role="tablist"] button[aria-selected="true"]::after {{ background: {EMBER} !important; }}

/* controls */
.block:has(> .html-container > .prose:empty) {{ display: none !important; }}   /* an empty message box takes no room */
textarea, input[type=text], input[type=number] {{ color: {TEXT} !important; }}
textarea:focus, input:focus {{ box-shadow: 0 0 0 3px #ff7a4530 !important; }}
[data-testid="block-info"], span.info {{ font-size: 13.5px !important; color: {TEXT} !important; font-weight: 550; }}
.info-text {{ font-size: 12.5px !important; color: {MUTED} !important; }}
input[type=range] {{ --neutral-200: {LINE}; min-width: 0 !important; }}   /* the empty part of a slider; it may shrink with its box */
.block:has(input[type=range]) {{ overflow: hidden !important; }}
.block:has(input[type=range]) .head {{ flex-wrap: wrap; gap: 4px; }}
button.label-wrap {{ gap: 8px; font-weight: 550; padding: 9px 0 !important; margin-top: -9px !important; }}   /* the clickable strip was 20 px high */
button.label-wrap:not(.open) {{ margin-bottom: -9px !important; }}
button.label-wrap.open {{ margin-bottom: 0 !important; }}
/* a long file name in a dropdown ran under the arrow */
.secondary-wrap > input[role=combobox] {{ padding-right: 24px !important; text-overflow: ellipsis; }}
.empty.wrap > div {{ color: {MUTED} !important; }}
code {{ overflow-wrap: anywhere; }}
button.label-wrap > span:first-child {{ text-align: left; }}
/* a wrapped title: the arrow stretched to its height and, rotated, stuck out (a stray scrollbar) */
button.label-wrap > .icon {{ align-self: center; flex: none; color: {MUTED}; }}
button.label-wrap.open > .icon {{ color: {EMBER_SOFT}; }}
a {{ color: {EMBER_SOFT}; text-decoration: underline; }}
.prose td, .prose th {{ border-color: {LINE} !important; }}
hr {{ border-color: #2c2c33 !important; margin: 4px 0 !important; }}

/* Generate stays in reach while the long column of controls scrolls */
#gen-bar {{ position: sticky; top: 8px; bottom: 8px; z-index: 50; padding: 8px; margin: 0 -8px; border-radius: 16px;
            background: #0f0f11e6; backdrop-filter: blur(8px); }}
#gen-btn, #simple-go {{ font-size: 17px !important; font-weight: 700 !important; border: 0 !important; box-shadow: 0 6px 26px #ff7a4538; }}
#gen-btn:hover, #simple-go:hover {{ box-shadow: 0 8px 34px #ff7a4560; }}
#gen-btn:active, #simple-go:active {{ transform: translateY(1px); }}

/* the canvas: in view all the time, as tall as the window, lit by the picture itself */
.nd-canvas-col {{ position: sticky; top: 8px; align-self: flex-start; isolation: isolate; }}
.nd-canvas-col::before {{ content: ""; position: absolute; inset: -10px; z-index: -1; border-radius: 40px; background: var(--nd-ambient, none) center / cover;
            filter: blur(60px) saturate(1.5); opacity: 0; transition: opacity 1.2s ease; pointer-events: none; }}
.nd-canvas-col.nd-lit::before {{ opacity: .42; }}
.nd-canvas {{ height: calc(100vh - var(--nd-below, 150px)) !important; min-height: 420px; background: #0a0a0bd9 !important; border: 1px solid #ffffff14 !important; }}
.nd-canvas .gallery-container, .nd-canvas .grid-wrap {{ height: 100% !important; max-height: none !important; }}
.nd-canvas .grid-wrap {{ overflow-y: auto !important; }}
/* one picture: all of it, as large as the canvas allows */
.nd-canvas .grid-container:has(> .gallery-item:only-child) {{ height: 100%; padding: 0 !important; grid-template-rows: 100%; }}
.nd-canvas .gallery-item:only-child, .nd-canvas .gallery-item:only-child > button {{ width: 100%; height: 100%; aspect-ratio: auto; border: 0; background: none; box-shadow: none; }}
.nd-canvas .gallery-item:only-child img {{ width: 100%; height: 100%; object-fit: contain; }}
.nd-canvas-col.nd-lit .nd-canvas > label, .nd-canvas-col.nd-lit .nd-canvas [data-testid="block-label"] {{ display: none; }}
.nd-canvas .empty {{ flex-direction: column; gap: 14px; color: {MUTED};
            background: radial-gradient(circle at 50% 46%, #ff7a451f, transparent 46%); }}
.nd-canvas .empty::after {{ content: "Your picture appears here"; font-size: 15px; }}
html[data-ig-lang="zh"] .nd-canvas .empty::after {{ content: "图片会出现在这里" !important; }}   /* Gradio adds a stronger scoped copy of every rule: the English one won */
.nd-canvas .empty svg {{ width: 34px; height: 34px; color: {EMBER_SOFT}; }}

#simple-canvas {{ --nd-below: 260px; }}
/* keyboard users can see where the focus is */
:focus-visible {{ outline: 2px solid {GOLD} !important; outline-offset: 2px !important; }}
@media (max-width: 900px) {{ .nd-canvas-col {{ position: static; }} .nd-canvas {{ height: 70vh !important; }} }}
/* touch: iOS zooms the page into a text box smaller than 16px, and a finger needs a taller button */
@media (pointer: coarse) {{
  input:not([type="range"]):not([type="checkbox"]):not([type="radio"]), textarea {{ font-size: 16px !important; }}
  button:not([role="tab"]):not(.reset-button) {{ min-height: 36px; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation-duration: .01ms !important; animation-iteration-count: 1 !important;
                           transition-duration: .01ms !important; scroll-behavior: auto !important; }}
}}
"""

# run once when the page loads
JS = """
() => {
  // Hints: the explanations under the controls, on or off (this browser remembers)
  const KEY = 'nd-hints';
  const setHints = (on) => {
    document.documentElement.setAttribute('data-nd-hints', on ? 'on' : 'off');
    const b = document.getElementById('nd-hints-btn');
    if (b) b.setAttribute('aria-pressed', on ? 'true' : 'false');
  };
  setHints(localStorage.getItem(KEY) !== 'off');
  document.addEventListener('click', (e) => {
    if (!e.target.closest || !e.target.closest('#nd-hints-btn')) return;
    const on = document.documentElement.getAttribute('data-nd-hints') === 'off';
    localStorage.setItem(KEY, on ? 'on' : 'off');
    setHints(on);
  });
  // Generate's short / full view (this browser remembers; before that the server's suggestion counts, once its tab is drawn)
  const VIEW = 'nd-view';
  const setView = (v) => document.documentElement.setAttribute('data-nd-view', v);
  const startView = () => {
    const v = localStorage.getItem(VIEW), s = document.getElementById('nd-view');
    if (v || s) { setView(v || s.dataset.default); return true; }
    return false;
  };
  if (!startView()) {
    const o = new MutationObserver(() => { if (startView()) o.disconnect(); });
    o.observe(document.body, { subtree: true, childList: true });
  }
  document.addEventListener('click', (e) => {
    const b = e.target.closest && e.target.closest('#nd-view button');
    if (!b) return;
    localStorage.setItem(VIEW, b.dataset.view);
    setView(b.dataset.view);
  });
  // Ambient light: the shown picture, blurred, behind the canvas
  let waiting = false;
  const light = () => {
    waiting = false;
    document.querySelectorAll('.nd-canvas-col').forEach((col) => {
      const img = col.querySelector('.nd-canvas img');
      const src = img ? img.src : '';
      if (src === (col.__ndSrc || '')) return;
      col.__ndSrc = src;
      if (src) col.style.setProperty('--nd-ambient', 'url("' + src.replace(/["\\\\\\n]/g, encodeURIComponent) + '")');
      col.classList.toggle('nd-lit', !!src);
    });
  };
  new MutationObserver(() => { if (!waiting) { waiting = true; setTimeout(light, 200); } })
    .observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ['src'] });
}
"""
