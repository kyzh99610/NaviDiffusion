"""
help_content.py — Bilingual (EN/中文) Help tab for NaviDiffusion.

All Chinese translations use terminology established by the Chinese SD/AI community
(Bilibili, Civitai CN, LiblibAI, etc.) — no runtime LLM required.
"""

# ── Shared CSS injected once ─────────────────────────────────────────────────
_CSS = """
<style>
.hg-wrap { font-family: "Segoe UI", sans-serif; color: #ecebf0; line-height: 1.6; }
.hg-h2  { font-size:17px; font-weight:700; color:#cba6f7; margin:16px 0 8px; border-bottom:1px solid #26262b; padding-bottom:4px; }
.hg-h3  { font-size:14px; font-weight:700; color:#ff9a6b; margin:12px 0 4px; }
.hg-table { width:100%; border-collapse:collapse; margin:6px 0 14px; font-size:13px; }
.hg-table th { background:#26262b; color:#cba6f7; padding:6px 10px; text-align:left; font-weight:600; }
.hg-table td { padding:5px 10px; border-bottom:1px solid #141416; vertical-align:top; }
.hg-table tr:hover td { background:#141416; }
.hg-code { font-family: "Cascadia Code","Consolas",monospace; background:#1b1b1f; color:#a6e3a1;
           padding:2px 6px; border-radius:4px; font-size:13px; }
.hg-tag  { display:inline-block; background:#26262b; color:#f5c2e7; padding:1px 7px;
           border-radius:9px; font-size:13px; margin:1px 2px; }
.hg-note { background:#141416; border-left:3px solid #fab387; padding:8px 12px;
           margin:8px 0; border-radius:0 6px 6px 0; font-size:13px; color:#a5a3ad; }
.hg-tip  { background:#141416; border-left:3px solid #a6e3a1; padding:8px 12px;
           margin:8px 0; border-radius:0 6px 6px 0; font-size:13px; color:#a5a3ad; }
.cn { color:#89dceb; }
</style>
"""

# ── one language at a time (the 中文 / English switch, backend/i18n.py) ──────────────────────────────────────
# The sections were written side by side: English text with its Chinese in <span class="cn">. They are split here, so the page shows the
# chosen language only: a heading / paragraph / note / table cell becomes L(English part, Chinese part); a table's all-Chinese column is
# hidden in English, and the English explanation column right before it is hidden in Chinese.
import re as _re

_CN_SPAN = _re.compile(r'<span class="cn">(.*?)</span>', _re.S)
_HAS_CJK = _re.compile(r"[一-鿿]")


def _split_cn(s: str) -> str:
    """'English <span class="cn">中文</span>' -> L('English', '中文'); text without a Chinese span is returned as it is."""
    from backend.i18n import L
    parts = _CN_SPAN.findall(s)
    if not parts:
        return s
    en = _CN_SPAN.sub("", s)
    en = _re.sub(r"(\s|&nbsp;|/|<br>)+$", "", en.strip())
    en = _re.sub(r"^(\s|&nbsp;|/|<br>)+", "", en)
    zh = " ".join(p.strip() for p in parts)
    if not _re.search(r"[A-Za-z]{2}", _re.sub(r"<[^>]+>", "", en)):
        return s                                        # nothing English to swap
    return L(en, zh)


def _split_slash(h: str) -> str:
    """A header 'Step / 步骤' -> L('Step', '步骤')."""
    from backend.i18n import L
    if _CN_SPAN.search(h):
        return _split_cn(h)
    if " / " in h:
        en, zh = h.rsplit(" / ", 1)
        if _HAS_CJK.search(zh) and not _HAS_CJK.search(en):
            return L(en, zh)
    return h


def _wrap(html: str) -> str:
    # headings, paragraphs and list items written side by side: one language at a time
    html = _re.sub(r'(<div class="hg-h[23]">)(.*?)(</div>)', lambda m: m.group(1) + _split_cn(m.group(2)) + m.group(3), html, flags=_re.S)
    html = _re.sub(r'(<(p|li)(?:\s[^>]*)?>)(.*?)(</\2>)', lambda m: m.group(1) + _split_cn(m.group(3)) + m.group(4), html, flags=_re.S)
    return _CSS + f'<div class="hg-wrap">{html}</div>'


def _is_cn_cell(c: str) -> bool:
    c = str(c).strip()
    return not c or (c.startswith('<span class="cn">') and c.endswith("</span>") and c.count('<span class="cn">') == 1)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    n = len(headers)
    zh_cols = {i for i in range(n) if all(_is_cn_cell(r[i]) for r in rows if i < len(r)) and (_CN_SPAN.search(headers[i]) or "中文" in headers[i])}
    # the English explanation that the Chinese column translates is the column right before it (never the first, the row's name);
    # a Chinese column right after the name (the glossary's 中文 = the term's Chinese name) leaves the English explanation shown in both
    en_cols = {i - 1 for i in zh_cols if i - 1 > 0 and i - 1 not in zh_cols}
    cls = lambda i: ' class="ig-zh"' if i in zh_cols else (' class="ig-en"' if i in en_cols else "")
    ths = "".join(f"<th{cls(i)}>{_split_slash(h)}</th>" for i, h in enumerate(headers))
    trs = ""
    for row in rows:
        tds = "".join(f"<td{cls(i)}>{c if i in zh_cols or i in en_cols else _split_cn(c)}</td>" for i, c in enumerate(row))
        trs += f"<tr>{tds}</tr>"
    return f'<table class="hg-table"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>'

def _code(s: str) -> str:
    return f'<span class="hg-code">{s}</span>'

def _cn(s: str) -> str:
    return f'<span class="cn">{s}</span>'

def _note(s: str) -> str:
    return f'<div class="hg-note">{_split_cn(s)}</div>'

def _tip(s: str) -> str:
    return f'<div class="hg-tip">💡 {_split_cn(s)}</div>'


# ═════════════════════════════════════════════════════════════════════════════
# Section 0 — Start here (plain words, one language at a time)
# ═════════════════════════════════════════════════════════════════════════════
def start_here_html() -> str:
    from backend.i18n import L
    rows = [
        ("<b>1. Start from</b>", "<b>1. 从哪开始</b>",
         "A <b>saved setting</b> runs exactly as you saved it (every folder is listed, adult ones too). A <b>character card</b> brings its model, LoRAs and look. "
         "<b>Just a prompt</b> uses the model you pick with its measured recipe.",
         "<b>已保存的设置</b>：完全按你保存的样子出图（每个文件夹都列出来，包括成人设置）。<b>角色卡</b>：带上它的模型、LoRA 和长相。"
         "<b>只写一句话</b>：用你选的模型和它实测过的配方。"),
        ("<b>2. What to draw</b>", "<b>2. 想画什么</b>",
         "Optional. A few words or tags, added to the setting's or card's prompt. Everyday Chinese words (海边, 微笑, 红色连衣裙 …) are turned into tags; "
         "words the models don't know are listed, never guessed. <b>Add variety</b> picks a different line of one of your wildcard files for every picture.",
         "可以不填。写几个词或标签，会加在设置或角色卡的提示词后面。常用中文词（海边、微笑、红色连衣裙……）会自动换成标签；模型不认识的词会列出来，不会乱猜。"
         "<b>加点变化</b>：每张图从你的一个通配符文件里随机取一行。"),
        ("<b>3. Framing</b>", "<b>3. 取景</b>",
         "Auto lets each picture's own prompt decide. Portrait / cowboy shot / full body / wide shot put that framing into the prompt and run its recipe "
         "(the detail passes measured for that face size).",
         "自动：按每张图自己的提示词决定。头像 / 半身 / 全身 / 远景：把这种取景写进提示词，并用它的配方（按脸的大小实测过的细化步骤）。"),
        ("<b>4. Detail</b>", "<b>4. 精细程度</b>",
         "<b>As saved</b>: a saved setting's own passes. <b>Fast</b>: the picture plus the eye pass. <b>Standard</b>: the measured recipe for the framing "
         "(a cowboy shot gets hires, a wide shot hires + face). <b>Best</b>: also the 2× detail stage where it measured better; 3–4× slower.",
         "<b>按设置</b>：用设置里自己的步骤。<b>快</b>：出图 + 修眼睛。<b>标准</b>：这种取景实测过的配方（半身加高清修复，远景加高清修复和修脸）。"
         "<b>精细</b>：在实测更好的地方再加 2 倍细节；慢 3–4 倍。"),
        ("<b>5. Drawing style</b>", "<b>5. 画风</b>",
         "<b>As saved</b>: the setting's or card's own sampler (the measured 12-step recipe with PAG 2: thick outlines, hard light). "
         "<b>Softer lines</b>: 28 steps, CFG 5, no PAG: thinner outlines and gentler shading, the character as recognisable as before, no slower. "
         "<b>Painterly</b>: Euler a, 28 steps: the softest, a little less like the character in the test. On Illustrious / NoobAI models only. "
         "More steps were measured too: past these the picture changes small details but does not look better, and takes longer.",
         "<b>按设置</b>：用设置或角色卡自己的采样（实测的 12 步 + PAG 2 配方：描边粗、明暗硬）。"
         "<b>线条柔和</b>：28 步、CFG 5、不开 PAG，描边更细、明暗更柔，角色和原来一样好认，也不更慢。"
         "<b>手绘感</b>：Euler a 28 步，最柔，测试里稍微没那么像角色。只对 Illustrious / NoobAI 模型生效。"
         "更多步数也测过：再往上加，画面只是细节在变，不会更好看，还更慢。"),
        ("<b>6. Shape, colour, how many</b>", "<b>6. 形状、色彩、张数</b>",
         "Tall / square / wide use the model family's own sizes. Soft colour = paler pictures, same drawing. Seed -1 = new pictures every time.",
         "竖图 / 方图 / 横图用这类模型自己的尺寸。柔和 = 颜色淡一些，画的内容不变。种子 -1 = 每次都是新图。"),
        ("<b>7. Press ✨ Make the pictures</b>", "<b>7. 按 ✨ 生成</b>",
         "The box above the pictures says what will happen before you press it, and how long it took here last time. Afterwards every picture is checked "
         "(stars, faces, hands, and whether the face looks like the character: a saved setting is compared with the card that uses the same LoRAs) "
         "and the next steps are suggested. A picture the tagger reads as a child is always named in red, check box or not.",
         "按之前，图片上方的框会写出将要做什么、上次在这台电脑上用了多久。出图后会检查每张图（打星、数脸、看手，以及脸像不像这个角色："
         "已保存的设置会和用同样 LoRA 的角色卡比较），并建议下一步。标签模型认为画的是儿童的图，无论勾没勾检查，都会用红字标出来。"),
    ]
    h = '<div class="hg-h2">🪄 Start here &nbsp;<span class="cn">新手指南</span></div>'
    h += _tip("The app has two ways to work. <b>🪄 Quick picture</b> (the first tab): a few plain choices and one button; the app fills in everything else with "
              "measured settings. <b>🎨 Generate</b>: every control, for when you want to change one. Quick picture's 🔧 <b>Open in Generate</b> copies a run there."
              + _cn("app 有两种用法。<b>🪄 一键出图</b>（第一个标签页）：几个简单选项加一个按钮，其余参数 app 用实测过的设置填好。"
                    "<b>🎨 生成</b>：所有参数都在，想改哪个就改哪个。一键出图里的 🔧 <b>在高级页打开</b> 会把这次的参数复制过去。"))
    h += _table(["Step / 步骤", "What it does", _cn("说明")], [[L(a, b), c, _cn(d)] for a, b, c, d in rows])
    h += '<div class="hg-h3">After the pictures &nbsp;<span class="cn">出图之后</span></div>'
    h += _table(["Button / 按钮", "What it does", _cn("说明")], [
        [L("🔀 More like the picked one", "🔀 再来几张类似的"), "Same seed, small variations (pose and details shift, the character stays).", _cn("同一个种子，做小变化（姿势和细节会变，角色不变）。")],
        [L("⬆ Redo the picked one in more detail", "⬆ 更精细地重画这张"), "The same picture again with Best detail.", _cn("用“精细”再画一遍同一张。")],
        [L("🎲 New pictures", "🎲 换一批"), "The same choices with new seeds.", _cn("同样的选项，换新种子。")],
        [L("⭐ Favourite the picked one", "⭐ 收藏这张"), "Stars it in 🗂 History (and the Studio Loop gives its setting more pictures).", _cn("在 🗂 历史记录里加星（工作室循环也会给它的设置多画几张）。")],
        [L("🔧 Open in Generate", "🔧 在高级页打开"), "Fills the 🎨 Generate tab with this run (the picked picture's seed), to change any control.", _cn("把这次的参数（用选中那张的种子）填进 🎨 生成页，想改哪个参数都可以。")],
    ])
    h += '<div class="hg-h3">Good to know &nbsp;<span class="cn">小贴士</span></div>'
    h += _table(["If… / 如果…", "Then", _cn("那么")], [
        [L("you want the other language", "想换语言"), "Press the button at the top right (中文 / English). Your choice is remembered.", _cn("按右上角的按钮（中文 / English）。会记住你的选择。")],
        [L("the first picture is slow", "第一张图很慢"), "The model loads and the graphics card prepares its kernels once; the next pictures take seconds.", _cn("要先加载模型，显卡也要准备一次内核；之后每张只要几秒。")],
        [L("a hand or face looks broken", "手或脸画坏了"), "Click the picture, then ⬆ Redo it in more detail; for a hand: 🔧 Open in Generate → 🖌 Inpaint → 🖐 Re-draw hand.", _cn("点那张图，再按 ⬆ 更精细地重画这张；手的话：🔧 在高级页打开 → 🖌 局部重绘 → 🖐 重画手。")],
        [L("you wonder what is filtered", "想知道哪些内容被过滤"), "Nothing in the app refuses a prompt. What a picture shows is decided by the prompt, the negative prompt and your saved settings.", _cn("app 不拒绝任何提示词。画面里有什么，由提示词、反向提示词和你保存的设置决定。")],
        [L("you want to keep a recipe", "想保存一套配方"), "🔧 Open in Generate, then ⚙️ Save / Load Settings. It appears in Quick picture's list.", _cn("🔧 在高级页打开，再用 ⚙️ 保存 / 读取设置保存。它会出现在一键出图的列表里。")],
    ])
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 1 — Prompt Syntax
# ═════════════════════════════════════════════════════════════════════════════
def quickstart_html() -> str:
    h = '<div class="hg-h2">🚀 Quick Start &nbsp;<span class="cn">快速上手</span></div>'
    h += _table(
        ["Step / 步骤", "What to do / 操作", _cn("说明")],
        [
            ["<b>1. Pick a checkpoint</b>",
             "🎨 Generate → <b>Checkpoint</b>. SD 1.5 models suit 512×768; SDXL / Pony / Illustrious suit "
             "832×1216 — the size switches automatically when you change family.",
             _cn("在“生成”页选择模型。切换 SD1.5 / SDXL 时分辨率会自动调整。")],
            ["<b>2. Write a prompt</b>",
             "Most important tags first. Leave <b>Auto-add quality tags</b> on unless you write your own.",
             _cn("重要的标签放前面。除非自己写质量标签，否则保持“自动添加质量标签”开启。")],
            ["<b>3. Generate</b>",
             "Click <b>✨ Generate</b> or press <b>Ctrl+Enter</b>. The model loads by itself; the first "
             "picture after a start is slower (model and GPU kernels load), and on a new PC the very first one can take "
             "minutes, once: up to 15 on ZLUDA, about one per new picture size on native ROCm.",
             _cn("点击生成或按 Ctrl+Enter。模型会自动加载；每次启动后的第一张图较慢（加载模型和显卡内核）。新电脑上最早的一张可能要等几分钟，只有一次：ZLUDA 最多约 15 分钟，原生 ROCm 每种新尺寸约 1 分钟。")],
            ["<b>4. Add LoRAs</b>",
             "Pick them in the 3 LoRA slots — they are applied on Generate. A LoRA for the wrong model "
             "family (SD 1.5 vs SDXL) is refused with a clear message.",
             _cn("在3个LoRA槽位中选择即可，生成时自动应用。与模型不匹配的LoRA会被拒绝并提示原因。")],
            ["<b>5. Keep what you like</b>",
             "Images are saved to <code>outputs/</code> with all settings inside (📂 Show in folder highlights the selected image in Explorer). "
             "♻️ Last seed reuses it; 📄 PNG Info reads any saved image (also A1111/Civitai ones) back into Generate, LoRAs included.",
             _cn("图片连同参数保存在 outputs/（📂 在文件夹中显示：在资源管理器中选中当前图片）。♻️ 复用种子；“📄 图片信息”页可把旧图（包括 A1111/Civitai 图片）的参数连同 LoRA 导回生成页。")],
            ["<b>6. Refine</b>",
             "🖼 Send to img2img (denoise 0.4–0.6) or 🔍 Send to Upscale.",
             _cn("发送到图生图（重绘幅度0.4–0.6）或发送到放大。")],
        ]
    )
    h += _table(
        ["If… / 如果…", "Then / 那么", _cn("说明")],
        [
            ["Info line shows <b>⚠ VRAM over-committed</b>",
             "The GPU ran out of memory and Windows moved data to system RAM (very slow). "
             "Lower the size or batch.",
             _cn("显存不足，Windows 改用系统内存（非常慢）。请降低分辨率或批量。")],
            ["Images are black or noisy",
             "Check that the LoRA and VAE match the model; then run <code>report.bat</code> in the ImageGenApp folder. "
             "It tests the graphics card and says what is wrong.",
             _cn("先确认 LoRA 和 VAE 与模型匹配；再运行 ImageGenApp 文件夹里的 report.bat。它会测试显卡并说明哪里有问题。")],
            ["You restart the app",
             "Your last prompt, model, LoRA slots and settings come back automatically (the Bridge tab too).",
             _cn("上次的提示词、模型、LoRA 和参数会自动恢复（桥接页同样）。")],
            ["A model / LoRA says <b>incomplete</b> or <b>isn't a valid .safetensors file</b>",
             "The file was cut short or damaged (interrupted download or copy). Download it again.",
             _cn("文件不完整或已损坏（下载或复制被中断），请重新下载。")],
            ["A Civitai download says <b>interrupted</b>",
             "Press Download again — it continues where it stopped instead of starting over.",
             _cn("再次点击下载即可从中断处继续，无需从头开始。")],
            ["You pasted a prompt with <code>&lt;lora:…&gt;</code> tags",
             "They move into free LoRA slots by themselves; LoRAs you don't have are listed.",
             _cn("标签会自动移入空闲 LoRA 槽位；本地没有的 LoRA 会被列出。")],
            ["You launch the app a second time",
             "It just reopens the running one in your browser.",
             _cn("会直接在浏览器中打开已在运行的实例。")],
        ]
    )
    return _wrap(h)


def prompt_syntax_html() -> str:
    h = '<div class="hg-h2">📝 Prompt Syntax &nbsp;<span class="cn">提示词语法</span></div>'

    h += '<div class="hg-h3">Basics &nbsp;<span class="cn">基础规则</span></div>'
    h += _table(
        ["Rule / 规则", "English", _cn("中文说明")],
        [
            ["Comma-separated / 逗号分隔",
             "Tags separated by <code>,</code>. Earlier tags = higher weight.",
             _cn("用英文逗号分隔标签。靠前的标签权重更高，越靠后影响越弱。")],
            ["Word order matters / 词序影响权重",
             "Put the most important concepts first.",
             _cn("最重要的词放最前面，例如先写风格，再写角色，最后写细节。")],
            ["Language / 语言",
             "English tags give best results on most models. Chinese characters are largely ignored.",
             _cn("绝大多数模型只识别英文标签，中文字符通常被忽略或效果极差。")],
            ["Case / 大小写",
             "Lowercase preferred. <code>1girl</code> not <code>1Girl</code>.",
             _cn("统一使用小写字母，例如写 1girl 而非 1Girl。")],
        ]
    )

    h += '<div class="hg-h3">Weight Syntax &nbsp;<span class="cn">权重语法</span></div>'
    h += _table(
        ["Syntax / 语法", "Multiplier / 倍率", "Example / 示例", _cn("中文说明")],
        [
            [_code("(tag:1.3)"), "×1.3", _code("(smile:1.3)"),    _cn("精确指定权重，推荐范围 0.5–1.5")],
            [_code("(tag)"),     "×1.1", _code("(masterpiece)"),   _cn("圆括号每层 ×1.1 倍")],
            [_code("((tag))"),   "×1.21", _code("((blush))"),      _cn("双括号 ×1.1² ≈ ×1.21")],
            [_code("[tag]"),     "×0.91", _code("[blurry]"),       _cn("方括号每层 ÷1.1，减弱影响")],
            [_code("[[tag]]"),   "×0.83", _code("[[ugly]]"),       _cn("双方括号 ÷1.1² ≈ ×0.83")],
            [_code("(tag:0.5)"), "×0.5", _code("(text:0.5)"),     _cn("权重低于 1.0 表示减弱影响")],
        ]
    )
    h += _note("⚠️ Weights above 1.5 often cause artifacts. 1.1–1.25 on a few tags is usually enough. &nbsp;"
               + _cn("权重超过 1.5 容易让画面出问题。通常给少数几个标签 1.1–1.25 就够了。"))

    h += '<div class="hg-h3">Long Prompts, BREAK & Tokens &nbsp;<span class="cn">长提示词、BREAK 与 token</span></div>'
    h += _table(
        ["Keyword / 功能", "Effect / 效果", _cn("中文说明")],
        [
            [_code("BREAK"),
             "Starts a new 75-token chunk: the tags after it are encoded separately.",
             _cn("开始新的75-token段：其后的标签单独编码。")],
            ["📏 token counter",
             "Under the prompts: tokens used, how many chunks, and where each chunk starts. "
             "Nothing is cut off — every 75 tokens become one more chunk — but tags in the "
             "<b>first</b> chunk steer the image most. A tag is never split between chunks.",
             _cn("提示词下方显示 token 数、分段数及每段起点。不会截断，但第一段影响最大；标签不会被拆开。")],
            ["⚠ warnings",
             "A LoRA trigger word past the first 75 tokens, a tag in both the prompt and the negative prompt, or lighting tags that disagree "
             "(golden hour / sunset / daytime together with night / neon / moonlight: the picture follows one of them, usually not the one you meant).",
             _cn("LoRA 触发词不在第一段、同一标签同时出现在正负提示词中，或光照标签互相矛盾时提示"
                 "（如 golden hour / sunset / daytime 与 night / neon / moonlight 同时出现：画面只会跟随其中一个，通常不是你想要的那个）。")],
            ["🧹 Tidy prompts",
             "Merges duplicate tags (masterpiece / (masterpiece:1.3) / masterpiece++) and keeps the strongest weight.",
             _cn("合并重复标签，保留最高权重。")],
            ["Presets & tag chips",
             "Adding a preset or quick tag never duplicates a tag: an existing one keeps its place and the stronger weight wins.",
             _cn("叠加预设或快捷标签时不会重复，同名标签保留更高权重。")],
            [_code("AND"), _code("[a:b:0.5]"), _cn("不支持：A1111 的 AND、ADDBASE/ADDCOMM、[a:b:0.5] 调度和 [a|b] 轮换在本程序中会被当作普通文字或降权处理。")],
        ]
    )
    h += _note("Not supported here (they are A1111 WebUI features): <b>AND</b>, <b>ADDBASE / ADDCOMM</b>, "
               "prompt scheduling <code>[a:b:0.5]</code> and alternation <code>[a|b]</code> — square brackets "
               "only mean \"weaker\" (×0.91); for a random pick per image use <code>{a|b}</code> (see Wildcards). "
               + _cn("本程序不支持 AND、ADDBASE/ADDCOMM、[a:b:0.5] 调度与 [a|b] 轮换；方括号只表示降低权重（×0.91）；每张图随机选择请用 {a|b}（见“🎲 通配符”）。"))

    h += '<div class="hg-h3">LoRA Keywords &nbsp;<span class="cn">LoRA 关键词</span></div>'
    h += _tip("Pick a LoRA and its keywords appear as chips under the LoRA slots — click one to add it. "
              "🔑 = trigger word from Civitai, 🗝 = likely trigger (a name-like tag in ≥90 % of its training images — "
              "sometimes the real spelling differs from Civitai's), 📋 = the creator's full prompt (e.g. one outfit), "
              "% = share of training images with that tag: the higher, the more the LoRA ties it to its subject. "
              "<b>✨ Add character tags</b> adds the triggers plus every tag in at least half of the training images, "
              "right after your quality tags. "
              + _cn("选择 LoRA 后，关键词以按钮形式出现，点击即可加入提示词。🔑 触发词，🗝 可能的触发词，📋 作者的完整提示词，"
                    "% 为训练图片中含该标签的比例。✨ 一键加入触发词及出现率≥50%的标签。"))

    h += '<div class="hg-h3">Reproducing an Image &nbsp;<span class="cn">复现图片</span></div>'
    h += _tip("Every saved PNG records the checkpoint, VAE, LoRAs and their weights, prompts, sampler, steps, CFG, "
              "size and seed (A1111-compatible text + an exact NaviDiffusion record). Drop it into "
              "<b>Image-to-Image</b> and everything comes back; untick “Use img2img mode” and Generate to make the "
              "same image again (on native ROCm identical, under ZLUDA with differences too small to see; another graphics card draws it slightly differently). "
              + _cn("每张图片都记录了模型、VAE、LoRA 及权重、提示词、采样器、步数、CFG、尺寸和种子。拖入图生图即可全部恢复；"
                    "取消勾选图生图模式再生成即可复现原图（原生 ROCm 上完全相同，ZLUDA 上的差别小到看不出；换了显卡会略有不同）。"))
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 2 — Generation Parameters
# ═════════════════════════════════════════════════════════════════════════════
def parameters_html() -> str:
    h = '<div class="hg-h2">⚙️ Generation Parameters &nbsp;<span class="cn">生成参数</span></div>'

    h += _table(
        ["Parameter / 参数", "Recommended / 推荐值", "Effect / 效果", _cn("中文说明")],
        [
            ["<b>CFG Scale</b><br><small>提示词相关性 / 引导强度</small>",
             "SD 1.5: 7 – 9<br>SDXL / Illustrious / Pony: 5 – 7 (6 = the measured recipe)",
             "How literally the model follows your prompt. Low = creative, high = rigid.",
             _cn("数值越高越严格遵循提示词，越低模型越自由发挥。SD 1.5 常用 7–9，SDXL / Illustrious / Pony 用 5–7（实测方案 CFG 6），超过 15 通常过饱和。")],

            ["<b>Steps</b><br><small>采样步数</small>",
             "20 – 30<br>DPM++ 2M AYS: 10 – 12",
             "Denoising iterations. More steps = finer details, diminishing returns past 30–40. The AYS schedule gets about 25 regular steps' quality in 10–12.",
             _cn("去噪迭代次数。20步已是较好质量，超过40步收益明显递减。DPM++ 系列采样器20步即可出好图；DPM++ 2M AYS 只需 10–12 步。")],

            ["<b>Seed</b><br><small>随机种子</small>",
             "-1 (random)",
             "-1 = random new image every time. The seed actually used is saved in every PNG "
             "(batch images get seed, seed+1, …). Press ♻️ Last seed to lock it in, then tweak the prompt.",
             _cn("-1 表示每次随机生成。每张PNG都会保存实际使用的种子（批量时依次为 种子、种子+1…）。"
                 "点 ♻️ 复用上次种子即可锁定，再微调提示词。")],

            ["<b>Width / Height</b><br><small>宽度 / 高度</small>",
             "SD1.5: 512×768<br>SDXL / Illustrious / Pony: 832×1216",
             "Multiples of 8 (the app rounds for you). Far from the model's native size causes warped anatomy; changing the model family moves the size to the native one.",
             _cn("必须是8的倍数（程序会自动取整）。SD1.5 在 512 附近训练，SDXL 在约 1024²（832×1216 是常用竖图）。离原生尺寸太远会导致人物变形或出现多头；切换模型系列时尺寸会自动换成原生尺寸。")],

            ["<b>Batch Size</b><br><small>批次大小</small>",
             "1 – 4",
             "Pictures made at the same time. Each one needs more VRAM; the estimate under the size sliders shows how much.",
             _cn("同时生成的图片数量。每多一张就多占一些显存，尺寸滑块下方会显示估计值；显存不足时降低此值。")],

            ["<b>Denoise Strength</b><br><small>去噪强度（img2img）</small>",
             "0.5 – 0.75",
             "img2img only. 0.3 = subtle edit, 0.75 = major repaint, 1.0 = ignores input.",
             _cn("仅img2img模式。0.3接近原图微调，0.75大幅重绘，1.0完全忽略输入图。")],
        ]
    )

    h += '<div class="hg-h3">Schedulers (Samplers) &nbsp;<span class="cn">采样器</span></div>'
    h += _table(
        ["Scheduler / 采样器", "Speed / 速度", "Quality / 质量", _cn("适用场景")],
        [
            [_code("DPM++ 2M Karras"),     "⚡⚡⚡", "★★★★★", _cn("最推荐，20–30步即可出高质量图，通用首选。")],
            [_code("DPM++ 2M AYS"),        "⚡⚡⚡⚡", "★★★★★", _cn("AYS 采样计划：10–12 步约等于常规 25 步。")],
            [_code("DPM++ 2M"),            "⚡⚡⚡", "★★★★",  _cn("不带 Karras 的原版，旧记录（格式1）的“Karras”即此。")],
            [_code("DPM++ 2M SDE Karras"), "⚡⚡",   "★★★★★", _cn("随机性更强、细节更丰富。")],
            [_code("DPM++ SDE Karras"),    "⚡",     "★★★★★", _cn("每步两次计算，质量极高但慢一倍。")],
            [_code("DPM++ SDE"),           "⚡",     "★★★★",  _cn("同上，不带 Karras。")],
            [_code("Euler a"),             "⚡⚡⚡", "★★★★",  _cn("多样性好，每步加噪，适合探索风格。")],
            [_code("Euler"),               "⚡⚡⚡", "★★★★",  _cn("稳定，收敛快，适合固定构图的复现。")],
            [_code("Euler AYS"),           "⚡⚡⚡⚡", "★★★★",  _cn("Euler + AYS 采样计划，少步数。")],
            [_code("UniPC"),               "⚡⚡⚡", "★★★★",  _cn("快速收敛，少步（10步）效果好。")],
            [_code("Heun"),                "⚡",     "★★★★",  _cn("每步两次计算，慢但精确。")],
            [_code("DDIM"),                "⚡⚡",   "★★★",   _cn("经典算法，img2img效果稳定，已被DPM系列超越。")],
            [_code("PNDM"),                "⚡⚡",   "★★★",   _cn("即 A1111 的 PLMS，老牌算法，已基本被DPM替代。")],
            [_code("LMS"),                 "⚡⚡",   "★★★",   _cn("线性多步采样，质量一般，已较少使用。")],
        ]
    )
    h += _note("💡 Start with <b>DPM++ 2M Karras</b> at 20 steps. Only change if you need specific characteristics. "
               + _cn("新手直接用 DPM++ 2M Karras + 20步，这是最稳定的组合。"))
    h += '<div class="hg-h3">Hires Fix, Variations, CLIP Skip & X/Y Grid &nbsp;<span class="cn">高清修复、变体、CLIP跳层与对比网格</span></div>'
    h += _table(
        ["Setting / 设置", "What it does / 作用", _cn("中文说明")],
        [
            ["🔍 Hires fix",
             "Generates at the model's native size (good composition, no doubled bodies), upscales ×1.5–2, then "
             "re-draws details with img2img at the big size (denoise 0.35–0.5). About 3× the time of the plain picture; "
             "SDXL 832×1216 → 1248×1824 fits in 12 GB.",
             _cn("先按原生尺寸构图，放大 1.5–2 倍后再重画细节（重绘幅度 0.35–0.5）。时间约为普通出图的 3 倍；SDXL 832×1216 → 1248×1824 用 12 GB 显存就够。")],
            ["🔀 Variations",
             "Keeps the main seed and blends in a second seed's noise: 0.05–0.1 = a close relative (pose and details shift, the "
             "character stays), 0.25+ = mostly a new picture. "
             "“🔀 More like this” under the gallery sets it up for the image you picked.",
             _cn("保持主种子并混入变体种子：0.05–0.1 为相近变体（姿势与细节会变，角色不变），0.25 以上基本是新图。图库下方的“🔀 更多类似”会为选中的图设好。")],
            ["✂️ CLIP skip",
             "2 = use the text encoder's second-to-last layer — what most SD 1.5 anime checkpoints were trained "
             "with (A1111 “Clip skip: 2”). SDXL always does this already.",
             _cn("2 = 使用文本编码器倒数第二层，多数 SD1.5 动漫模型推荐。SDXL 不受影响。")],
            ["✨ Face detail",
             "Finds each face and redraws it at the model's native size. "
             "Use it when the face is small in the picture: below about 20 % of the width it helps clearly, above about 25 % it changes nothing. "
             "The slider is the value for big faces; faces under about 150 px get more by themselves (0.55 at 100 px, 0.65 at 60 px and below). "
             "At 0.8 a face can turn into somebody else. For the smallest faces, use it together with hires fix 1.5×. "
             "Every face is drawn with your whole prompt, so it can't keep two characters apart. Works in img2img too.",
             _cn("找到每张脸，按模型的原生尺寸重画。脸在画面里比较小时使用：脸宽低于画面约 20 % 时效果明显，高于约 25 % 时没有变化。滑块的值用于大脸；小于约 150 像素的脸会自动加大（100 像素时 0.55，60 像素以下 0.65）。用到 0.8 时可能画成另一个人。最小的脸请和高清修复 1.5× 一起用。"
                 "每张脸都用整段提示词来画，所以分不开两个角色。图生图也能用。")],
            ["✋ Hand detail",
             "Finds hands (gloves too) and redraws each one with a prompt about the hand only, before the faces. A second look skips boxes that are not hands. "
             "<b>0.35</b> cleans up smudged fingers; it does not fix a wrong finger count. "
             "<b>0.7</b> can repair a badly broken hand: in a test of 71 hands it fixed 8 of 18 broken ones and made none of the 53 good ones worse. <br>"
             "For one broken hand, first try another seed, or use 🖌 Inpaint → 🖐 Re-draw hand: it makes several versions and you keep the best. "
             "About every second try was a correct hand, and with 4 tries nearly every hand had a good one. Paint only the hand, not the face next to it.",
             _cn("找到手（戴手套的也算），在修脸之前用只写手的提示词逐只重画。会再检查一次，跳过不是手的框。<b>0.35</b> 能清理糊掉的手指，但改不了手指数量。<b>0.7</b> 能修好画坏的手：测试的 71 只手里，18 只坏手修好 8 只，53 只好手没有一只变差。<br>"
                 "只有一只手画坏时，先换个种子，或者用 🖌 局部重绘 → 🖐 重画手部：它会画出几个版本，你挑最好的。大约每两次有一次是正确的手，试 4 次时几乎每只手都有一次画好。只涂手，不要涂到旁边的脸。")],
            ["👁 Eye detail",
             "Finds the eyes of each face and redraws both, after the face pass, with a prompt made of your eye tags only (colour, gaze, expression, glasses …). "
             "<b>0.3</b> tidies a malformed eye, <b>0.4</b> (the default) adds iris and pupil detail, <b>0.5 and up</b> can add stray marks. "
             "Closed eyes, glasses and hair over an eye stay as they are, and the eye colour can't spill onto hair or skin. <br>"
             "In an 832×1216 picture an eye is only about 45 px wide, so the pass can only clean it up. For real detail, use hires fix or 🔬 Max detail as well. <br>"
             "Pupils are drawn round unless your prompt names another shape. Settings → Eye style → Natural leaves them as the picture drew them, which looks softer. "
             "Pony models skip this pass because it blurs them.",
             _cn("找到每张脸的眼睛，在修脸之后把两只一起重画，提示词只含你写的眼睛标签（颜色、视线、表情、眼镜……）。<b>0.3</b> 修正变形的眼睛，<b>0.4</b>（默认）增加虹膜和瞳孔细节，<b>0.5 以上</b>可能画出多余的痕迹。闭着的眼睛、眼镜和遮住眼睛的头发保持不变，眼睛的颜色也不会染到头发或皮肤上。<br>"
                 "832×1216 的图里一只眼睛只有约 45 像素宽，这一步只能做清理。想要真正的细节，请再加上高清修复或 🔬 最大细节。<br>瞳孔默认画成圆的，除非提示词写了别的形状。设置 → 眼睛样式 → Natural 会保持原图画出的瞳孔，看起来更柔和。Pony 模型会跳过这一步，因为会变糊。")],
            ["🌡 Cool mode / pause while hot (Settings)",
             "For laptops that switch themselves off during long GPU work. Both are off on a fresh install and change only the time, never the picture. <br>"
             "<b>Cool mode</b> pauses after every sampling step; at 1.5 the GPU works about 40 % of the time. "
             "<b>Pause while hot</b> waits before each picture and each detail pass until the PC is 8 °C below the limit you set. Stop ends any wait. "
             "It needs a temperature that Windows can read; many desktops have none, and then it never waits. <br><b>Power profile</b> sets both at once. "
             "<b>Full power</b> (cool 1.5, pause above 88 °C) is the cautious choice for a laptop that has switched off before. "
             "<b>Power-limited</b> (cool 0, pause above 88 °C) is faster and stayed cool enough on a slow USB-C charger or with a CPU limit. "
             "On the test laptop one ✨ Polish full-body picture took 202 s instead of 388 s that way. With an unlimited CPU it ran too hot, so keep Full power there. <br>"
             "LoRA training follows both settings too. It is the longest load the app has, so keep them on for a laptop that has switched off.",
             _cn("给长时间使用显卡会自动关机的笔记本用。全新安装时两项都是关闭的；它们只影响时间，不影响画面。<br><b>降温模式</b>在每个采样步之后暂停；设为 1.5 时，显卡约 40 % 的时间在工作。<b>过热暂停</b>在每张图和每个细化步骤之前等待，直到温度比你设的上限低 8 °C。按停止可以结束等待。它需要 Windows 能读到温度；"
                 "很多台式机读不到，这时它不会等待。<br><b>功耗档位</b>一次设好这两项。<b>满功率</b>（降温 1.5，超过 88 °C 暂停）适合曾经自动关机的笔记本。<b>限功率</b>（降温 0，超过 88 °C 暂停）更快，在 USB-C 慢速充电器或限制了 CPU 功率时温度也不会过高。"
                 "在测试用的笔记本上，一张 ✨ 精修全身图从 388 秒降到 202 秒。CPU 不限功率时会太热，请用满功率。<br>LoRA 训练也遵守这两项设置。训练是这个程序里持续最久的负载，曾经自动关机的笔记本请保持开启。")],
            ["✨ Polish (Generate tab)",
             "One dropdown that sets hires fix and the face, hand and eye passes for the kind of picture you make. "
             "The note under it shows how much longer a picture takes than the plain one:<br>• <b>Portrait</b>, <b>Cowboy shot</b>: eyes only, 1.3×. "
             "A face this big needs nothing else.<br>• <b>Portrait — hires</b>, <b>Cowboy shot — hires</b>: hires 1.5× with Real-ESRGAN, then eyes, 4.3×. "
             "In a blind test the cowboy shot looked better with it in 15 of 16 scenes.<br>• <b>Full body</b>: hires 1.5×, then eyes, 3×. This repairs the small face best.<br>"
             "• <b>Wide shot</b>: hires 1.5×, face, eyes, 4.5×.<br>• <b>Full body — max detail</b>, <b>Wide shot — max detail</b>: also enlarges the picture 2× before the eyes. "
             "The eyes get much sharper; the PNG is about 4× as big.<br>• <b>Cowboy shot — hands</b>, <b>Full body — hands</b>: also redraws the hands at 0.7.<br>"
             "<b>Auto</b> picks one of these for every picture from the framing tags in its own prompt, so one wildcard file can mix portraits and full bodies. "
             "Without a framing tag it takes Cowboy shot — hires. A gesture (peace sign, reaching, arms up, waving) or pose control makes it pick “— hands”. "
             "<b>Auto — best</b> prefers the slower hires and max-detail versions. <br>"
             "Auto replaces your own hires / face / hand / eye settings; a fixed entry only fills the controls in, and you can change them afterwards. "
             "The recipe that ran is named under the picture and saved in it. Pony models skip the eye pass.",
             _cn("用一个下拉框，按图片的取景设好高清修复和脸、手、眼睛的细化。下面的提示会写出比普通出图慢几倍：<br>• <b>Portrait</b>（头像）、<b>Cowboy shot</b>（半身）：只修眼睛，1.3 倍。脸这么大，不需要别的步骤。<br>"
                 "• <b>Portrait — hires</b>、<b>Cowboy shot — hires</b>：用 Real-ESRGAN 高清修复 1.5×，再修眼睛，4.3 倍。盲测的 16 个半身场景里，15 个加上它更好看。<br>• <b>Full body</b>（全身）：高清修复 1.5×，再修眼睛，3 倍。小脸用它修得最好。"
                 "<br>• <b>Wide shot</b>（远景）：高清修复 1.5×，修脸，修眼睛，4.5 倍。<br>• <b>Full body — max detail</b>、<b>Wide shot — max detail</b>：修眼睛前再把图放大 2 倍。眼睛清楚很多；PNG 大约是原来的 4 倍大。<br>• <b>Cowboy shot — hands</b>、<b>Full body — hands</b>：再用 0.7 重画手。<br>"
                 "<b>Auto</b>（自动）按每张图自己提示词里的取景标签来选，所以一个通配符文件里可以混写头像和全身。没有取景标签时用 Cowboy shot — hires。写了手势（比耶、伸手、举手、挥手）或开着姿势控制时，会选“— hands”。<b>Auto — best</b> 优先选更慢的高清和最大细节版本。<br>"
                 "Auto 会代替你自己的高清修复 / 脸 / 手 / 眼睛设置；固定的方案只是把控件填好，之后仍然可以改。实际用的方案写在图片下方，也存进图片里。Pony 模型会跳过修眼睛。")],
            ["🧹 Negative hygiene",
             "Settings → Negative hygiene (on by default) cleans both prompts before each picture. "
             "The text in the boxes stays as you typed it; the result line lists what was left out. <br>"
             "• A negative tag that names what you ask for is left out: “long hair” when the prompt says “very long hair”, “blurry” when it says “depth of field”. "
             "Prompt tags with “no” or “not” never remove anything. <br>• A tag written twice runs once, with its strongest weight. "
             "Repeating a tag does not strengthen it; write a weight such as (tag:1.2). <br>"
             "Add your own pairs in <code>settings/neg_conflicts.json</code>: {\"negative tag\": [\"prompt tag\", …]}. "
             "An older picture whose prompt had repeated or conflicting tags comes out a little different; turn this off to repeat it exactly.",
             _cn("设置 → 反向提示词清理（默认开启）会在每张图之前清理正向和反向提示词。输入框里的文字不变；结果行会列出去掉了什么。<br>• 反向标签如果正是你想要的内容，会被去掉：正向写了 “very long hair” 时去掉 “long hair”，写了 “depth of field” 时去掉 “blurry”。"
                 "带 “no” 或 “not” 的正向标签不会去掉任何东西。<br>• 写了两次的标签只用一次，取最强的权重。重复写不会加强效果，要加强请写权重，例如 (tag:1.2)。<br>可以在 <code>settings/neg_conflicts.json</code> 里添加自己的组合：{\"反向标签\": [\"正向标签\", …]}。"
                 "以前的图片如果提示词里有重复或冲突的标签，重新生成时会略有不同；要完全重现，请先关闭这一项。")],
            ["⚖️ Prompt weights & colour bleeding",
             "Settings → Prompt weights decides how (tag:1.3) acts. <br>• <b>Norm-keep</b> (the default): lifts the tag and keeps the other tags at their strength. <br>"
             "• <b>A1111 (old)</b>: the maths of A1111 / Forge, for repeating pictures made there. With many heavy weights on SDXL it can weaken or inflate a whole part of the prompt. "
             "<br>• <b>Compel</b>: 2–5× stronger, so weighted background and lighting tags spill their colour onto the character. <br>"
             "Keep weights at 1.25 or below, on a few tags: when most tags are weighted, none stands out. "
             "Each picture stores its mode, and Send to Generate tells you when yours differs.",
             _cn("设置 → 提示词权重决定 (tag:1.3) 怎样起作用。<br>• <b>Norm-keep</b>（默认）：加强这个标签，其他标签的强度不变。<br>• <b>A1111（旧算法）</b>：A1111 / Forge 的算法，用来重现在那里画的图。在 SDXL 上写很多高权重时，它可能让一整段提示词变弱或过强。<br>"
                 "• <b>Compel</b>：强 2–5 倍，加了权重的背景和光照标签会把颜色染到角色身上。<br>权重最好不超过 1.25，只给少数几个标签：大部分标签都加权时，哪个都不突出。每张图都记录了它的算法，和现在的不同时，“发送到生成”会提醒你。")],
            ["🎲 Samplers on SDXL",
             "All samplers work on SDXL, Pony, Illustrious and NoobAI. "
             "PNDM and Heun leave a little more grain in skies and backgrounds than DPM++ 2M Karras, DPM++ 2M AYS or Euler; the result line says so.",
             _cn("所有采样器都能用在 SDXL、Pony、Illustrious 和 NoobAI 上。PNDM 和 Heun 在天空和背景里的颗粒比 DPM++ 2M Karras、DPM++ 2M AYS 或 Euler 略多；结果行会提醒。")],
            ["🔁 Studio Loop (unattended rounds)",
             "Draws your saved settings round after round while you are away, for example overnight. "
             "Each picture is made exactly as if you had loaded the setting and pressed Generate. <br>"
             "<b>To start:</b> choose the saved settings, the pictures per round and a stop time or hour budget, 💾 Save plan, then ▶ Start. "
             "You can keep using Generate; it takes turns with the loop. ⏹ Stop ends it after the current setting. After a restart of the PC, ⏯ Resume goes on where it stopped. <br>"
             "<b>Sorting:</b> every picture is checked for one face, broken-looking hands, text or watermarks, extra people and, with a character card, her colours and face. "
             "It then goes into best, ok, review or reject under <code>outputs\\loop\\</code>. A setting that kept nothing for two rounds is paused; one whose pictures you ⭐ gets more. "
             "At the end the best pictures, yours with a ⭐ first, are enlarged 2× into the folder <code>final</code>. <br>"
             "<b>Afterwards:</b> open <code>report.html</code> in the run's folder. <br>"
             "Without the tab: <code>studio_loop.bat &lt;plan&gt;</code> starts its own app, so close yours first or add <code>--attach URL</code>. "
             "Plans are files in <code>settings\\loop\\</code>; a file named STOP in the run's folder ends it after the current setting.",
             _cn("在你离开时（例如整夜）一轮一轮地画你保存的设置。每张图都和你自己读取设置再按生成的效果完全一样。<br><b>开始：</b>选好已保存的设置、每轮张数、停止时间或时长上限，按 💾 保存计划，再按 ▶ 开始。你仍然可以使用生成页，它会和循环轮流出图。⏹ 会在当前设置画完后停止。电脑重启后，按 ⏯ 继续上次，会从停下的地方接着画。<br>"
                 "<b>分类：</b>每张图都会检查：是不是只有一张脸、手有没有画坏、有没有文字或水印、有没有多余的人；指定了角色卡时还会检查发色、瞳色和长相。然后存进 <code>outputs\\loop\\</code> 下的 best、ok、review 或 reject。连续两轮没有留下好图的设置会暂停；你加了 ⭐ 的图，它的设置会多画几张。"
                 "结束时，最好的图（你加 ⭐ 的优先）会放大 2 倍，存到 <code>final</code> 文件夹。<br><b>结束后：</b>打开这次运行的文件夹里的 <code>report.html</code>。<br>"
                 "不用标签页也可以：<code>studio_loop.bat &lt;计划&gt;</code> 会自己启动程序，请先关掉你的，或加上 <code>--attach URL</code>。计划文件在 <code>settings\\loop\\</code> 里；在运行文件夹里放一个名为 STOP 的文件，会在当前设置画完后结束。")],
            ["🧭 Before you press Start: what a setting / a plan will do",
             "<b>A saved setting:</b> choose one under ⚙️ Save / Load Settings and a card shows its model, LoRAs, wildcards, Polish recipe and time per picture before you load it. "
             "⚠ marks a file you don't have. The time is measured once the Studio Loop has run that setting; until then it is a rough estimate. <br>"
             "<b>A plan:</b> 📋 Check plan lists every setting with its time, how many rounds fit before the stop time, and first of all what would waste the night, such as a missing model or wildcard. "
             "🧪 Test run draws one picture of each setting, a quick check before you leave. ➕ Add folder adds all saved settings of a folder. <br>"
             "<b>Explore around the keepers</b> (0 to 1): from round 2, this share of the pictures are small variations of a setting's best picture so far. <br>"
             "<b>The report</b> also lists the prompt tags seen more often in good pictures and in rejected ones, so you know what to keep in a wildcard file. "
             "The loop ends by itself after three failed pictures in a row.",
             _cn("<b>已保存的设置：</b>在 ⚙️ 保存 / 读取设置里选中一个，读取之前就会显示它的模型、LoRA、通配符、精修方案和每张图的时间。⚠ 表示你没有这个文件。工作室循环跑过这个设置后，时间是实测的；在那之前只是粗略估计。<br>"
                 "<b>计划：</b>📋 检查计划会列出每个设置和它的时间、停止时间之前能跑几轮，并首先提醒会浪费一整夜的问题，例如缺少模型或通配符。🧪 试运行：每个设置只画一张，适合离开前快速检查。➕ 添加文件夹：加入一个文件夹里的全部设置。<br><b>围绕保留图探索</b>（0 到 1）：从第 2 轮起，这个比例的图会是该设置目前最好那张的小变化。"
                 "<br><b>报告</b>还会列出好图里和被淘汰的图里更常见的标签，方便决定通配符文件里留什么。连续三张失败时，循环会自己结束。")],
            ["📇 Pictures from another run: drag one in, get its recipe back",
             "Some scripts and bots save PNGs without settings and write each picture's settings into a <code>manifest*.jsonl</code> file next to them. "
             "Enter the folder that holds those runs in Settings → 📇 Run manifest folders. <br>Then drop one of their pictures into 🖼 Image-to-Image or 📄 PNG Info. "
             "The app finds its entry by file name, or by comparing the pictures, and fills in the Generate tab: prompts, checkpoint, up to three LoRAs, sampler, size, seed and the detail passes. "
             "Notes name what is missing on this PC. <br>"
             "img2img starts at 0.4, close to the picture; 🔁 Recreate draws it again from its seed, which comes close but not identical on another graphics card. "
             "💾 Save Settings keeps the result; a name is filled in for you.",
             _cn("有些脚本和机器人保存的 PNG 不带参数，而是把每张图的参数写进旁边的 <code>manifest*.jsonl</code> 文件。在 设置 → 📇 运行清单文件夹 里填上存放这些运行的文件夹。<br>然后把其中一张图拖进 🖼 图生图或 📄 图片信息。"
                 "程序会按文件名或比对画面找到它的记录，并填好生成页：提示词、模型、最多三个 LoRA、采样器、尺寸、种子和细化步骤。这台电脑上缺少的文件会列出来。<br>图生图的重绘幅度从 0.4 开始，接近原图；🔁 精确重现会用它的种子重画，换了显卡时会很接近，但不完全相同。💾 保存设置可以把结果留下来，名字已经填好。")],
            ["🔓 Where content is filtered, and who controls it",
             "The app refuses no prompt. What a picture shows is decided by your prompt and negative prompt. <br>"
             "If many settings share a long safety negative, keep it in one wildcard file: write <code>__mylist__</code> in each negative and put the tags in <code>models\\wildcards\\mylist.txt</code> as one line. "
             "Then one edit changes them all. <br>The 🔁 Studio Loop only sorts pictures. Each plan has a switch “Reject pictures with exposure tags”, on by default. "
             "One rule can't be turned off: a picture that the tagger reads as a child is always rejected.",
             _cn("程序不拒绝任何提示词。图里出现什么，由你的正向和反向提示词决定。<br>如果很多设置共用一长串安全反向词，可以放进一个通配符文件：在每个反向提示词里写 <code>__mylist__</code>，把标签写成一行放进 <code>models\\wildcards\\mylist.txt</code>。以后改这一个文件就全部生效。<br>"
                 "🔁 工作室循环只给图片分类。每个计划都有“拒绝带暴露标签的图”的开关，默认开启。有一条规则不能关闭：标签模型认为画的是儿童的图一律淘汰。")],
            ["🎴 Every outfit of a card",
             "🎴 Character cards → Generate every outfit draws each outfit of the card with your current settings and the same seeds, then puts them on one labelled sheet. "
             "Pictures already made are skipped, so you can stop and go on later. <br>"
             "<b>Stars (n/5):</b> each picture loses a star for more than one face, more than two hands, wrong hair or eye colour, or a missing hair ornament; the reason is written next to it. "
             "📝 notes (“colour specks”, “a hand may be broken”) cost no star; they ask you to look. <br><b>🧬 Learn her look</b> also flags a face that isn't hers. "
             "Give it 3 or more pictures of the character with a face of at least 100 px, and include the hats and hairstyles of her outfits. The first use downloads 150 MB. "
             "In the test it flagged another girl every time and about 3 % of her own pictures, so treat a flag as a hint to look, not a verdict. Faces under 100 px are not judged.",
             _cn("🎴 角色卡 → 生成全部服装：用当前参数和同样的种子画出卡里的每套服装，再拼成一张带标注的对比图。已经画过的会跳过，所以可以停下，以后再继续。<br><b>星级（n/5）：</b>脸多于一张、手多于两只、发色或瞳色不对、缺少发饰，都会扣一颗星，原因写在旁边。"
                 "📝 备注（“colour specks” 彩色斑点、“a hand may be broken” 手可能画坏了）不扣星，只是提醒你看一眼。<br><b>🧬 学习她的长相</b>还能标出不像她的脸。选 3 张以上这个角色的图，脸宽至少 100 像素，并包含她服装里的帽子和发型。第一次使用会下载 150 MB。"
                 "测试里，别的女孩每次都会标出，她自己的图约有 3 % 误标，所以请把它当作提醒，不是结论。小于 100 像素的脸不判断。")],
            ["🗂 History",
             "Search everything in outputs/ by prompt words, model, LoRA or seed; ⭐ favourites; open an image in PNG "
             "Info → Send to Generate to restore exactly how it was made.",
             _cn("历史：按提示词、模型、LoRA、种子搜索全部输出，可收藏；在“📄 图片信息”里打开后，一键恢复参数。")],
            ["✨ SD detail pass (Upscale tab)",
             "After upscaling, re-draws the image in native-size tiles at low denoise (0.25–0.35) with the loaded "
             "model — real detail beyond hires fix's 1536 / 2048 px limit. Higher denoise can put faces into tiles.",
             _cn("放大后用已加载模型分块低降噪重绘，超越高清修复的尺寸上限；降噪过高可能在分块里画出多余的脸。")],
            ["⚡ Use the measured recipe",
             "The button under Steps / CFG fills in the sampler, steps, CFG and PAG that tested best for the selected model's family. "
             "Only Illustrious / NoobAI has such a recipe: DPM++ 2M AYS, 12 steps, CFG 6, PAG 2. For other families it says so and changes nothing. "
             "It never touches the prompt, size, LoRAs or seed.",
             _cn("“步数 / CFG”下方的按钮，会按所选模型的系列填好实测最好的采样器、步数、CFG 和 PAG。目前只有 Illustrious / NoobAI 有配方：DPM++ 2M AYS、12 步、CFG 6、PAG 2。其他系列会说明没有配方，不做任何改动。它不会动提示词、尺寸、LoRA 和种子。")],
            ["🎨 Colour strength (Generate tab, under Quality boosters)",
             "Makes the finished picture paler without changing what is drawn. "
             "1 = as drawn, 0.9 / 0.8 / 0.7 take away about 8 / 16 / 24 % of the colour, 0.5 is the lowest and looks greyish. "
             "Brightness, lines and shading stay the same, and so does the character. <br>"
             "It works better than prompt words for this: negative tags such as “oversaturated” took away only about 3 %, a lower CFG about 7 %. <br>"
             "It runs once at the end and is saved in the picture. 🖌 Inpaint, 🦋 Swap, 🖐 Re-draw hand and 🔬 Sharpen eyes don't apply it again.",
             _cn("让画好的图颜色变淡，画的内容不变。1 = 原样，0.9 / 0.8 / 0.7 大约减少 8 / 16 / 24 % 的颜色，0.5 是下限，看起来发灰。亮度、线条和明暗都不变，角色也不变。<br>它比改提示词有效得多：“oversaturated” 之类的反向标签只减少约 3 %，降低 CFG 约 7 %。<br>"
                 "它只在最后运行一次，并记录在图片里。🖌 局部重绘、🦋 更换、🖐 重画手部和 🔬 锐化眼睛不会再次应用它。")],
            ["🧍 Pose control (Generate tab, under Colour strength)",
             "Takes the pose or the composition from a picture instead of words. The outfit, scene and face still come from your prompt. "
             "For SDXL, Pony and Illustrious models, txt2img only. <br>"
             "<b>To use it:</b> tick Use pose / composition control, then choose a pose in the list (16 built-in ones are marked ★) or drop in a picture of a person. "
             "💾 Save pose keeps it for later. The first time, press ⬇ Download for the two files it needs (350 MB and 2.4 GB). <br>"
             "<b>Pose</b> (skeleton): strength 0.8 is best; 0.4–0.6 follows the pose much less. "
             "Keep the pose words in the prompt: the skeleton gives the structure, the words say what it means. "
             "In a test of four hard poses it matched 18 of 24 pictures, against 4 of 24 with words alone. “Hide legs” helps when the source picture shows only the upper body. <br>"
             "<b>Composition</b> (depth): also keeps the source's framing and hand shapes, so you can dress the same picture again. "
             "Start at 0.5; higher values copy more of the old clothes. The source picture isn't stored, so you need it again to repeat the result. <br>"
             "<b>Good to know:</b> PAG is switched off while this is on, and a picture takes a little longer (about 2 s on an RX 9070 XT, 10 s on an RX 6800M). "
             "Hands break more often under a pose: add ✨ Polish “— hands” or use 🖐 Re-draw hand. 📊 X/Y grid can compare poses and strengths.",
             _cn("用一张图来指定姿势或构图，不用文字描述。服装、场景和脸仍由提示词决定。适用于 SDXL、Pony 和 Illustrious 模型，只用于文生图。<br><b>用法：</b>勾选“使用姿势 / 构图控制”，在列表里选一个姿势（带 ★ 的 16 个是内置的），或者拖入一张有人物的图。💾 保存姿势可以留着以后用。"
                 "第一次使用时，按 ⬇ 下载所需的两个文件（350 MB 和 2.4 GB）。<br><b>姿势</b>（骨架）：强度 0.8 最好，0.4–0.6 跟随得弱很多。提示词里请保留姿势词：骨架决定结构，文字说明含义。四种难画的姿势测试中，24 张里有 18 张姿势正确，只靠文字时是 4 张。参考图只有上半身时，“隐藏腿部”会有帮助。<br>"
                 "<b>构图</b>（深度）：还会保留原图的取景和手的形状，可以给同一张图换衣服。从 0.5 开始；数值越高，原来的衣服保留得越多。原图不会保存，要重现结果时需要再次放入。<br><b>注意：</b>开启时 PAG 会关闭，每张图会慢一点（RX 9070 XT 约 2 秒，RX 6800M 约 10 秒）。"
                 "指定姿势时手更容易画坏：请加上 ✨ 精修的“— hands”方案，或用 🖐 重画手部。📊 X/Y 对比网格可以比较不同的姿势和强度。")],
            ["🔬 Sharpen eyes (Upscale tab)",
             "For a picture you already have: enlarges it 2× with Real-ESRGAN and then redraws the eyes on the bigger picture. "
             "It uses the picture's own prompt, seed, model and LoRAs when it finds them, otherwise the model that is loaded now, and the result says so. "
             "In the test the eyes had about 6× the detail and the character stayed the same. It took 1 to 2.5 minutes per picture on an RX 6800M laptop. <br>"
             "<b>Many at once:</b> under 📁 Batch it does a whole folder, and in 🗂 History all your ⭐ favourites. "
             "The results go into <code>outputs/sharpened_…</code>; your originals stay. "
             "Favourites that are already done are skipped, and ⏹ Stop after this picture keeps what is finished. <br>"
             "It skips pictures without a face, results over 64 megapixels, pictures that already have max detail, and Pony models. The reason is shown.",
             _cn("用于已有的图片：先用 Real-ESRGAN 放大 2 倍，再在大图上重画眼睛。能找到时，使用图片自己的提示词、种子、模型和 LoRA；找不到时用现在加载的模型，并在结果里说明。测试中眼睛的细节约为原来的 6 倍，角色没有变化。在 RX 6800M 笔记本上每张 1 到 2.5 分钟。<br>"
                 "<b>一次处理很多张：</b>在 📁 批量里可以处理整个文件夹，在 🗂 历史记录里可以处理所有 ⭐ 收藏。结果存到 <code>outputs/sharpened_…</code>，原图不动。已经做过的收藏会跳过；⏹ 这张画完后停止会保留已完成的图。<br>"
                 "没有脸的图、结果超过 6400 万像素的图、已经有最大细节的图和 Pony 模型会跳过，并显示原因。")],
            ["🖌 Inpaint",
             "Paint over an area, describe what should be there, and only that area is redrawn with your model, LoRAs and seed. Everything outside the paint stays. "
             "Best for small things: <br>• <b>An expression:</b> about 0.5 changes a smile a little, 0.65–0.8 opens or closes a mouth. <br>"
             "• <b>An accessory</b> (hair ornament, earrings, choker, hat): use 🦋 Swap. Paint over the whole old one and type the new one. "
             "For a hat, paint the space above the head too. <br>• <b>A broken hand:</b> use 🖐 Re-draw hand. <br>"
             "It can't recolour clothes well: up to 0.95 the colour stays, and at 1.0 a big area becomes a new figure. For that, use the same seed and change the prompt.",
             _cn("涂抹一块区域，写出那里应该有什么，就只用你的模型、LoRA 和种子重画这一块。没涂到的地方不变。适合改小东西：<br>• <b>表情：</b>约 0.5 只会稍微改变微笑，0.65–0.8 能张嘴或闭嘴。<br>• <b>配饰</b>（发饰、耳环、项圈、帽子）：用 🦋 更换。把旧的整个涂上，写上新的。换帽子时，头顶上方也要涂。<br>"
                 "• <b>画坏的手：</b>用 🖐 重画手部。<br>不适合给衣服换颜色：0.95 以内颜色不变，用 1.0 涂一大块时会画出新的人物。请用同一个种子，改提示词。")],
            ["⏩ DPM++ 2M AYS",
             "NVIDIA's Align Your Steps schedule: about the quality of 25 steps in 10–12.",
             _cn("NVIDIA 的 Align Your Steps 采样计划：10–12 步约等于常规 25 步的质量。")],
            ["🎚 PAG / FreeU / CFG rescale",
             "<b>PAG</b> 2–3: cleaner structure and backgrounds, about 1.3–2× the time. <b>FreeU</b>: more detail and contrast. <b>CFG rescale</b>: calms burned colours at a high CFG. "
             "0.2–0.4 is enough; 0.7 turns ordinary models grey. 0 = automatic, which means off, or 0.7 on v-prediction models (NoobAI v-pred) that need it.",
             _cn("<b>PAG</b> 2–3：结构和背景更干净，时间约为 1.3–2 倍。<b>FreeU</b>：细节和对比更多。<b>CFG 重缩放</b>：CFG 较高时抑制烧焦的颜色。0.2–0.4 就够了，0.7 会让普通模型发灰。0 = 自动：普通模型关闭，需要它的 v-prediction 模型（NoobAI v-pred）用 0.7。")],
            ["🔤 Danbooru tags",
             "Autocomplete chips while typing (most-used first) and near-miss hints (long haired → long hair); "
             "“💡 Fix Danbooru spellings” applies them.",
             _cn("输入时补全 Danbooru 标签，并提示拼写相近的正确标签。")],
            ["🎲 Wildcards",
             "{a|b|c} picks one option per picture, {2$$a|b|c} two, {3::a|b} makes a three times as likely. "
             "__outfit__ takes a random line of <code>wildcards/outfit.txt</code>; put your own .txt files into <code>models/wildcards/</code>. "
             "The picks follow the seed, so the same seed picks the same words. The 🌉 Bridge supports them too.",
             _cn("{a|b|c} 每张图随机选一项，{2$$a|b|c} 选两项，{3::a|b} 让 a 的概率是三倍。__outfit__ 从 <code>wildcards/outfit.txt</code> 随机取一行；你自己的 .txt 文件放进 <code>models/wildcards/</code>。选择由种子决定，同一个种子选同样的词。"
                 "🌉 桥接页也支持。")],
            ["🎴 Character cards",
             "One click loads a character: checkpoint, LoRAs, character tags, outfit, size, CFG and steps. "
             "🧩 Build from LoRA slot 1 makes a card from a character LoRA's trigger words and its Civitai example prompts. <br>"
             "📌 Save as this checkpoint's profile remembers the LoRA weights, CFG, sampler and detail settings that suit the selected checkpoint. "
             "🎴 Load then uses the profile of the checkpoint you have selected, or the card's own settings if it has none. A card can also store a colour strength.",
             _cn("一键载入一个角色：模型、LoRA、角色标签、服装、尺寸、CFG 和步数。🧩 从 LoRA 槽 1 生成：用角色 LoRA 的触发词和它在 Civitai 上的示例提示词做一张卡。<br>📌 保存为此模型的配置：记住适合所选模型的 LoRA 权重、CFG、采样器和细化设置。之后 🎴 加载会使用当前所选模型的配置，没有的话用角色卡自己的设置。"
                 "角色卡也可以保存色彩强度。")],
            ["🌉 SD→SDXL Bridge",
             "Draws a base picture with an SD 1.5 model, then refines it with an SDXL, Pony or Illustrious model (img2img, about 0.35). Both stages use the same seed. "
             "The SDXL stage can have its own prompt; empty = the same one. <code>&lt;lora:name:0.8&gt;</code> tags go to the SD 1.5 stage. "
             "Both pictures are saved with their settings. <br>When memory is short, one model is unloaded before the other loads. "
             "On a 12 GB RX 6800M it took about 83 s the first time and 55 s after that.",
             _cn("先用 SD 1.5 模型画底图，再用 SDXL、Pony 或 Illustrious 模型精修（图生图，约 0.35）。两个阶段用同一个种子。SDXL 阶段可以有自己的提示词；留空 = 用同一段。<code>&lt;lora:名称:0.8&gt;</code> 标签用于 SD 1.5 阶段。两张图都会连同参数保存。<br>"
                 "内存不够时，会先卸载一个模型再加载另一个。在 12 GB 的 RX 6800M 上，第一次约 83 秒，之后约 55 秒。")],
            ["🗑 Watermark remover",
             "Auto-detect (EasyOCR text regions + a corner heuristic, grown over surrounding graphics) plus a red brush for what it misses; switch OCR off to paint the regions yourself and keep wanted text. "
             "Methods: LaMa (default, ~7 s, CPU), OpenCV (instant, thin text only), SD inpainting (fills the mask, then repaints it with the loaded model; LaMa stays cleaner on a long mark). 📁 Batch cleans a whole folder into outputs/cleaned_<folder>/. Saved as <source>_clean.png, never over an earlier result.",
             _cn("自动检测（EasyOCR 文字区域 + 角落启发式，并向周围图形扩展），漏掉的用红色画笔补涂；关闭 OCR 可只手动涂抹、保留需要的文字。方法：LaMa（默认，约 7 秒，CPU）、OpenCV（瞬间，只适合细字）、SD 局部重绘（先填充再用已加载模型重画；长条水印仍是 LaMa 更干净）。📁 批量：整个文件夹清理到 outputs/cleaned_<文件夹>/。保存为 <原名>_clean.png，不会覆盖旧结果。")],
            ["🌐 Civitai Hub",
             "Search / filter (type, base model, rating, sort) and download models and LoRAs; files go to the right folders and show up in the Generate tab at once. Downloads are written as .part and renamed when complete, an interrupted one resumes where it stopped. "
             "An API key (saved on this PC) is needed for adult content and some downloads; the app says so when a download was refused for lack of one.",
             _cn("搜索/筛选（类型、底模、分级、排序）并下载模型和 LoRA；文件自动放进对应文件夹，生成页立刻可选。下载先写成 .part，完整后才改名，中断的下载会从断点继续。成人内容和部分下载需要 API 密钥（保存在本机），被拒绝时程序会提示。")],
            ["🏷 Interrogate (WD14)",
             "Reads an image's Danbooru tags into the prompt (img2img, PNG Info); in Train LoRA it tags a whole "
             "dataset. ~1 s per image on the CPU.",
             _cn("WD14 反推图片的 Danbooru 标签；训练页可批量打标。")],
            ["📊 X/Y grid",
             "Same seed, every combination of two settings (CFG, steps, sampler, seed, LoRA 1 weight, CLIP skip, "
             "hires / face / hand / eye denoise, PAG scale, CFG rescale, 🎨 colour strength, 🧍 pose and pose strength, checkpoint, or Prompt S/R / Negative S/R word swaps) in one labelled grid image. "
             "A denoise axis switches its pass on with the cell's value. An S/R value in quotes keeps its commas, and an empty value \"\" removes the words: "
             "<code>\"pink eyes, magenta eyes\", \"\"</code> on Negative S/R shows the picture with and without those two negative tags.",
             _cn("同一种子下对比两组参数的所有组合，生成带标签的网格图。可选轴：CFG、步数、采样器、种子、LoRA 1 权重、CLIP skip、高清修复/脸/手/眼降噪、PAG、CFG 重缩放、🎨 色彩强度、🧍 姿势和姿势强度、模型、"
                 "提示词替换（Prompt S/R）、反向提示词替换（Negative S/R）；降噪轴会按单元格的值开启对应步骤。替换的值带逗号时用引号括起来，空值 \"\" 表示删掉这些词："
                 "在 Negative S/R 里填 <code>\"pink eyes, magenta eyes\", \"\"</code>，就能并排看到反向提示词里有和没有这两个标签的图。")],
        ]
    )
    h += _tip("All of these are saved in the image and come back when you drop it into Image-to-Image. "
              + _cn("以上设置都会写入图片，拖入图生图即可恢复。"))
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 3 — Model Architecture
# ═════════════════════════════════════════════════════════════════════════════
def models_html() -> str:
    h = '<div class="hg-h2">🧩 Model Architecture &nbsp;<span class="cn">模型架构</span></div>'

    h += _table(
        ["Model / 模型", "Base Res. / 基础分辨率", "LoRA Type / LoRA类型", _cn("特点与说明")],
        [
            ["<b>SD 1.5</b>",
             "512 × 512",
             "SD1 LoRA",
             _cn("最广泛的生态，Civitai上绝大多数LoRA是SD1.5格式。显存占用低（~4GB），速度快。")],
            ["<b>SD 2.x</b>",
             "768 × 768",
             "SD2 LoRA",
             _cn("改进版，更好的解剖结构，但LoRA生态较少，已基本被SDXL取代。")],
            ["<b>SDXL</b>",
             "1024 × 1024",
             "SDXL LoRA",
             _cn("高分辨率、高质量，显存需求较高（~8GB+）。Illustrious/NoobAI等二次元大模型基于此架构。")],
            ["<b>Illustrious / NoobAI</b>",
             "1024 × 1024",
             "SDXL LoRA",
             _cn("基于SDXL微调的高质量二次元模型，用 masterpiece, best quality, amazing quality, very aesthetic, absurdres 这类质量标签（“自动添加质量标签”默认会加）；score_9 体系是 Pony 的。")],
            ["<b>Pony Diffusion V6</b>",
             "1024 × 1024",
             "SDXL / Pony LoRA",
             _cn("以兽人/拟人/二次元为主，使用 score_9 score_8_up 质量打分标签体系。")],
            ["<b>FLUX</b> (not supported here)",
             "1024 × 1024",
             "FLUX LoRA (专用)",
             _cn("另一种架构，显存需求大（12 GB 以上）。本程序不支持 FLUX。")],
        ]
    )

    h += _note("⚠️ LoRAs are <b>not cross-compatible</b> between architectures. "
               "The app refuses a LoRA made for the other family. "
               "Every checkpoint and LoRA in the lists is labelled <b>SD 1.5</b> or <b>SDXL</b> (read from the file), "
               "and the app warns you as soon as a slot doesn't match. &nbsp;"
               + _cn("不同架构的 LoRA 不能混用。程序会拒绝另一个系列的 LoRA。列表中每个模型和LoRA都标有 SD 1.5 / SDXL（从文件读取），"
                     "槽位不匹配时会立即提示。"))

    h += '<div class="hg-h3">Pony Quality Tags &nbsp;<span class="cn">Pony 质量打分标签</span></div>'
    h += _table(
        ["Positive Tag / 正向标签", "Negative Tag / 负向标签", _cn("说明")],
        [
            [_code("score_9"),          _code("score_1"),   _cn("最高/最低质量分。score_9 对这类模型至关重要。")],
            [_code("score_8_up"),       _code("score_2"),   _cn("8分及以上质量范围。")],
            [_code("score_7_up"),       _code("score_3"),   _cn("7分及以上，可选。")],
            [_code("masterpiece"),      _code("score_4"),   _cn("杰作，与score_9配合使用效果更佳。")],
            [_code("best quality"),     "",                 _cn("最佳质量，通用正向标签。")],
        ]
    )
    h += _tip("For Pony, <b>always start positive prompts</b> with: "
              + _code("score_9, score_8_up, score_7_up, masterpiece, best quality")
              + _cn("  — Pony 不加分数标签出图质量会明显下降。"))
    h += _tip("Illustrious / NoobAI use the plain tags instead: <b>" + _code("masterpiece, best quality, amazing quality, very aesthetic, absurdres")
              + "</b> (negative: " + _code("worst quality, low quality, bad quality, lowres, bad anatomy, jpeg artifacts, signature, watermark")
              + ") — “Auto-add quality tags” puts them in for you when your prompt has none."
              + _cn("  Illustrious / NoobAI 用的是普通质量标签（上面一组），不是 score_ 体系；“自动添加质量标签”会在提示词里没有时帮你加上。"))
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 4 — LoRA & VAE
# ═════════════════════════════════════════════════════════════════════════════
def lora_vae_html() -> str:
    h = '<div class="hg-h2">🔗 LoRA & VAE</div>'

    h += '<div class="hg-h3">LoRA (Low-Rank Adaptation) &nbsp;<span class="cn">低秩适应微调模型</span></div>'
    h += _table(
        ["Concept / 概念", "Detail / 详解", _cn("中文说明")],
        [
            ["What is LoRA? / 什么是LoRA",
             "Small supplementary model that modifies the base checkpoint's output style/subject/behavior.",
             _cn("LoRA是附加在大模型上的小型权重文件，用于微调风格、角色或特定内容，不需要重新训练整个模型。")],
            ["Weight (强度)",
             "0.5 = subtle influence. 0.8 = recommended default. 1.0 = full effect. &gt;1.0 = exaggerated.",
             _cn("0.5~0.8融合自然，1.0完全效果，超过1.0会过度强调甚至变形。通常0.7~0.9是最佳范围。")],
            ["Trigger Words / 触发词",
             "Many LoRAs need specific words in the prompt. They appear as buttons (🔑 🗝) under the LoRA slots; click one to add it.",
             _cn("很多 LoRA 需要在提示词里写特定的词。它们会以按钮形式（🔑 🗝）出现在 LoRA 槽下方，点一下就能加入。")],
            ["Multi-LoRA / 多LoRA叠加",
             "Up to 3 LoRAs at once, each at its own weight (they are merged into the model one after another).",
             _cn("最多同时叠加3个LoRA，各自独立权重（依次合并进模型）。")],
            ["LoCon / LyCORIS",
             "Advanced LoRA variants with more parameter coverage. Treat them the same as LoRA — "
             "LoHa and LoKr files work too (the app merges them itself).",
             _cn("LoCon/LyCORIS是更高级的LoRA变体，覆盖更多网络层，使用方法与LoRA相同；LoHa、LoKr 格式同样可用（由本应用自行合并）。")],
            [_code("&lt;lora:name:0.8&gt;"),
             "Civitai / A1111 prompts carry LoRAs as tags. Paste such a prompt into Generate and the tags "
             "move into free LoRA slots; the Bridge applies them to its SD 1.5 stage; PNG Info → Generate "
             "fills the slots from them.",
             _cn("Civitai/A1111 的提示词用标签写 LoRA。粘贴到生成页时标签会自动移入空闲的 LoRA 槽位；"
                 "桥接页会把它们用于 SD 1.5 阶段；“📄 图片信息 → 发送到生成”也会据此填好槽位。")],
            ["DoRA",
             "A newer kind of LoRA that also stores a direction. Used like any LoRA; a LoHa or LoKr file with DoRA inside is not supported.",
             _cn("较新的 LoRA 格式，还会保存方向信息。用法与普通 LoRA 相同；含 DoRA 的 LoHa / LoKr 文件不支持。")],
        ]
    )

    h += '<div class="hg-h3">VAE (Variational Auto-Encoder) &nbsp;<span class="cn">变分自编码器</span></div>'
    h += _table(
        ["Concept / 概念", "Detail / 详解", _cn("中文说明")],
        [
            ["What is VAE? / 什么是VAE",
             "The decoder that converts latent vectors to final pixel images. Affects color/saturation.",
             _cn("VAE是将潜空间向量解码为最终像素图像的组件，直接影响颜色饱和度、肤色还原和细节清晰度。")],
            [_code("mse840000 / vae-ft-mse"),
             "The common choice when an SD 1.5 model's pictures look grey or washed out.",
             _cn("最常用的通用VAE，修复SD1.5模型色彩偏灰偏淡的问题，推荐SD1.5模型配套使用。")],
            [_code("840000-ema / kl-f8"),
             "Richer colors, slightly more saturated. Popular for anime.",
             _cn("色彩更鲜艳，动漫风格模型常用。")],
            ["Built-in VAE / 内置VAE",
             "Most modern SDXL and Pony models have a baked-in VAE — leave the VAE dropdown as 'none'.",
             _cn("大多数现代SDXL/Pony模型已内置VAE，下拉框保持'none'即可，不需要额外选择。")],
            ["Wrong family / 系列不匹配",
             "An SD 1.5 VAE on an SDXL model (or the other way round) is ignored with a warning; the model's own VAE is used.",
             _cn("把 SD 1.5 的 VAE 用在 SDXL 模型上（或反过来）时，程序会提醒并忽略它，改用模型自带的 VAE。")],
        ]
    )
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 4b — LoRA Training Guide
# ═════════════════════════════════════════════════════════════════════════════
def lora_training_html() -> str:
    h = '<div class="hg-h2">🎓 LoRA Training Guide &nbsp;<span class="cn">LoRA训练指南</span></div>'

    # ── Overview ────────────────────────────────────────────────────────────
    h += '<div class="hg-h3">What is LoRA training? &nbsp;<span class="cn">什么是LoRA训练?</span></div>'
    h += ('<p style="font-size:13px;color:#ecebf0;line-height:1.6">'
          'LoRA training teaches a pre-trained Stable Diffusion model a new concept '
          '(character, style, object) by adding small "adapter" weight matrices '
          'to the frozen base model. Only the adapters are trained — the base model '
          'stays untouched. The result is a small <code>.safetensors</code> file (5–200 MB) '
          'that you load in the Generate tab.'
          '<br><span class="cn">LoRA训练通过向冻结的基础模型添加小型"适配器"权重矩阵来教模型新概念'
          '（角色、风格、物体）。只训练适配器——基础模型不变。结果是一个小的safetensors文件，在生成标签页中加载。</span></p>')

    # ── Dataset preparation ────────────────────────────────────────────────
    h += '<div class="hg-h3">Dataset Preparation &nbsp;<span class="cn">数据集准备</span></div>'
    h += _table(
        ["Topic / 主题", "Advice / 建议", _cn("中文说明")],
        [
            ["Image count / 图片数量",
             "Character: 15–50 images. Style: 30–200. More diverse > more quantity.",
             _cn("角色LoRA准备15-50张图，风格LoRA准备30-200张。多样性比数量更重要。")],
            ["Image quality / 图片质量",
             "High-res, clean images. Remove watermarks, text overlays, low-quality shots.",
             _cn("使用高清、干净的图片。去除水印、文字覆盖、低质量图片。")],
            ["Solo character / 单人角色",
             "For character LoRAs, use solo images. Crop out other characters.",
             _cn("角色LoRA尽量使用单人图片，裁掉其他角色。")],
            ["Style comes from the pictures / 风格来自图片",
             "A LoRA copies the whole look of its pictures (saturation, line weight, contrast), not only the character. To teach a character, use pictures in one consistent style. "
             "In a test, hand-drawn pictures in a different style taught the drawing style and weakened the face. For paler results use 🎨 Colour strength afterwards.",
             _cn("LoRA 学到的是图片的整体观感（饱和度、线条粗细、对比度），不只是角色。训练角色时，请用风格一致的图。测试中，一组画风不同的手绘图让 LoRA 学到了画风，脸反而不像了。想要更淡的画面，之后用 🎨 色彩强度。")],
            ["Aspect ratios / 宽高比",
             "Mixed ratios are fine! Bucketing handles squares, portraits, landscapes, "
             "and even body pillows (16:5) without content loss.",
             _cn("混合宽高比没问题！分桶系统处理正方形、竖图、横图，甚至抱枕(16:5)都不会裁切内容。")],
            ["File formats / 文件格式",
             "PNG, JPG, WebP, BMP, TIFF all supported.",
             _cn("支持PNG、JPG、WebP、BMP、TIFF格式。")],
        ]
    )

    # ── Captioning ─────────────────────────────────────────────────────────
    h += '<div class="hg-h3">Captioning &nbsp;<span class="cn">标注/打标</span></div>'
    h += _table(
        ["Topic / 主题", "Advice / 建议", _cn("中文说明")],
        [
            ["Trigger word / 触发词",
             "A unique keyword that activates the LoRA. "
             "Use the character name or an invented word. Prepended to every caption.",
             _cn("一个唯一的关键词用来激活LoRA。使用角色名或自创词。会自动添加到每个标注前面。")],
            ["Character captions / 角色标注",
             _code("mychar, 1girl, green eyes, blonde hair, long hair, dress, standing, park") +
             "<br>List the trigger, then visual features, then scene/pose/background.",
             _cn("先写触发词，再写视觉特征（发色、眼色、服装），最后写场景/姿势/背景。")],
            ["Style captions / 风格标注",
             "Describe the <em>content</em> (not the style). "
             "The model will learn to associate the trigger word with the visual style itself.",
             _cn("描述内容而非风格。模型会自动学会将触发词与视觉风格关联。")],
            ["Auto-caption / 自动标注",
             "For anime pictures use 🏷 Auto-Tag All (WD14): it writes the Danbooru tags these models know. BLIP writes a plain sentence, "
             "better for photos. Check the result either way.",
             _cn("动漫图请用 🏷 全部自动打标签（WD14）：它写的是这类模型认识的 Danbooru 标签。BLIP 写的是普通句子，更适合照片。无论用哪种，都请检查一遍。")],
            ["Caption file / 标注文件",
             "Each image <code>photo.png</code> needs a <code>photo.txt</code> alongside it.",
             _cn("每张图片photo.png需要旁边有一个photo.txt文件。")],
        ]
    )
    h += _tip("<b>The trigger word alone may not bring the character back.</b> The auto-tagger writes hair colour, eye colour and ornaments into every caption, so the LoRA ties them to those tags, not to the trigger. "
              "Two ways to handle it: "
              "<br>• Write the character's main tags in the prompt too. ✨ Add character tags under the LoRA slot does it for you. This looked most like the character in the test. "
              "<br>• Train tab, step 3 → <b>Let the trigger carry the character</b>: leaves the tags that most captions share out of the training, so the trigger learns them. Trigger-only prompts then came out much closer, though eyes and ornaments stayed unreliable. "
              "Shared scene tags (standing, smile) are left out as well, so the LoRA draws those by default. "
              "<br>" + _cn("<b>只写触发词，可能画不出这个角色。</b>自动打标签会把发色、瞳色和饰品写进每条标注，所以 LoRA 把它们和这些标签绑在一起，而不是和触发词绑在一起。有两种办法："
                          "<br>• 在提示词里也写上角色的主要标签。LoRA 槽下方的“✨ 添加角色标签”会替你完成。测试中这样最像角色。"
                          "<br>• 训练页第 3 步 → <b>让触发词承载角色</b>：训练时省略大多数标注共有的标签，让触发词去学它们。之后只写触发词也会像很多，但眼睛和饰品仍不稳定。"
                          "共有的场景标签（standing、smile）也会被省略，所以 LoRA 会默认画出它们。"))

    # ── Training parameters ────────────────────────────────────────────────
    h += '<div class="hg-h3">Training Parameters &nbsp;<span class="cn">训练参数</span></div>'
    h += _table(
        ["Parameter / 参数", "Recommended / 推荐值", "Explanation / 解释"],
        [
            ["Rank (dim) / 秩",
             "16 (standard)<br>8 (lightweight)<br>32+ (complex styles)",
             "Number of adapter dimensions. Higher = more capacity, larger file. "
             + _cn("适配器维度数。越高容量越大，文件越大。16是最常用值。")],
            ["Alpha / α",
             "= rank (e.g. 16)",
             "Scaling factor. <code>alpha / rank</code> controls the LoRA's strength. "
             "alpha = rank → scale = 1.0 (neutral). "
             + _cn("缩放因子。alpha/rank控制LoRA强度。alpha=rank时缩放为1.0（中性）。")],
            ["Learning rate / 学习率",
             "UNet: 1e-4<br>TE: 5e-5",
             "Too high → overfitting (memorises images). Too low → no effect. "
             + _cn("太高→过拟合（记住图片）。太低→没有效果。1e-4是安全默认值。")],
            ["Epochs / 训练轮次",
             "Judge by <b>steps</b> = images × epochs: 300–800 for a 16-image character<br>(20–50 epochs)",
             "How many times the trainer sees every picture. "
             "The LoRA's weight matters as much as the steps, so try it at 0.8 and at 1.0 before you train again. "
             "More pictures help more than more epochs: 9 were too few, 57 worked. <br>"
             "Time per step: SD 1.5 about 0.6 s and SDXL about 1.1 s on an RX 9070 XT; 0.7–1.4 s and 3–6 s on an RX 6800M laptop. "
             "The first training on ZLUDA needs about 6 more minutes once. <br>"
             "Set “Save checkpoint every N epochs” to 10 to compare the files in between; 🔄 Refresh model lists in Generate shows them while the training still runs. "
             + _cn("训练器看每张图片的次数。LoRA 的权重和步数一样重要，重新训练之前，先用 0.8 和 1.0 都试一下。多准备图片比多训练几轮更有用：9 张太少，57 张有效。<br>每步时间：RX 9070 XT 上 SD 1.5 约 0.6 秒、SDXL 约 1.1 秒；"
                  "RX 6800M 笔记本上约 0.7–1.4 秒和 3–6 秒。在 ZLUDA 上第一次训练要多花约 6 分钟，只有一次。<br>把“每 N 轮保存一次”设为 10，可以比较中间的文件；训练还在进行时，在生成页点 🔄 刷新模型列表就能看到它们。")],
            ["Train text encoder / 训练文本编码器",
             "✅ ON for characters<br>❌ OFF for styles",
             "Teaches the trigger word meaning. Essential for character LoRAs. "
             + _cn("教会模型触发词的含义。角色LoRA必须开启。风格LoRA可以关闭。")],
            ["SDXL / Pony / Illustrious on a 12 GB card / SDXL 在 12 GB 显卡上",
             "automatic: base model in fp16, LoRA in fp32",
             "Works: under 20 GB of VRAM the base model is kept at half precision by itself, and training needs 8–11 GB. A card under 11 GB gets a warning; SD 1.5 needs about 7 GB. "
             "Prepare tells you when the PC's free memory is too small, instead of crashing. "
             "On a laptop, plug in the full-power charger: on a slow USB-C charger the battery lost half its charge in an hour. "
             + _cn("可以训练：显存低于 20 GB 时，底模会自动用半精度，训练需要 8–11 GB。低于 11 GB 的显卡会收到警告；SD 1.5 约需 7 GB。电脑的可用内存不够时，“准备训练”会告诉你，而不是崩溃。笔记本请接上满功率充电器：用 USB-C 慢速充电器时，一小时会耗掉一半电量。")],
            ["Target layers / 目标层",
             "attn (fast)<br>full (thorough)",
             "'attn' = Q/K/V/Out attention. 'full' = + conv layers for spatial detail. "
             + _cn("attn=只训练注意力层（快）。full=加上卷积层，空间细节更好。")],
            ["LR scheduler / 学习率调度",
             "cosine",
             "Cosine gently decreases LR over training. Usually best. "
             + _cn("余弦调度平缓降低学习率，通常最佳。")],
            ["Gradient checkpointing / 梯度检查点",
             "✅ ON",
             "Saves memory at ~15% speed cost. Always enable for CPU training. "
             + _cn("节省内存，速度降低约15%。CPU训练时始终开启。")],
        ]
    )

    # ── Troubleshooting ────────────────────────────────────────────────────
    h += '<div class="hg-h3">Troubleshooting / 常见问题 &nbsp;<span class="cn">故障排除</span></div>'
    h += _table(
        ["Problem / 问题", "Cause / 原因", "Fix / 解决方案"],
        [
            ["LoRA has no effect / LoRA没有效果",
             "Forgot trigger word, weight too low, or base model mismatch.",
             "Use trigger word in prompt, try weight 1.0, check base model compatibility. "
             + _cn("在提示词中使用触发词，权重设为1.0，检查基础模型兼容性。")],
            ["Copies training images exactly / 完全复制训练图片",
             "Overfitting — too many epochs or LR too high.",
             "Reduce epochs (10→5), lower LR (1e-4→5e-5), add more training images. "
             + _cn("减少轮次，降低学习率，增加训练图片。")],
            ["Broken colors / anatomy / 颜色或结构损坏",
             "LR too high or bad training data.",
             "Try 5e-5 LR. Remove low-quality images from dataset. "
             + _cn("尝试5e-5学习率。从数据集中移除低质量图片。")],
            ["Only works at weight 1.0 / 只在权重1.0时有效",
             "Alpha too low relative to rank.",
             "Set alpha = rank × 2 (e.g. rank 16, alpha 32). "
             + _cn("设置alpha为rank的2倍。")],
            ["Works on training base but not other models / 仅在训练基础模型上有效",
             "Weight space drift between model versions.",
             "Train on the exact model you plan to use. Illustrious v0.1 ≠ v1.60. "
             + _cn("在你打算使用的确切模型上训练。不同版本的模型权重空间不同。")],
        ]
    )

    # ── Body pillows / extreme aspect ratios ───────────────────────────────
    h += '<div class="hg-h3">Body Pillows &amp; Extreme Ratios &nbsp;<span class="cn">抱枕与极端宽高比</span></div>'
    h += ('<p style="font-size:13px;color:#ecebf0;line-height:1.6">'
          'Aspect-ratio bucketing assigns each image to a resolution "bucket" '
          'that matches its shape. At most a thin strip at the edges is cropped — '
          'your wide or tall images are preserved.</p>')
    h += _table(
        ["Aspect Ratio / 比例", "SD 1.5 Bucket / 分桶", "SDXL Bucket / 分桶", _cn("说明")],
        [
            ["1:1 (square / 正方形)", "512×512", "1024×1024", _cn("标准正方形")],
            ["2:3 (portrait / 竖图)", "448×640", "832×1280", _cn("常见竖构图")],
            ["3:2 (landscape / 横图)", "640×448", "1280×832", _cn("常见横构图")],
            ["16:9 (widescreen / 宽屏)", "704×384", "1344×768", _cn("宽屏比例")],
            ["16:5 (body pillow / 抱枕)", "832×256", "1856×576",
             _cn("抱枕等超宽图——不会被裁切！")],
            ["1:3 (tall strip / 竖条)", "320×960", "576×1728", _cn("极窄竖构图")],
        ]
    )
    h += _note("The bucket system generates sizes in steps of 64 pixels. "
               "If your image's exact ratio doesn't have a bucket, the closest one is used "
               "and the rest is cropped at the edges: 1–3 % on average, 7 % at worst."
               "<br>" + _cn("分桶系统以64像素为步长生成尺寸。如果你的图片精确比例没有对应分桶，"
                            "会使用最接近的分桶，多出的部分从边上裁掉：平均 1–3 %，最多约 7 %。"))

    return _wrap(h)



def quality_tags_html() -> str:
    h = '<div class="hg-h2">✨ Quality Tag Cheatsheet &nbsp;<span class="cn">质量标签速查表</span></div>'
    h += _note("The two tables below are general (photo-style and SD 1.5 prompts). Anime SDXL families have their own sets: Illustrious / NoobAI use masterpiece, best quality, amazing quality, very aesthetic, absurdres; Pony uses score_9, score_8_up, score_7_up — see Model Architecture. "
               + _cn("下面两张表是通用的（写实风格与 SD 1.5）。动漫 SDXL 系列各有自己的标签：Illustrious / NoobAI 用 masterpiece, best quality, amazing quality, very aesthetic, absurdres；Pony 用 score_9, score_8_up, score_7_up——见“模型架构”。"))

    h += '<div class="hg-h3">Universal Quality Boosters &nbsp;<span class="cn">通用质量正向标签</span></div>'
    h += _table(
        ["Tag / 标签", _cn("含义"), "Notes / 备注"],
        [
            [_code("masterpiece"),        _cn("杰作"),              "Top-tier overall quality signal."],
            [_code("best quality"),       _cn("最佳质量"),          "Paired with masterpiece for strongest effect."],
            [_code("ultra-detailed"),     _cn("超精细细节"),        "Forces high detail rendering."],
            [_code("8k uhd"),             _cn("8K超高清"),          "Upscale-quality signal, more detail."],
            [_code("sharp focus"),        _cn("锐利对焦"),          "Reduces blurriness. Good for portraits."],
            [_code("HDR"),                _cn("高动态范围"),        "Richer contrast and color range."],
            [_code("film grain"),         _cn("胶片颗粒感"),        "Adds cinematic texture."],
            [_code("bokeh"),              _cn("背景虚化/散景"),     "Background blur effect."],
            [_code("cinematic lighting"), _cn("电影级打光"),        "Dramatic professional lighting."],
            [_code("RAW photo"),          _cn("RAW格式照片质感"),   "Forces photorealistic output."],
            [_code("DSLR"),               _cn("单反相机拍摄质感"),  "Realistic camera photo feel."],
            [_code("professional"),       _cn("专业级"),            "General quality booster."],
            [_code("highly detailed"),    _cn("高度精细"),          "More rendering detail everywhere."],
            [_code("intricate details"),  _cn("精致细节"),          "Forces micro-detail rendering."],
        ]
    )

    h += '<div class="hg-h3">Universal Negative Tags &nbsp;<span class="cn">通用负向标签</span></div>'
    h += _table(
        ["Tag / 标签", _cn("含义"), "What it prevents / 防止的问题"],
        [
            [_code("(worst quality:1.4)"),  _cn("最差质量"),        "Strongly discourages low-quality outputs."],
            [_code("(low quality:1.4)"),    _cn("低质量"),          "Discourages blurry/flat results."],
            [_code("normal quality"),        _cn("普通质量"),        "Blocks mediocre mid-tier results."],
            [_code("jpeg artifacts"),        _cn("JPEG压缩噪点"),    "Prevents compression artifacts."],
            [_code("blurry"),                _cn("模糊"),            "Forces sharper output."],
            [_code("out of focus"),          _cn("失焦"),            "Prevents soft/unfocused rendering."],
            [_code("extra fingers"),         _cn("多余手指"),        "Common defect — extra fingers on hands."],
            [_code("missing fingers"),       _cn("缺少手指"),        "Prevents finger count errors."],
            [_code("fused fingers"),         _cn("手指粘连"),        "Prevents merged/webbed fingers."],
            [_code("too many fingers"),      _cn("手指过多"),        "Variant of the finger defect."],
            [_code("(mutated hands:1.3)"),   _cn("变形的手"),        "Broad hand deformity prevention."],
            [_code("poorly drawn hands"),    _cn("手部绘制粗糙"),    "Improves overall hand quality."],
            [_code("poorly drawn face"),     _cn("面部绘制粗糙"),    "Improves face rendering quality."],
            [_code("bad anatomy"),           _cn("解剖结构错误"),    "General anatomy errors."],
            [_code("extra limbs"),           _cn("多余肢体"),        "Prevents extra arms/legs."],
            [_code("missing limbs"),         _cn("缺少肢体"),        "Prevents missing arms/legs."],
            [_code("(deformed:1.3)"),        _cn("变形"),            "Weighted deformity prevention."],
            [_code("disfigured"),            _cn("面目全非"),        "Severe deformity prevention."],
            [_code("watermark"),             _cn("水印"),            "Prevents watermark text in image."],
            [_code("signature"),             _cn("签名"),            "Prevents artist signature."],
            [_code("text"),                  _cn("文字"),            "Prevents random text in image."],
            [_code("cropped"),               _cn("裁剪/截断"),       "Prevents cut-off compositions."],
            [_code("out of frame"),          _cn("出画面"),          "Keeps subject within frame."],
        ]
    )
    h += _note("💡 Weights like <b>(worst quality:1.4)</b> DO work — the model will actively avoid "
               "those features. 1.2–1.4 is enough, and only on a few tags. "
               + _cn("负向提示词加权重是有效果的！(worst quality:1.4) 会让模型更强烈地回避低质量输出。"
                      "1.2–1.4 就够了，只给少数几个标签。"))
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 6 — Style & Camera Tags
# ═════════════════════════════════════════════════════════════════════════════
def style_tags_html() -> str:
    h = '<div class="hg-h2">🎨 Style & Camera Tags &nbsp;<span class="cn">风格与镜头标签</span></div>'

    h += '<div class="hg-h3">Art Style Tags &nbsp;<span class="cn">画风标签</span></div>'
    h += _table(
        ["Tag / 标签", _cn("中文"), "Effect / 效果"],
        [
            [_code("anime"),           _cn("动漫"),        "Japanese animation style."],
            [_code("manga"),           _cn("漫画"),        "Black and white comic style."],
            [_code("photorealistic"),  _cn("写实照片风"),  "Photo-like realism."],
            [_code("3D render"),       _cn("3D渲染"),       "CGI rendered look."],
            [_code("illustration"),    _cn("插画"),         "Digital art illustration style."],
            [_code("oil painting"),    _cn("油画"),         "Traditional oil painting texture."],
            [_code("watercolor"),      _cn("水彩"),         "Soft watercolor art style."],
            [_code("cel shading"),     _cn("赛璐璐着色"),   "Flat cartoon shading like anime game."],
            [_code("concept art"),     _cn("概念艺术"),     "Professional design/fantasy art feel."],
            [_code("pixel art"),       _cn("像素艺术"),     "Retro pixelated style."],
        ]
    )

    h += '<div class="hg-h3">Camera & Composition Tags &nbsp;<span class="cn">构图与镜头标签</span></div>'
    h += _table(
        ["Tag / 标签", _cn("中文"), "Effect / 效果"],
        [
            [_code("close-up"),        _cn("特写"),        "Tight crop on face/detail."],
            [_code("portrait"),        _cn("人像"),        "Head and shoulders framing."],
            [_code("full body"),       _cn("全身"),        "Full body shot."],
            [_code("upper body"),      _cn("上半身"),      "Chest and above."],
            [_code("from above"),      _cn("俯视"),        "Bird's-eye / top-down angle."],
            [_code("from below"),      _cn("仰视"),        "Upward angle, exaggerates legs/height."],
            [_code("from behind"),     _cn("背面"),        "View from behind the character."],
            [_code("dutch angle"),     _cn("荷兰角"),      "Tilted/dramatic camera angle."],
            [_code("wide shot"),       _cn("远景"),        "Environmental/landscape framing."],
            [_code("pov"),             _cn("第一人称视角"), "Point-of-view shot."],
            [_code("looking at viewer"), _cn("直视观众"),  "Character makes eye contact with camera."],
        ]
    )

    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 7 — SmartSplit & Hardware
# ═════════════════════════════════════════════════════════════════════════════
def hardware_html() -> str:
    h = '<div class="hg-h2">🔀 SmartSplit & Hardware &nbsp;<span class="cn">多设备并行加速</span></div>'

    h += _table(
        ["Component / 组件", "Role / 职责", _cn("说明")],
        [
            ["<b>ZLUDA v6</b>",
             "Translates CUDA calls to AMD HIP so AMD GPUs appear as NVIDIA to PyTorch. Primary backend.",
             _cn("将CUDA指令翻译为AMD HIP，让PyTorch/Diffusers把你的AMD GPU当作NVIDIA使用。由launch.bat自动启用。主要后端。")],
            ["<b>Native ROCm</b>",
             "AMD's own PyTorch for an RX 9070 XT or a 780M: 2–3 times as fast on the RX 9070 XT, no ZLUDA. Run <code>install_rocm.bat</code> once and <code>launch.bat</code> uses it by itself "
             "(<code>launch.bat --zluda</code> keeps ZLUDA). cuDNN/MIOpen stays on there. One GPU per start: <code>launch.bat --gpu N</code> picks it, Settings only shows it.",
             _cn("AMD官方PyTorch，适用于RX 9070 XT和780M：在RX 9070 XT上速度是ZLUDA的2–3倍，不需要ZLUDA。运行一次 install_rocm.bat，之后 launch.bat 会自动使用（launch.bat --zluda 可继续用ZLUDA）。此时cuDNN/MIOpen保持开启。")],
            ["<b>dGPU (RX 6800M / RX 6800 XT / RX 9070 XT)</b>",
             "Does nearly all the work: text encoders, UNet and VAE decode, via ZLUDA or native ROCm. Under ZLUDA cuDNN/MIOpen is disabled "
             "(its convolutions return wrong results under ZLUDA); PyTorch's native convolutions are used instead.",
             _cn("通过ZLUDA或原生ROCm运行文本编码、UNet去噪和VAE解码。ZLUDA下禁用cuDNN/MIOpen（其卷积在ZLUDA下结果错误），改用PyTorch原生卷积。")],
            ["<b>iGPU (780M / Vega / 610M)</b>",
             "Optional SDXL text encoding via ONNX DirectML — mainly useful on the DirectML backend "
             "(under ZLUDA the dGPU already encodes prompts in well under a second). Also used for VAE in SmartSplit (SD 1.5).",
             _cn("可选：通过ONNX DirectML运行SDXL文本编码——主要对DirectML后端有用（ZLUDA下独显编码提示词不到1秒）。SmartSplit模式下也可运行VAE解码。")],
            ["<b>NPU (XDNA1)</b>",
             "Detected, and it runs small quantized models, but not SD's float CLIP: that silently falls back to the CPU (same speed, no NPU use). iGPU provides the acceleration instead.",
             _cn("已检测到，可运行小型量化模型，但跑不了SD的浮点CLIP：会悄悄退回CPU（速度相同，NPU未被使用）。改由集显iGPU通过DML提供加速。")],
            ["<b>DirectML</b>",
             "Microsoft's GPU API, works on any DX12 GPU. Used for iGPU text encoding and as ZLUDA fallback.",
             _cn("微软通用GPU接口，支持所有DX12显卡。用于集显文本编码，也是ZLUDA不可用时的备用方案。")],
        ]
    )

    h += '<div class="hg-h3">Accelerated SDXL Text Encoding &nbsp;<span class="cn">SDXL加速文本编码</span></div>'
    h += """<ol style="color:#ecebf0;font-size:13px;line-height:2;">
<li>Go to <b>⚙️ Settings</b> tab → check <b>⚡ Accelerated SDXL text encoding (iGPU)</b>.</li>
<li>CLIP-L and OpenCLIP-G are exported to ONNX once per model (cached in <code>onnx_cache/</code>).</li>
<li>Subsequent runs use the integrated GPU via DirectML (the app finds it by name — DML device order differs per PC).
    On a 780M: ~115ms total vs ~6.4s CPU = <b>56× speedup</b>.</li>
<li>Quality is identical: cosine similarity >0.9998 vs CPU baseline.</li>
<li>Supports long prompts (>77 tokens): 75-token chunks cut at tag boundaries; BREAK starts a new one.</li>
<li>On a GPU backend (ZLUDA or native ROCm) it stays off and says why: the text encoders already run on the card (~0.5 s for a new prompt, a repeated one is cached), and the iGPU would save under 0.3 s while its export and sessions hold ~6 GB of memory. It is for the DirectML backend.</li>
</ol>
<div class="hg-note">""" + _cn(
        "启用步骤：进入设置标签页 → 勾选⚡加速SDXL文本编码 → 首次使用时自动导出ONNX（每模型一次）→ "
        "后续运行使用集显（780M上比CPU快56倍）。输出质量不变。ZLUDA / 原生 ROCm 下文本编码本来就在独显上运行，此项会保持关闭并说明原因（集显只能每个提示词省不到 0.3 秒，却要占约 6 GB 内存）；它是给 DirectML 后端用的。"
    ) + "</div>"

    h += '<div class="hg-h3">GPU Self-Test &nbsp;<span class="cn">GPU自检</span></div>'
    h += """<ol style="color:#ecebf0;font-size:13px;line-height:2;">
<li>Black/noisy images or NaN errors after a driver, ROCm or ZLUDA update? Run
    <code>run_zluda.bat selftest_zluda.py</code> (<code>run_rocm.bat</code> on native ROCm) in the <code>ImageGenApp</code> folder.</li>
<li>It compares GPU results for matrix multiply, convolution, attention and GroupNorm against the CPU
    and fails loudly if the GPU backend returns wrong numbers.</li>
<li>If generation suddenly becomes very slow, check the info line for <b>⚠ VRAM over-committed</b> —
    Windows spills to system RAM instead of reporting out-of-memory. Lower the resolution or batch size.</li>
</ol>
<div class="hg-note">""" + _cn(
        "驱动/ROCm/ZLUDA更新后出现黑图或NaN？在ImageGenApp目录运行 run_zluda.bat selftest_zluda.py（原生ROCm用 run_rocm.bat），"
        "它会对比GPU与CPU的计算结果。若生成突然变得极慢，查看信息栏是否出现“VRAM over-committed”——"
        "Windows显存不足时不会报错，而是溢出到系统内存，请降低分辨率或批量。"
    ) + "</div>"

    h += '<div class="hg-h3">SmartSplit (SD 1.5 Only) &nbsp;<span class="cn">多设备分流（仅SD 1.5）</span></div>'
    h += """<ol style="color:#ecebf0;font-size:13px;line-height:2;">
<li>Launch via <code>launch.bat</code> (ZLUDA or native ROCm must be active for dGPU detection).</li>
<li>Go to <b>⚙️ Settings</b> tab → <b>SmartSplit</b> section.</li>
<li>If it shows as <em>capable</em>, check <b>Enable SmartSplit</b>.</li>
<li>Choose Text Encoder device (CPU / iGPU — or NPU when one is detected) and VAE device (CPU / iGPU).</li>
<li>Click <b>Apply SmartSplit Config</b>.</li>
<li>Load any <b>SD 1.5</b> model — the SmartSplit pipe auto-builds.</li>
<li>⚠️ SmartSplit is <b>not used for SDXL</b> — SDXL uses the accelerated text encoding above instead.</li>
<li>⚠️ Nothing is offloaded to a <b>Vega-class iGPU</b> (Ryzen 2000–5000 and 7030-series APUs and the older A-series ones, e.g. an RX 6800M laptop's): its SD 1.5 VAE decode took 8 s against the RX 6800M's 0.5 s and then hung it (a driver reset of the GPU that drives the screen). SmartSplit and the accelerated text encoding say so and stay off there.</li>
</ol>
<div class="hg-note">""" + _cn(
        "SmartSplit仅适用于SD 1.5模型，将文本编码器和VAE分流到CPU/集显，释放独显显存。"
        "SDXL模型使用上面的加速文本编码方案。"
        "Vega 级集显（锐龙 2000–5000 及 7030 系列 APU、更早的 A 系列 APU，例如 RX 6800M 笔记本的集显）不会分到任何阶段：它的 SD 1.5 VAE 解码要 8 秒（RX 6800M 0.5 秒），随后卡死并触发驱动重置。"
    ) + "</div>"

    h += '<div class="hg-h3">VRAM Requirements &nbsp;<span class="cn">显存需求参考</span></div>'
    h += _table(
        ["Config / 配置", "Est. VRAM / 预估显存", _cn("说明")],
        [
            ["SD1.5, 512×512",             "~3.5 GB",  _cn("最低配置，适合4GB显卡。")],
            ["SD1.5, 768×768",             "~5.5 GB",  _cn("常用配置。")],
            ["SDXL, 1024×1024",            "~8–10 GB", _cn("建议 12 GB 显卡。")],
            ["SDXL, hires 1.5× (1248×1824)", "~10 GB",  _cn("12 GB 显卡够用。")],
            ["LoRAs, 1 to 3",              "almost nothing", _cn("LoRA 会合并进模型，几乎不多占显存。")],
            ["FLUX, 1024×1024",            "~12–16 GB", _cn("FLUX架构显存需求极高（本程序暂不支持 FLUX）。")],
        ]
    )
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Section 8 — Glossary
# ═════════════════════════════════════════════════════════════════════════════
def glossary_html() -> str:
    h = '<div class="hg-h2">📖 Glossary &nbsp;<span class="cn">术语表</span></div>'
    h += _table(
        ["Term / 术语", _cn("中文"), "Definition / 定义"],
        [
            ["Checkpoint",        _cn("大模型/基础模型"),  "The main model file (.safetensors / .ckpt). Everything else builds on top."],
            ["LoRA",              _cn("低秩适应微调"),     "Small add-on weight file that tweaks style/subject/behavior."],
            ["LyCORIS / LoCon",   _cn("高级LoRA变体"),     "Advanced LoRA variants with broader network coverage."],
            ["VAE",               _cn("变分自编码器"),     "Decoder that converts latents to pixels. Affects color."],
            ["Latent space",      _cn("潜空间"),           "Compressed mathematical representation of images the model works in."],
            ["Denoising",         _cn("去噪"),             "The core SD process: iteratively remove noise to form an image."],
            ["CFG Scale",         _cn("提示词引导强度"),   "How strictly the model follows your prompt vs its own creativity."],
            ["Sampler / Scheduler", _cn("采样器"),         "Algorithm controlling how denoising steps proceed."],
            ["Seed",              _cn("随机种子"),         "Number that initializes noise. Same seed + same settings = same image."],
            ["Embedding / TI",    _cn("文本嵌入/Textual Inversion"), "Another type of fine-tuning stored as small vector files."],
            ["Safetensors",       _cn("安全张量格式"),     "Safer model file format (.safetensors) replacing .ckpt/.pt."],
            ["SDXL",              _cn("SD扩展版/大分辨率版"), "Stable Diffusion XL — a larger model for pictures around 1024×1024."],
            ["img2img",           _cn("图生图"),           "Generate a new image using an existing image as starting point."],
            ["txt2img",           _cn("文生图"),           "Generate an image from text prompts alone."],
            ["Inpainting",        _cn("局部重绘"),         "Fill/edit masked regions of an existing image."],
            ["ControlNet",        _cn("控制网络"),         "Adds structural control (pose, depth, edges) to generation."],
            ["Trigger word",      _cn("触发词"),           "Keyword required to activate a LoRA's trained content."],
            ["PEFT",              _cn("参数高效微调"),     "Parameter-Efficient Fine-Tuning — the library powering multi-LoRA."],
            ["ZLUDA",             _cn("CUDA转AMD适配层"),  "AMD GPU CUDA emulation layer — makes AMD GPUs work with CUDA code."],
            ["DirectML",          _cn("微软通用GPU接口"),  "Microsoft's vendor-neutral GPU API for any DX12 capable GPU."],
            ["ONNX",              _cn("开放神经网络交换格式"), "Portable model format used for NPU/iGPU inference in SmartSplit."],
            ["UNet",              _cn("U型网络"),          "Core denoising network. The largest, most compute-intensive component."],
            ["CLIP",              _cn("对比语言-图像预训练"), "Text encoder that converts your prompt into vectors the model understands."],
        ]
    )
    return _wrap(h)


# ═════════════════════════════════════════════════════════════════════════════
# Public entry point — called from app.py
# ═════════════════════════════════════════════════════════════════════════════
def build_help_tab():
    """Build the full ❓ Help 帮助 tab. Call inside a gr.Blocks context."""
    import gradio as gr

    from backend.i18n import L, T
    titles = [("🪄 Start here", "🪄 新手指南"), ("🚀 Quick Start", "🚀 快速上手"), ("📝 Prompt Syntax", "📝 提示词语法"),
              ("⚙️ Generation Parameters", "⚙️ 生成参数"), ("🧩 Model Architecture", "🧩 模型架构"), ("🔗 LoRA & VAE", "🔗 LoRA 与 VAE"),
              ("🎓 LoRA Training Guide", "🎓 LoRA 训练指南"), ("✨ Quality Tag Cheatsheet", "✨ 质量标签速查表"),
              ("🎨 Style & Camera Tags", "🎨 风格与镜头标签"), ("🔀 SmartSplit & Hardware", "🔀 多设备分流与硬件"), ("📖 Glossary", "📖 术语表"),
              ("❓ Help", "❓ 帮助")]
    for en, zh in titles:
        T(en, zh)

    with gr.Tab("❓ Help"):
        gr.HTML(
            '<div style="background:#26262b;padding:10px 16px;border-radius:8px;margin-bottom:8px;">'
            '<span style="color:#cba6f7;font-size:15px;font-weight:700;">'
            + L("📚 NaviDiffusion — how it works", "📚 NaviDiffusion 使用说明") + '</span><br>'
            '<span style="color:#a5a3ad;font-size:13px;">'
            + L("New here? Open 🪄 Start here. The other sections explain every control in detail. The button at the top right switches the language.",
                "第一次用？先看 🪄 新手指南。后面各部分详细解释每个控件。右上角的按钮可以切换语言。") + '</span></div>'
        )

        with gr.Accordion("🪄 Start here", open=True):
            gr.HTML(start_here_html())

        with gr.Accordion("🚀 Quick Start", open=False):
            gr.HTML(quickstart_html())

        with gr.Accordion("📝 Prompt Syntax", open=False):
            gr.HTML(prompt_syntax_html())

        with gr.Accordion("⚙️ Generation Parameters", open=False):
            gr.HTML(parameters_html())

        with gr.Accordion("🧩 Model Architecture", open=False):
            gr.HTML(models_html())

        with gr.Accordion("🔗 LoRA & VAE", open=False):
            gr.HTML(lora_vae_html())

        with gr.Accordion("🎓 LoRA Training Guide", open=False):
            gr.HTML(lora_training_html())

        with gr.Accordion("✨ Quality Tag Cheatsheet", open=False):
            gr.HTML(quality_tags_html())

        with gr.Accordion("🎨 Style & Camera Tags", open=False):
            gr.HTML(style_tags_html())

        with gr.Accordion("🔀 SmartSplit & Hardware", open=False):
            gr.HTML(hardware_html())

        with gr.Accordion("📖 Glossary", open=False):
            gr.HTML(glossary_html())
