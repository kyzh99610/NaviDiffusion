"""
app.py — NaviDiffusion
Tabbed Gradio web UI for local Stable Diffusion image generation, upscaling,
and Civitai model management, with ZLUDA / ROCm / DirectML / CPU support.

Start via:  launch.bat  (Windows, ZLUDA)
       or:  python app.py [--port 7860] [--lan] [--share] [--password X]
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path

# The portable Python that setup installs doesn't look in the script's own folder: this has to come before the app's own imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import safe_write
from typing import Any


# ── Command line + "already running?" check ──────────────────────────────────
# Runs before torch/diffusers are imported, so a second double-click on
# launch.bat reopens the running app in about a second instead of after a
# full start-up (and instead of crashing on the busy port).
def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NaviDiffusion")
    parser.add_argument("--port",   type=int,  default=7860, help="Server port")
    parser.add_argument("--host",   type=str,  default="127.0.0.1")
    parser.add_argument("--share",  action="store_true", help="Create a public Gradio share link, behind a login")
    parser.add_argument("--lan",    action="store_true", help="Open to the home network (phone, tablet), behind a login")
    parser.add_argument("--password", type=str, default="", help="Password of the login (default with --share / --lan: a new one every start)")
    parser.add_argument("--no-browser", action="store_true", help="Don't open the browser automatically")
    return parser.parse_args(argv)


LOGIN_USER = "navi"


def _login(args: argparse.Namespace, environ=os.environ) -> tuple[str, str] | None:
    """(user, password) the page asks for, or None for an app only this PC can reach. Whoever opens the page can see every picture,
    start downloads and point the folder tools at any folder, so --share and --lan never run without a password. It is kept in
    IMAGEGEN_PASSWORD, where Studio Loop (a child process) finds it."""
    import secrets
    if args.lan:
        args.host = "0.0.0.0"
    open_to_others = args.share or args.host not in ("127.0.0.1", "localhost", "::1")
    password = (args.password or environ.get("IMAGEGEN_PASSWORD", "")).strip()
    if not password and not open_to_others:
        return None
    if open_to_others and password and len(password) < 8:
        sys.exit("[Launch] The password needs at least 8 characters: others can reach this page.")
    password = password or secrets.token_urlsafe(9)
    environ["IMAGEGEN_PASSWORD"] = password
    return LOGIN_USER, password


def _lan_address() -> str:
    """This PC's address in the home network ('' without one). Connecting a UDP socket only picks the route, nothing is sent."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return ""


def _claim_port(args: argparse.Namespace) -> bool:
    """False if NaviDiffusion already runs on args.port (it gets opened instead).
    If another program owns the port, args.port moves to the next free one."""
    import socket, urllib.request, webbrowser
    host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host

    def busy(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0

    if not busy(args.port):
        return True
    url = f"http://{host}:{args.port}/"
    try:
        page = urllib.request.urlopen(url, timeout=3).read(4096).decode("utf-8", "replace")
    except Exception:
        page = ""
    if "NaviDiffusion" in page or "ImageGen Studio" in page:   # an older copy, from before the rename
        print(f"[Launch] NaviDiffusion is already running at {url} — opening it.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return False
    free = next((p for p in range(args.port + 1, args.port + 20) if not busy(p)), None)
    if free is None:
        print(f"[Launch] Port {args.port} and the next 19 are busy — pass --port N.", flush=True)
        return False
    print(f"[Launch] Port {args.port} is used by another program — using {free} instead.", flush=True)
    args.port = free
    return True


_ARGS = None
_LOGIN = None
if __name__ == "__main__":
    _ARGS = _parse_args()
    _LOGIN = _login(_ARGS)
    if not _claim_port(_ARGS):
        sys.exit(0)

# Suppress noisy-but-harmless warnings from diffusers / DML JIT tracing
warnings.filterwarnings("ignore", category=FutureWarning, module="diffusers")
warnings.filterwarnings("ignore", message=".*TracerWarning.*")
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")   # FutureWarning in 4.44
warnings.filterwarnings("ignore", category=UserWarning, message=".*device_type of 'cuda'.*")

# Suppress the CLIP tokenizer "sequence longer than 77 tokens" warning.
# When Compel is active (truncate_long_prompts=False), long prompts are handled
# by chunk-encoding — the warning is a false alarm from the underlying HF tokenizer.
import logging as _logging
_logging.getLogger("transformers.tokenization_utils_base").setLevel(_logging.ERROR)
# Suppress Windows asyncio connection-reset noise (harmless browser disconnect events)
_logging.getLogger("asyncio").setLevel(_logging.CRITICAL)
# Suppress Gradio/uvicorn WebSocket chatter (harmless reconnect events on slow callbacks)
_logging.getLogger("uvicorn.error").setLevel(_logging.CRITICAL)
_logging.getLogger("gradio").setLevel(_logging.WARNING)

# ── Ensure app directory is on sys.path regardless of cwd ─────────────────────
# This lets `import config` and `from backend.x import y` work when Python is
# invoked with an absolute path (e.g. via zluda.exe -- python C:\...\app.py).
_APP_DIR = Path(__file__).parent.resolve()
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
os.chdir(_APP_DIR)   # also set cwd so relative paths in config.py resolve correctly

# config first: it sets HF_HOME (and the ZLUDA env), and huggingface_hub — imported by gradio —
# reads its cache location only once, at import time.
import config  # noqa: F401
# Native crashes (access violations inside torch / safetensors / ZLUDA) otherwise end the process
# with no Python traceback at all — this prints where Python was when it happened.
import faulthandler
faulthandler.enable(all_threads=True)
import gradio as gr
if int(gr.__version__.split(".")[0]) < 6:                       # new code on an old install: say what to do, not a traceback
    raise SystemExit(f"[ERROR] This version of NaviDiffusion needs newer packages (Gradio 6, found {gr.__version__}).\n"
                     "        Native ROCm (RX 9070 XT, 780M): run install_rocm.bat.  Everything else: run installer\\setup.bat.\n"
                     "        Models, settings and pictures stay where they are.")
from PIL import Image, ImageFile
# Off (it was on): with it a truncated upload decoded silently into a half-black picture that img2img / inpaint /
# upscale then used (round 4: an inpaint source read as its first 19 rows). Readers that browse files (History,
# PNG Info, metadata) catch the error themselves.
ImageFile.LOAD_TRUNCATED_IMAGES = False

# ── Local imports ──────────────────────────────────────────────────────────────
from config import (
    APP_DIR, OUTPUTS_DIR, DEVICE, CIVITAI_API_KEY, HF_TOKEN,
    DEFAULT_STEPS, DEFAULT_CFG, DEFAULT_WIDTH, DEFAULT_HEIGHT,
    DEFAULT_NEGATIVE, set_active_gpu,
    PRESETS_SD15, PRESETS_XL, SETTINGS_DIR,
    save_api_key as _persist_key, load_api_key as _load_key,
)
from backend.hardware_detector import get_profile, GPUInfo, NPUInfo
from backend.sd_pipeline    import SDPipeline, SCHEDULER_MAP
from backend import records as _records
from backend import i18n as _i18n
from backend.i18n import T, L     # 中文 / English: T(en, zh) registers the Chinese of a hint / button, L(en, zh) = HTML that shows the chosen language
from backend import colour as _colour
from backend import gen_view as _gen_view
from backend import pose_control as _pose
from backend import composition as _comp
from backend.upscaler       import Upscaler
from backend.civitai_client import CivitaiClient, scrub as _civ_scrub
from backend.model_manager  import (
    list_checkpoints, list_loras, list_vaes, list_upscalers,
    model_dir_summary, short_name, get_model_info,
)
from backend.trigger_reader import render_triggers_html, batch_fetch_sidecars
from backend.tag_fetcher import I2I_ENHANCER_TAGS, fetch_danbooru_tags_html
from backend.vram_estimator import (
    estimate_generate, estimate_upscale, estimate_watermark,
    get_total_vram_mb, vram_bar_html,
)

from backend.smartsplit_pipeline import (
    SmartSplitPipeline, SmartSplitConfig, SmartSplitCapability,
    detect_smartsplit_capability,
)
from backend.help_content import build_help_tab
from backend.sdxl_pipeline import SDXLPipeline
from backend.png_info import read_png_info, format_png_info_html
from backend.prompt_tools import (merge_prompts, tidy_prompt, token_report_html, insert_after_quality,
                                  preload_tokenizer, tokenizer_ready)
# torch must be imported on this thread first: the preload thread imports transformers → torch, and
# two first imports of torch at once deadlock (_DeadlockError). On the GPU paths config already did
# it; with FORCE_CPU (--cpu) nothing had, and the app died at start-up.
import torch  # noqa: E402,F401
preload_tokenizer()
from backend.lora_keywords import chips_for, lora_keywords

try:                                   # Settings → Prompt weights (saved choice)
    import json as _j0
    from backend.prompt_syntax import set_emphasis as _set_emphasis, DEFAULT_MODE as _EMPH_DEFAULT
    if not os.environ.get("IMAGEGEN_TESTS"):         # the suite runs on the shipped default, not on the user's saved choice
        _set_emphasis(_j0.loads((SETTINGS_DIR / "_prefs.json").read_text(encoding="utf-8")).get("emphasis", _EMPH_DEFAULT))
except Exception:
    pass
try:                                   # Settings → Eye style (saved choice)
    from backend.detail_tools import set_eye_style as _set_eye_style
    if not os.environ.get("IMAGEGEN_TESTS"):         # the suite runs on the shipped defaults, not on the user's saved choice (round 34: a saved 'Natural' failed the Eye style test)
        _set_eye_style(_j0.loads((SETTINGS_DIR / "_prefs.json").read_text(encoding="utf-8")).get("eye_style", "round"))
except Exception:
    pass
try:                                   # Settings → Negative hygiene (saved choice; default on)
    from backend import neg_hygiene as _nh0
    if not os.environ.get("IMAGEGEN_TESTS"):
        _nh0.set_on(_j0.loads((SETTINGS_DIR / "_prefs.json").read_text(encoding="utf-8")).get("neg_hygiene", True))
except Exception:
    pass
try:                                   # Settings → Cool mode / pause while hot (saved choices)
    from backend import sampling as _smp0, thermal as _thm0
    _thm0.apply_saved(_j0.loads((SETTINGS_DIR / "_prefs.json").read_text(encoding="utf-8")), _smp0)
except Exception:
    pass

# ── Singleton service objects (created once at startup) ────────────────────────
sd       = SDPipeline()       # active pipeline — swapped to SDXLPipeline when SDXL model loaded
_sd15    = sd                 # keep reference for quick switch-back
_sdxl    = SDXLPipeline()     # dedicated SDXL / Pony / Illustrious pipeline
upscaler = Upscaler()


def _release_generation_models() -> bool:
    was = _sd15.pipe is not None or _sdxl.pipe is not None
    _sd15._unload()
    _sdxl._unload()
    return was


from backend import memory_guard as _memory      # noqa: E402
_memory.register("Real-ESRGAN", upscaler.release)
_memory.register("the Generate tab's model", _release_generation_models, last=True)
civitai  = CivitaiClient()

# ── Bridge: SD 1.5 LoRAs to restore after the model was freed for the SDXL stage ──
_bridge_sd15_loras: dict[str, dict] = {}
# Both models stay loaded on a big card, but they also count against Windows' commit limit: with an SDXL model and earlier jobs' memory held, a Bridge run on a
# 32 GB PC with the default page file reached 0.3 GB free (RX 9070 XT, native ROCm). Free commit (GB) a stage wants before the other model is let go: an SD 1.5 load + first picture took 5.4.
BRIDGE_COMMIT_SD15_GB = 7.0
BRIDGE_COMMIT_SDXL_GB = 5.0

# ── SmartSplit state ───────────────────────────────────────────────────────────
_smartsplit_cap:    SmartSplitCapability | None = None
_smartsplit_cfg:    SmartSplitConfig            = SmartSplitConfig(enabled=False)
_smartsplit_pipe:   SmartSplitPipeline | None   = None

# ── Generation abort flag ──────────────────────────────────────────────────────
_generation_abort = threading.Event()
try:                                   # Stop ends a cool-mode pause early
    from backend import sampling as _smp1
    _smp1.should_stop = _generation_abort.is_set
except Exception:
    pass
_autoloop_active  = threading.Event()   # set = looping, clear = stopped
# One GPU job at a time. Gradio's shared queue slot alone isn't enough: a Stop with `cancels=`
# cancelled the asyncio task and handed the slot to the next job while the stopped job's thread
# was still loading / sampling (audit F-02b). This lock is held for the whole job.
# A plain Lock, not an RLock: Gradio steps generator jobs (Auto-Loop, outfit batch) on pool threads, so
# the thread that releases it may not be the one that took it — an RLock then raises "cannot release
# un-acquired lock" and stays held, hanging every later GPU job. No GPU job calls another one.
_GPU_LOCK = threading.Lock()


def gpu_job(fn):
    """Mark `fn` as a GPU job; `_serialize_gpu_events` puts it in the shared queue slot and runs it
    under `_GPU_LOCK` (generators hold the lock until they finish)."""
    fn._gpu_job = True
    return fn


def _locked(fn):
    import functools, inspect
    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def gen(*a, **k):
            with _GPU_LOCK:
                yield from fn(*a, **k)
        return gen

    @functools.wraps(fn)
    def run(*a, **k):
        with _GPU_LOCK:
            return fn(*a, **k)
    return run

class _GenerationAborted(Exception):
    """Raised inside generation callbacks to cleanly stop an in-progress run."""
    pass

# ── Civitai search state (stored between calls) ────────────────────────────────
_search_results: list[dict[str, Any]] = []
_search_all_results: list[dict[str, Any]] = []  # full result set (all pages)
_search_page: int = 0  # current page index (0-based)
_current_model:  dict[str, Any] | None = None
_RESULTS_PER_PAGE = 20


def _fmt_elapsed(seconds: float) -> str:
    """Format seconds into human-readable H:MM:SS or M:SS."""
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


# ═════════════════════════════════════════════════════════════════════════════
# Helper: device status banner
# ═════════════════════════════════════════════════════════════════════════════
def _device_badge(device: str | None = None) -> str:
    import config as _cfg
    dev = device or _cfg.DEVICE
    color_map = {"cuda": "#a6e3a1", "directml": "#a6e3a1", "privateuseone": "#a6e3a1", "cpu": "#f38ba8"}
    label_map = {"cuda": "🟦 ROCm (native)" if _cfg.NATIVE_ROCM else "🟦 CUDA / ZLUDA (ROCm)", "directml": "🟩 DirectML", "privateuseone": "🟩 DirectML", "cpu": "🟥 CPU"}
    base = dev.split(":")[0]
    color = color_map.get(base, "#ecebf0")
    label = label_map.get(base, dev)
    from backend.theme import pill
    return pill(label.split(' ', 1)[-1] if base in label_map else label, color)


def _gpu_choice_label(g: GPUInfo) -> str:
    vram = f"{round(g.vram_mb / 1024)} GB" if g.vram_mb >= 1024 else f"{g.vram_mb} MB"
    tag  = "[iGPU]" if g.is_igpu else "[dGPU]"
    rdna = f"RDNA{g.rdna_gen}" if g.rdna_gen else "GPU"
    star = "★ " if g == get_profile().best_gpu else ""
    return f"{star}GPU {g.index}: {g.name}  {tag}  {vram}  {rdna}"


def _native_gpu_note() -> str:
    """Native ROCm runs one GPU per start (config.py hides the rest before torch loads), so another GPU means a restart: which --gpu number is which."""
    from backend import rocm_env
    devs = rocm_env.gpu_devices(unfiltered=True)
    picks = ", ".join(f"--gpu {i} = {d['name']} ({d['arch']})" for i, d in enumerate(devs)) or "--gpu N"
    return T(f"★ = in use. Native ROCm runs one GPU per start: to use another one, close the app and start launch.bat with {picks}.",
             f"★ = 正在用的 GPU。native ROCm 每次启动只用一个 GPU：想换，就关掉 app，用 launch.bat 加参数重新启动（{picks}）。")


def _npu_badge(npu: NPUInfo) -> str:
    from backend.theme import pill
    return pill(f'NPU: {npu.name}', '#cba6f7' if npu.available else '#55545d')


# ═════════════════════════════════════════════════════════════════════════════
# Prompt presets & compatibility helpers
# ═════════════════════════════════════════════════════════════════════════════
# Universal negative prompt building blocks
_NEG_ANATOMY = (
    "bad anatomy, bad hands, bad feet, bad face, bad proportions, "
    "extra fingers, missing fingers, fused fingers, too many fingers, (mutated hands:1.3), "
    "poorly drawn hands, poorly drawn face, extra limbs, missing limbs, "
    "floating limbs, disconnected limbs, extra arms, extra legs, "
    "missing arms, missing legs, extra head, multiple heads, cloned face, duplicate"
)
_NEG_QUALITY = (
    "(worst quality:1.4), (low quality:1.4), normal quality, "
    "jpeg artifacts, compression artifacts, blurry, out of focus, noisy, grainy, "
    "oversaturated, washed out, watermark, signature, text, logo, username, "
    "speech bubble, border, cropped, out of frame, cut off"
)
_NEG_ARTIFACTS = (
    "(deformed:1.3), disfigured, malformed limbs, mutation, morbid, "
    "grotesque, ugly, draft, tiling, clipping"
)
_NEG_SFW  = f"{_NEG_QUALITY}, {_NEG_ANATOMY}, {_NEG_ARTIFACTS}"
_NEG_NSFW = f"censored, mosaic, censor bar, pixel censor, black bar, {_NEG_SFW}"
_NEG_PONY = (
    f"score_1, score_2, score_3, score_4, censored, mosaic, "
    f"{_NEG_QUALITY}, {_NEG_ANATOMY}, {_NEG_ARTIFACTS}"
)

_PROMPT_PRESETS: dict[str, dict[str, str]] = {
    # ── SFW quality boosters ─────────────────────────────────────────────────
    "SD 1.5 · Anime quality": {
        "pos": "masterpiece, best quality, highly detailed, (8k, best quality:1.2), 1girl, solo, anime, beautiful detailed eyes, cinematic lighting",
        "neg": f"((monochrome)), ((grayscale)), lowres, {_NEG_SFW}",
    },
    "SD 1.5 · Photorealistic": {
        "pos": "RAW photo, 8k uhd, dslr, masterpiece, best quality, (photorealistic:1.4), highly detailed, sharp focus, film grain, bokeh",
        "neg": f"drawing, painting, sketch, cartoon, anime, {_NEG_SFW}",
    },
    "SDXL / Illustrious / NoobAI · Anime": {
        "pos": "masterpiece, best quality, ultra-detailed, 8k resolution, anime, vibrant colors, sharp lines, professional illustration, 1girl",
        "neg": f"{_NEG_SFW}",
    },
    "SDXL · Photorealistic": {
        "pos": "professional RAW photo, DSLR quality, bokeh, sharp focus, masterpiece, best quality, 8k uhd, film grain, Fujifilm XT3",
        "neg": f"illustration, painting, drawing, art, sketch, anime, cartoon, {_NEG_SFW}",
    },
    "Pony / NoobAI · Quality tokens": {
        "pos": "score_9, score_8_up, score_7_up, masterpiece, best quality, ultra-detailed, 1girl, solo",
        "neg": _NEG_PONY,
    },
    "General · Quality Boost": {
        "pos": "masterpiece, best quality, ultra-detailed, sharp focus, professional, 8k",
        "neg": _NEG_SFW,
    },
    # ── Character-focused presets ─────────────────────────────────────────
    "🎯 Character Portrait · Pony/IL": {
        "pos": "score_9, score_8_up, score_7_up, masterpiece, best quality, ultra-detailed, 1girl, solo, upper body, looking at viewer, beautiful detailed eyes, sharp focus, cinematic lighting, professional illustration",
        "neg": _NEG_PONY,
        "steps": 35, "cfg": 6.5, "width": 832, "height": 1216,
    },
    "🎯 Character Full Body · Pony/IL": {
        "pos": "score_9, score_8_up, score_7_up, masterpiece, best quality, ultra-detailed, 1girl, solo, full body, standing, beautiful detailed eyes, sharp focus, cinematic lighting, professional illustration, detailed background",
        "neg": _NEG_PONY,
        "steps": 35, "cfg": 6.5, "width": 832, "height": 1216,
    },
}

# Quick-insert tag chips grouped by category (used by the 🏷️ Quick Tags bar)
_TAG_CATEGORIES: dict[str, list[str]] = {
    "✨ Quality": [
        "masterpiece", "best quality", "ultra-detailed", "8k uhd",
        "sharp focus", "HDR", "film grain", "bokeh", "high resolution",
        "RAW photo", "professional", "cinematic lighting",
    ],
    "🎨 Style": [
        "anime", "photorealistic", "illustration", "3D render",
        "oil painting", "watercolor", "digital art", "cel shading",
        "painterly", "concept art", "pixel art",
    ],
    "👤 Subject": [
        "1girl", "1boy", "solo", "2girls", "multiple girls",
        "couple", "group", "female focus", "male focus", "animal",
    ],
    "🌄 Scene": [
        "outdoors", "indoors", "city", "forest", "beach", "night",
        "sunset", "rain", "snow", "starry sky", "cafe", "classroom",
    ],
    "🎭 Expression / Pose": [
        "smile", "blush", "looking at viewer", "closed eyes", "surprised",
        "standing", "sitting", "walking", "arms up", "hand on hip",
    ],
    "👗 Outfit": [
        "dress", "school uniform", "suit", "hoodie", "armor", "kimono",
        "casual clothes", "hat", "glasses", "scarf",
    ],
    "🚫 Negative tags": [
        "worst quality", "low quality", "bad anatomy", "extra limbs",
        "missing fingers", "blurry", "watermark", "text",
        "ugly", "deformed", "signature",
    ],
}


def _sdxl_lineage(path: str, is_lora: bool) -> str | None:
    """'pony' / 'illustrious' for an SDXL file when its metadata or name says so."""
    import re as _re
    if not is_lora:
        try:
            from backend.sd_pipeline import _model_family
            fam = _model_family(path)
            return fam if fam in ("pony", "illustrious") else None
        except Exception:
            return None
    try:
        import json as _j, struct as _st
        with open(path, "rb") as f:
            n = _st.unpack("<Q", f.read(8))[0]
            meta = (_j.loads(f.read(n)) if 2 < n < 100 << 20 else {}).get("__metadata__") or {}
    except Exception:
        meta = {}
    base = " ".join(str(meta.get(k, "")) for k in ("ss_sd_model_name", "modelspec.title", "ss_base_model")).lower()
    # "290640" is Pony Diffusion V6 XL's Civitai version id (trainers often keep the download name)
    if "pony" in base or _re.search(r"(^|\D)290640(\D|$)", base):
        return "pony"
    if any(x in base for x in ("illustrious", "noob", "wai")):
        return "illustrious"
    return None


def _infer_base(name: str) -> str:
    """Infer SD base model type from Civitai sidecar JSON or filename heuristics."""
    import json, re
    from config import LORAS_DIR, CHECKPOINTS_DIR
    # 1) Try Civitai sidecar JSON first (most reliable)
    for search_dir in (LORAS_DIR, CHECKPOINTS_DIR):
        sidecar = search_dir / (name + ".civitai.json") if search_dir else None
        if sidecar and sidecar.exists():
            try:
                bm = json.loads(sidecar.read_text(encoding="utf-8")).get("baseModel", "").lower()
                if "pony" in bm:
                    return "pony"
                if "illustrious" in bm or "noob" in bm:
                    return "illustrious"
                if "sdxl" in bm or "xl" in bm:
                    return "sdxl"
                if "sd 1" in bm or "sd1" in bm:
                    return "sd15"
                if "sd 2" in bm or "sd2" in bm:
                    return "sd2"
                if "flux" in bm:
                    return "flux"
            except Exception:
                pass
    # 2) The safetensors header knows the architecture for sure — names like
    #    "perfectdeliberate_v8" (SDXL) or "foo_v2" (SD 1.5) fool the heuristics below.
    from backend.model_manager import checkpoint_arch, lora_arch
    try:
        in_loras = Path(str(name)).resolve().is_relative_to(LORAS_DIR.resolve())
    except Exception:
        in_loras = False
    arch = (lora_arch if in_loras else checkpoint_arch)(str(name))
    if arch in ("sd1", "sd2"):
        return {"sd1": "sd15", "sd2": "sd2"}[arch]
    # 2b) SDXL lineage (Pony vs Illustrious/NoobAI): a LoRA's training metadata names the base
    #     it was trained on; checkpoints go through the pipeline's own family detection
    if arch == "sdxl":
        lineage = _sdxl_lineage(str(name), in_loras)
        if lineage:
            return lineage
    # 3) Filename heuristics (for sdxl: tells Pony / Illustrious apart)
    n = Path(name).stem.lower()
    if "flux" in n:
        return "flux"
    if "pony" in n:
        return "pony"
    if any(x in n for x in ("illustrious", "noobai")):
        return "illustrious"
    # "IL" / "ill" as standalone token (e.g. IL_mymodel, style-IL, _ill)
    if re.search(r'(?:^|[-_ ])il(?:l)?(?:[-_ .]|$)', n):
        return "illustrious"
    if arch == "sdxl" or "sdxl" in n or re.search(r'(?:^|[-_ .])xl(?:[-_ .]|$)', n):
        return "sdxl"
    if any(x in n for x in ("v2", "sd2", "2-1", "2.1", "768-v")):
        return "sd2"
    if any(x in n for x in ("1-5", "1.5", "sd1", "sd15", "dreamshaper", "deliberate", "realistic")):
        return "sd15"
    return "unknown"


# ═════════════════════════════════════════════════════════════════════════════
# User prompt presets & generation settings persistence
# ═════════════════════════════════════════════════════════════════════════════
import json as _json

def _ocr_langs(langs_str) -> list[str]:
    """EasyOCR language list: English plus at most one other script (it refuses ch_sim with ja/ko)."""
    langs = [l.strip() for l in str(langs_str or "en").replace("+", " ").split() if l.strip()] or ["en"]
    other = [l for l in langs if l != "en"][:1]
    return (["en"] if "en" in langs or not other else []) + other


def _safe_name(name) -> str:
    """A preset / settings name usable as a file name: no folders ("../x"), no characters
    Windows forbids, no reserved device names (CON, NUL…). '' if nothing is left."""
    import re
    # leading "_" / "." are stripped too: "_name" files are the app's own (_last_session…)
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip().lstrip("._ ").rstrip(". ")
    if n.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                   *(f"LPT{i}" for i in range(1, 10))}:
        n = "_" + n
    return n[:120]


def _user_preset_dir(model_family: str | None = None) -> Path:
    """Return the correct presets subfolder based on current model family."""
    fam = model_family or getattr(sd, "model_family", "sd15")
    if fam in ("sdxl", "pony", "illustrious"):
        return PRESETS_XL
    return PRESETS_SD15


def _list_user_presets(model_family: str | None = None) -> list[str]:
    """List saved user prompt presets for the active model family."""
    d = _user_preset_dir(model_family)
    return sorted(p.stem for p in d.glob("*.txt") if p.is_file())


def _load_user_preset(name: str, model_family: str | None = None) -> str:
    """Read a saved prompt preset by name. Returns prompt text or empty."""
    name = _safe_name(name)
    f = _user_preset_dir(model_family) / f"{name}.txt"
    if name and f.is_file():
        return f.read_text(encoding="utf-8", errors="replace").strip()
    return ""


def _save_user_preset(name: str, prompt: str, model_family: str | None = None) -> str:
    """Save current positive prompt as a named preset. Returns status message."""
    name = _safe_name(name)
    if not name:
        return "❌ Preset name cannot be empty."
    if not (prompt or "").strip():
        return "❌ Prompt is empty — nothing to save."
    f = _user_preset_dir(model_family) / f"{name}.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(prompt.strip(), encoding="utf-8")
    fam = "XL/Pony/IL" if f.parent == PRESETS_XL else "SD 1.5"
    return f"✅ Saved preset '{name}' ({fam})"


def _delete_user_preset(name: str, model_family: str | None = None) -> str:
    """Delete a saved user preset."""
    name = _safe_name(name)
    if not name:
        return ""
    f = _user_preset_dir(model_family) / f"{name}.txt"
    if f.is_file():
        f.unlink()
        return f"✅ Deleted preset '{name}'"
    return f"❌ Preset '{name}' not found."


def _save_generation_settings(prompt, neg_prompt, scheduler, steps, cfg,
                              width, height, batch, seed, name="", model=None, vae=None,
                              lora_slots=None, auto_quality=None, extra=None, example=None) -> str:
    """Save all current generation settings to a JSON file (format 2: + checkpoint / VAE /
    LoRA slots with weights / auto-quality / hires, face detail, boosters… as set in the UI)."""
    sname = _settings_name(name) or "last_settings"
    # casefold: Windows file names aren't case-sensitive, so "API_KEYS" is api_keys.json
    if sname.casefold() in _RESERVED_SETTINGS or sname.startswith("_"):
        return f"❌ '{sname}' is a reserved name — choose another."
    steps, cfg, width, height, batch, seed, _, _ = _clean_gen_args(steps, cfg, width, height, batch, seed)
    slots = [[Path(str(l)).name if l and l != "none" else "none", round(float(_num(w, 0.8)), 3)]
             for l, w in (lora_slots or [])][:3]
    data = {
        "format": 2,
        "prompt": prompt or "", "negative_prompt": neg_prompt or "",
        "scheduler": scheduler, "steps": steps, "cfg_scale": cfg,
        "width": width, "height": height,
        "batch_size": batch, "seed": seed,
        "model": str(model or getattr(sd, "current_model", "") or ""),
        "model_family": getattr(sd, "model_family", ""),
        # older readers: the names of the LoRAs in use
        "loras": [Path(n).stem for n, _ in slots if n != "none"] if lora_slots is not None
        else getattr(sd, "loaded_loras", []),
    }
    if lora_slots is not None:
        data["lora_slots"] = slots
    if vae is not None:
        data["vae"] = Path(str(vae)).name if vae and vae != "none" else "none"
    if auto_quality is not None:
        data["auto_quality"] = bool(auto_quality)
    if extra is not None:
        data["extra"] = _clean_extra(extra)
    if example:
        data["example_image"] = Path(str(example)).name
    f = SETTINGS_DIR / f"{sname}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    safe_write.write_text(f, _json.dumps(data, indent=2, ensure_ascii=False))
    return f"✅ Settings saved as '{sname}'"


# settings/ also holds api_keys.json and the auto-saved session — never list or overwrite those
_RESERVED_SETTINGS = {"api_keys"}


# a saved setting may sit in ONE level of sub-folder ("outfits/summer dress"); these folders are the app's own
_RESERVED_SETTING_DIRS = {"characters", "loop", "poses", "composition", "cache", "temp", "wildcards"}


def _setting_group_ok(group: str) -> bool:
    return bool(group) and not group.startswith((".", "_")) and group.casefold() not in _RESERVED_SETTING_DIRS


def _settings_name(name) -> str:
    """A saved-setting name: 'name' or 'group/name' (one folder level, each part made safe by _safe_name).
    '../x', reserved folders and deeper paths fall back to the last part."""
    import re
    parts = [p for p in re.split(r"[\\/]+", str(name or "")) if p.strip()]
    if not parts:
        return ""
    leaf = _safe_name(parts[-1])
    raw = parts[-2].strip() if len(parts) > 1 else ""
    group = _safe_name(raw) if _setting_group_ok(raw) else ""
    return f"{group}/{leaf}" if leaf and _setting_group_ok(group) else leaf


def _list_saved_settings() -> list[str]:
    top = sorted(p.stem for p in SETTINGS_DIR.glob("*.json")
                 if p.is_file() and p.stem.casefold() not in _RESERVED_SETTINGS
                 and not p.stem.startswith("_"))
    grouped = sorted(f"{d.name}/{p.stem}" for d in SETTINGS_DIR.iterdir() if d.is_dir() and _setting_group_ok(d.name)
                     for p in d.glob("*.json") if p.is_file() and not p.stem.startswith("_"))
    return grouped + top


# ── Last session (restored on startup) ──────────────────────────────────────
_LAST_SESSION_FILE = SETTINGS_DIR / "_last_session.json"


def _read_last_session() -> dict:
    try:
        return _json.loads(_LAST_SESSION_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


_LAST_BRIDGE_FILE = SETTINGS_DIR / "_last_bridge.json"   # separate: Generate rewrites its own file


def _read_last_bridge() -> dict:
    try:
        return _json.loads(_LAST_BRIDGE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_last_session(data: dict) -> None:
    try:
        safe_write.write_text(_LAST_SESSION_FILE, _json.dumps(data, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"[Session] Could not save last session: {e}")


# Gradio ignores server-side Accordion(open=...) updates, so open it client-side
_OPEN_I2I_JS = """
() => {
  const h = [...document.querySelectorAll('.label-wrap')].find(e => e.innerText.includes('Image-to-Image'));
  if (h && !h.classList.contains('open')) h.click();
  if (h) h.scrollIntoView({behavior: 'smooth', block: 'center'});
}
"""


# Native resolutions per model family ("label → W×H" parsed by _parse_size_preset)
_SIZE_PRESETS = [
    "SD 1.5 · 512×512 square",
    "SD 1.5 · 512×768 portrait",
    "SD 1.5 · 768×512 landscape",
    "SDXL · 1024×1024 square",
    "SDXL · 832×1216 portrait",
    "SDXL · 1216×832 landscape",
    "SDXL · 896×1152 portrait",
    "SDXL · 768×1344 tall",
    "SDXL · 1344×768 wide",
]


def _size_preset_now(ls: dict) -> str:
    """What the Size preset dropdown shows at start: the preset that matches the (restored) Width × Height, else '<W>×<H>'."""
    try:
        wh = (int(ls.get("width", DEFAULT_WIDTH)), int(ls.get("height", DEFAULT_HEIGHT)))
    except Exception:
        wh = (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    return next((p for p in _SIZE_PRESETS if _parse_size_preset(p) == wh), f"{wh[0]}×{wh[1]}")


def _parse_size_preset(label: str | None):
    import re
    m = re.search(r"(\d+)×(\d+)", label or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


_num = _records.num                                  # moved to backend/records.py (round 9); same name, same behaviour


def _clean_gen_args(steps, cfg, width, height, batch, seed, strength=0.75, img2img=False):
    """Make generation inputs safe. Gradio passes whatever is typed into a slider's
    number box (or set by PNG Info / a loaded settings file) straight through: sizes that
    aren't multiples of 8 make diffusers raise, a seed ≥ 2⁶⁴ makes torch raise, and a
    steps×strength below 1 leaves img2img with nothing to do. Returns the cleaned values
    plus a list of human-readable adjustments."""
    fixes = []
    steps_i = int(round(_num(steps, DEFAULT_STEPS)))
    batch_i = int(round(_num(batch, 1)))
    cfg_f = _num(cfg, DEFAULT_CFG)
    strength_f = _num(strength, 0.75)
    steps_c, batch_c = min(max(steps_i, 1), 150), min(max(batch_i, 1), 8)
    cfg_c, strength_c = min(max(cfg_f, 0.0), 30.0), min(max(strength_f, 0.01), 1.0)
    if steps_c != steps_i:
        fixes.append(f"steps {steps_i} → {steps_c}")
    if batch_c != batch_i:
        fixes.append(f"batch {batch_i} → {batch_c}")
    if cfg_c != cfg_f:
        fixes.append(f"CFG {cfg_f:g} → {cfg_c:g}")
    if strength_c != strength_f:
        fixes.append(f"strength {strength_f:g} → {strength_c:g}")
    size = []
    for label, v, dflt in (("width", width, DEFAULT_WIDTH), ("height", height, DEFAULT_HEIGHT)):
        raw = int(round(_num(v, dflt)))
        c = min(max(int(round(raw / 8)) * 8, 256), 2048)       # diffusers needs multiples of 8
        if c != raw:
            fixes.append(f"{label} {raw} → {c}")
        size.append(c)
    s = _num(seed, -1)
    seed_i = -1 if s < 0 else int(s)
    if seed_i >= 2**32:                                          # A1111 seeds are 32-bit too
        fixes.append(f"seed {seed_i} → {seed_i % 2**32}")
        seed_i %= 2**32
    if img2img and int(steps_c * strength_c) < 1:
        # ceil(1 / strength) on the real strength (the rounded one left 0 steps at 1 × 0.495)
        import math
        need = min(150, max(1, math.ceil(1 / max(strength_c, 1e-3))))
        while int(need * strength_c) < 1 and need < 150:
            need += 1
        fixes.append(f"steps {steps_c} → {need} (img2img runs steps × strength of them)")
        steps_c = need
    return steps_c, cfg_c, size[0], size[1], batch_c, seed_i, strength_c, fixes


# Quality tags per model family (what the models were trained with). Added only when the
# prompt has none of that family's own quality tags; merged, so nothing is duplicated.
_FAMILY_QUALITY = {
    # Illustrious / NoobAI: aesthetic + quality tags from their training captions
    "illustrious": ("masterpiece, best quality, amazing quality, very aesthetic, absurdres",
                    "worst quality, low quality, bad quality, lowres, bad anatomy, jpeg artifacts, "
                    "signature, watermark"),
    "pony": ("score_9, score_8_up, score_7_up", "score_4, score_5, score_6"),
    "sdxl": ("masterpiece, best quality", "worst quality, low quality"),
    "sd15": ("masterpiece, best quality", "worst quality, low quality, lowres"),
}
_QUALITY_MARKERS = {
    "illustrious": ("masterpiece", "best quality", "amazing quality", "very aesthetic"),
    "pony": ("score_9", "score_8", "score_7"),
    "sdxl": ("masterpiece", "best quality"),
    "sd15": ("masterpiece", "best quality"),
}


def _family_quality(family: str, prompt: str, negative: str) -> tuple[str, str]:
    """(quality tags to add, negative tags to add) for a model family — each only when the
    prompt / negative has none of that family's own quality tags yet."""
    fam = family if family in _FAMILY_QUALITY else "sd15"
    pos, neg = _FAMILY_QUALITY[fam]
    p, n = (prompt or "").lower(), (negative or "").lower()
    add_pos = "" if any(m in p for m in _QUALITY_MARKERS[fam]) else pos
    neg_markers = ("score_4", "score_5") if fam == "pony" else ("worst quality", "low quality")
    add_neg = "" if any(m in n for m in neg_markers) else neg
    return add_pos, add_neg


def _clean_extra(extra: dict | None) -> dict:
    """CLIP skip / variation / hires-fix settings made safe (UI values, saved sessions and restored images can all hold junk): backend/records.clean_extra with this app's upscaler."""
    return _records.clean_extra(extra, upscaler.available_methods)


def _apply_polish_auto(ex: dict, prompt: str) -> tuple[dict, str | None]:
    """✨ Polish = Auto (round 50): the recipe of THIS picture, chosen from its own (resolved) prompt — the framing tags, a gesture pose, 🧍 pose control (the skeleton mode) —
    replaces the hires / face / hand / eye settings of `ex`. Returns (extra, the recipe's name), or (ex, None) when Polish is not Auto."""
    from backend import polish as _pl
    if not _pl.is_auto(ex.get("polish")):
        return ex, None
    name = _pl.auto_pick(ex["polish"], prompt or "", pose=bool(ex.get("pc_on")) and ex.get("pc_type") == _pose.TYPE_POSE)       # Auto — best: the slower recipe measured better for that framing
    return _clean_extra(dict(ex, **_pl.recipe(name))), name


# LMS / PNDM filled SDXL pictures with iridescent colour noise until 2026-10-02 (4th-order Adams–Bashforth is unstable on
# SDXL-family models — backend/sampling lowers the order at the end and caps it at 2 there). PNDM and Heun are clean since,
# but leave more grain in smooth areas than DPM++ / Euler (measured, 3 seeds: chroma high-pass 0.63 / 0.65 vs 0.52–0.56) —
# the result says so
_SDXL_BAD_SAMPLERS = ("PNDM", "Heun")
_SDXL_FAMILIES = ("sdxl", "pony", "illustrious")

_XY_AXES = ["none", "CFG", "Steps", "Sampler", "Seed", "LoRA 1 weight", "CLIP skip", "Hires denoise",
            "Face denoise", "Hand denoise", "Eye denoise", "PAG scale", "CFG rescale", "Colour strength", "Pose strength", "Pose", "Prompt S/R",
            "Negative S/R", "Checkpoint"]
_XY_SR = ("Prompt S/R", "Negative S/R")


def _sr_values(text: str) -> list[str]:
    """Prompt / Negative S/R values: comma-separated, a "quoted value" may hold commas, and "" (an empty quoted value) means
    'remove the phrase'. Unquoted empty fields (a stray or trailing comma) are skipped."""
    out, cur, quoted, inq = [], "", False, False
    for ch in str(text or ""):
        if inq:
            if ch == '"':
                inq = False                          # the closing quote; anything after it up to the comma is ignored
            else:
                cur += ch
        elif ch == '"' and not cur.strip():
            cur, inq, quoted = "", True, True        # an opening quote (spaces before it don't count)
        elif ch == ",":
            if quoted:
                out.append(cur)
            elif cur.strip():
                out.append(cur.strip())
            cur, quoted = "", False
        elif not quoted:
            cur += ch
    if quoted:
        out.append(cur)                              # also an unclosed quote: its text to the end
    elif cur.strip():
        out.append(cur.strip())
    return out


def _sr_replace(text: str, find: str, repl: str) -> str:
    """One S/R cell: replace `find` with `repl`; replacing it with nothing also drops the comma it leaves behind."""
    out = (text or "").replace(find, repl)
    if not repl:
        import re as _re
        out = _re.sub(r"(?:\s*,\s*){2,}", ", ", out).strip().strip(",").strip()
    return out


def _xy_pose_values(text: str) -> tuple[list, str]:
    """The Pose axis: names of the Pose list (built-in ★ poses and the user's own, with or without the ★, case ignored, a unique part of a name is enough) or "none" = no pose control in that cell.
    A name may itself contain a comma ("peace sign, one hand"), so the commas are joined back greedily, longest name first."""
    from backend import pose_control as _pc
    names = [n for n in _pc.list_poses()]
    raw = [v.strip() for v in str(text or "").split(",") if v.strip()]
    if not raw:
        return [], "Enter pose names separated by commas (or none)."
    norm = lambda t: t.lower().replace(_pc.STAR.strip().lower(), "").strip()

    def find(cand: str):
        if cand.lower() == "none":
            return "none", True
        key = norm(cand)
        exact = [n for n in names if norm(n) == key]
        if exact:
            return exact[0], True
        part = [n for n in names if key and key in norm(n)]
        if len(part) == 1:
            return part[0], True
        return None, len(part) > 1               # (None, True) = ambiguous
    out, i = [], 0
    while i < len(raw):
        for j in range(len(raw), i, -1):
            hit, _ = find(", ".join(raw[i:j]))
            if hit:
                out.append(hit); i = j
                break
        else:
            _, ambiguous = find(raw[i])
            shown = ", ".join(html.escape(n) for n in names) or "(no saved poses)"
            return [], (f"“{html.escape(raw[i])}” matches more than one pose — type more of the name. Poses: {shown}, none" if ambiguous
                        else f"Unknown pose “{html.escape(raw[i])}” — choose from: {shown}, none")
    if len(out) > 48:
        return [], "At most 48 poses."
    return out, ""


def _xy_values(axis: str, text: str) -> tuple[list, str]:
    """Values for one X/Y axis from "a, b, c" (numbers also as ranges "4-10:2" / "1-5").
    Returns (values, error message)."""
    if not axis or axis == "none":
        return [None], ""
    if axis in _XY_SR:
        vals = _sr_values(text)
        if not vals or not vals[0]:
            return [], (f'{axis}: the first value is the words to find (then the replacements; "a, b" in quotes keeps a comma, '
                        '"" removes the words).')
        return vals, ""
    raw = [v.strip() for v in str(text or "").split(",") if v.strip()]
    if not raw:
        return [], f"Enter values for {axis}, separated by commas."
    if axis == "Pose":
        return _xy_pose_values(text)
    if axis == "Checkpoint":
        out = []
        for v in raw:
            key = v.lower().removesuffix(".safetensors")
            hits = [p for n, p in list_checkpoints() if key in n.lower()]
            exact = [p for p in hits if Path(p).stem.lower() == key]
            if not hits:
                return [], f"No checkpoint matches “{html.escape(v)}”."
            out.append((exact or hits)[0])
        return out, ""
    if axis == "Sampler":
        out = []
        for v in raw:
            m = next((n for n in SCHEDULER_MAP if n.lower() == v.lower()), None) or \
                next((n for n in SCHEDULER_MAP if v.lower() in n.lower()), None)
            if not m:
                return [], f"Unknown sampler “{html.escape(v)}” — choose from: {', '.join(SCHEDULER_MAP)}"
            out.append(m)
        return out, ""
    vals = []
    for v in raw:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?:\s*:\s*(\d+(?:\.\d+)?))?", v)
        try:
            if m:
                a, b, st = float(m.group(1)), float(m.group(2)), float(m.group(3) or 1)
                if st <= 0:
                    return [], f"“{html.escape(v)}”: the step after “:” must be above 0 ({axis})."
                # "9-5" counts down (it used to give no values and crash the grid after the model load)
                x, sign = a, (1 if b >= a else -1)
                while (x <= b + 1e-9 if sign > 0 else x >= b - 1e-9) and len(vals) < 64:
                    vals.append(x); x += sign * st
            else:
                vals.append(float(v))
        except ValueError:
            return [], f"“{html.escape(v)}” isn't a number ({axis})."
    if axis in ("Steps", "Seed", "CLIP skip"):
        vals = [int(round(v)) for v in vals]
    if not vals:
        return [], f"No values for {axis}."
    if axis == "Colour strength" and any(not 0.5 <= v <= 1.0 for v in vals):
        return [], "Colour strength must be between 0.5 and 1 (1 = as drawn)."
    if axis == "Pose strength" and any(not 0.4 <= v <= 1.0 for v in vals):
        return [], "Pose strength must be between 0.4 and 1."
    return vals, ""


def _xy_grid(cells: list, xlabels: list, ylabels: list, title: str):
    """Labelled grid image (rows = Y values, columns = X values) on a dark background."""
    from PIL import Image as _Image, ImageDraw, ImageFont
    w0, h0 = cells[0].size
    f = min(1.0, 512 / max(w0, h0))
    cw, ch = int(w0 * f), int(h0 * f)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = small = ImageFont.load_default()
    left = 170 if any(ylabels) else 10
    top = 70
    cols, rows = len(xlabels), len(ylabels)
    grid = _Image.new("RGB", (left + cols * (cw + 6) + 4, top + rows * (ch + 6) + 4), (30, 30, 46))
    d = ImageDraw.Draw(grid)
    d.text((10, 8), title[:160], fill=(205, 214, 244), font=small)
    for c, lab in enumerate(xlabels):
        d.text((left + c * (cw + 6) + 6, 36), str(lab)[:40], fill=(137, 180, 250), font=font)
    for r, lab in enumerate(ylabels):
        if lab:
            d.text((10, top + r * (ch + 6) + ch // 2 - 10), str(lab)[:18], fill=(166, 227, 161), font=font)
    for i, im in enumerate(cells):
        r, c = divmod(i, cols)
        grid.paste(im.convert("RGB").resize((cw, ch), _Image.LANCZOS), (left + c * (cw + 6), top + r * (ch + 6)))
    return grid


def _carry_params(src_img, note: str | None):
    """PngInfo that keeps a source image's generation settings (A1111 text + our record) and
    appends what was done to it."""
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    src = getattr(src_img, "info", None) or {}
    params = src.get("parameters")
    if isinstance(params, bytes):
        params = params.decode("utf-8", "replace")
    if params:
        info.add_text("parameters", f"{params}\n{note}" if note else params)
    if src.get("imagegen"):
        info.add_itxt("imagegen", str(src["imagegen"]))
    return info


def _max_detail_pass(imgs, progress):
    """🔬 Max detail (round 14): Real-ESRGAN 2× of each finished picture, right before the eye pass — a full-body face is ~70 px of eye per 1248 px picture and the eye pass can only
    draw what the pixels hold (eye detail ×7 at the same display size, +49 % time on the chain; Lanczos 2× alone gives ×2 for free)."""
    t0 = time.time()
    out = []
    for i, im in enumerate(imgs):
        if _generation_abort.is_set():
            raise _GenerationAborted()
        w, h = im.size
        if w * 2 * h * 2 > 64_000_000:
            raise RuntimeError(f"2× of {w}×{h} would be over 64 MP")
        progress(0, desc=f"Max detail {i + 1}/{len(imgs)}: Real-ESRGAN {w}×{h} → {w * 2}×{h * 2}…")
        out.append(_upscale_to(im, w * 2, h * 2, "Real-ESRGAN (ONNX)"))
    upscaler.release()
    w, h = imgs[0].size
    return out, f'<br>🔬 Max detail: Real-ESRGAN 2× · {w}×{h} → {w * 2}×{h * 2} · {time.time() - t0:.1f}s'


_GEN_HELPERS: dict = {}                   # the Generate tab registers its model helpers here (`ensure_model`, `sync_loras`: closures over its controls) for the Upscale tab's 🔬 Sharpen eyes
_SHARPEN_MAX_PIXELS = 64_000_000          # the 2x result may not exceed this (the Upscale tab's limit: Pillow refuses to reopen more)


def _sharpen_err(msg: str) -> str:
    return f'<p style="color:#f38ba8;font-size:13px;">❌ {msg}</p>'


def _sharpen_params(image, rec_updates: dict, note: str):
    """PngInfo for a sharpened picture: the source's A1111 text (+ what was done) and its imagegen record with `rec_updates` merged in
    (a picture without a record gets none: the note goes into its text)."""
    import json as _j
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    src = getattr(image, "info", None) or {}
    params = src.get("parameters")
    if isinstance(params, bytes):
        params = params.decode("utf-8", "replace")
    info.add_text("parameters", f"{params}\n{note}" if params else note)
    rec = None
    try:
        rec = _j.loads(src["imagegen"]) if src.get("imagegen") else None
    except Exception:
        rec = None
    if isinstance(rec, dict):
        rec.update(rec_updates)
        info.add_itxt("imagegen", _j.dumps(rec, ensure_ascii=False))
    return info


class _SharpenSkip(Exception):
    """A picture 🔬 Sharpen eyes does not process: `reason` is a short phrase (the folder summary groups by it), `html` the message."""
    def __init__(self, reason: str, html_msg: str):
        super().__init__(reason)
        self.reason, self.html = reason, html_msg


def _sharpen_eyes(image, progress=None):
    """🔬 Sharpen eyes for one picture (Upscale tab): returns (the 2× picture or None, an html message); see _sharpen_core."""
    _generation_abort.clear()
    try:
        out, msg, _fallback = _sharpen_core(image, progress)
        return out, msg
    except _SharpenSkip as s:
        return None, s.html


_SHARPEN_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _sharpen_folder(folder, progress=None, stop=None):
    """🔬 Sharpen eyes for every picture of a folder → outputs/sharpened_<folder>/ (do_sharpen_folder's work, no UI); see _sharpen_files."""
    src = Path(str(folder or "").strip().strip('"'))
    if not str(folder or "").strip() or not src.is_dir():
        return '<p style="color:#f38ba8;">❌ Enter an existing folder.</p>'
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in _SHARPEN_EXT)
    if not files:
        return '<p style="color:#f38ba8;">❌ No PNG / JPG / WebP images in that folder.</p>'
    _generation_abort.clear()
    return _sharpen_files(files, OUTPUTS_DIR / f"sharpened_{_safe_name(src.name) or 'folder'}", progress, stop)


def _sharpen_favourites(progress=None, stop=None):
    """🔬 Sharpen eyes for every ⭐ favourite of the History tab (settings/_favourites.json) → outputs/sharpened_favourites/ (do_sharpen_favourites' work, no UI): the folder logic over that list;
    a favourite that already has its result there is skipped ("already sharpened"), one whose file is gone is listed. The originals are never touched."""
    from backend import history as _hist
    names = sorted(_hist.favourites())
    if not names:
        return '<p style="color:#f9e2af;font-size:13px;">⭐ No favourites yet — star pictures in the list above first.</p>'
    files = [OUTPUTS_DIR / n for n in names if Path(n).suffix.lower() in _SHARPEN_EXT and (OUTPUTS_DIR / n).is_file()]
    missing = [n for n in names if not ((OUTPUTS_DIR / n).is_file() and Path(n).suffix.lower() in _SHARPEN_EXT)]
    if not files:
        return '<p style="color:#f38ba8;font-size:13px;">❌ None of the ' + str(len(names)) + ' favourite(s) is in outputs/ any more.</p>'
    _generation_abort.clear()
    return _sharpen_files(files, OUTPUTS_DIR / "sharpened_favourites", progress, stop, skip_done=True, missing=missing)


def _sharpen_files(files, dest, progress=None, stop=None, skip_done=False, missing=()):
    """The work of the folder / favourites buttons: 🔬 Sharpen eyes for each file → `dest`/<stem>_md.png. A thermal pause and a Stop check before each picture; pictures it cannot process are skipped with a reason
    (no face, over 64 MP, already max detail, no record → the loaded model + a note, …); `skip_done`: a picture whose result is already in `dest` is skipped; `missing`: names that were asked for but are gone.
    Returns the html summary."""
    from PIL import Image as _Image
    if progress is None:                      # (never `progress or …`: gr.Progress defines __len__, which raises outside a running event)
        progress = lambda *a, **k: None
    stop = stop or _generation_abort.is_set

    def model_key(f):                                                  # the same checkpoint together: fewer model switches
        try:
            with _Image.open(f) as im:
                rec = _json.loads(im.info.get("imagegen") or "{}")
            return str((rec.get("model") or {}).get("file") or "")
        except Exception:
            return ""
    files = sorted(files, key=lambda f: (model_key(f), Path(f).name))
    done, skipped, fallbacks, t0, stopped_at = [], {}, [], time.time(), None
    for n in missing:
        skipped.setdefault("file not found", []).append(n)
    for i, f in enumerate(files):
        if stop():
            stopped_at = i
            break
        if skip_done and (dest / f"{Path(f).stem}_md.png").exists():
            skipped.setdefault("already sharpened", []).append(Path(f).name)
            continue
        try:
            progress(i / len(files), desc=f"{i + 1}/{len(files)}: {Path(f).name}")
        except Exception:                                                  # a progress call must not stop the batch (Gradio raises before the first step of an API call)
            pass
        _thermal_wait(progress)
        if stop():
            stopped_at = i
            break
        try:
            with _Image.open(f) as im:
                im.load()
                _out, _msg, fb = _sharpen_core(im, progress, dest=dest, stem=Path(f).stem)
            done.append(Path(f).name)
            if fb:
                fallbacks.append(Path(f).name)
        except _SharpenSkip as sk:
            if sk.reason == "stopped":
                stopped_at = i
                break
            skipped.setdefault(sk.reason, []).append(Path(f).name)
        except Exception as e:
            skipped.setdefault("error: " + html.escape(str(e)[:60]), []).append(Path(f).name)
    msg = (f'<p style="color:#a6e3a1;font-size:13px;">🔬 Sharpened {len(done)} of {len(files)} images in '
           f'{_fmt_elapsed(time.time() - t0)} → <code>outputs/{dest.name}/</code></p>')
    if stopped_at is not None:
        msg += f'<p style="color:#fab387;font-size:13px;">⏹ Stopped before picture {stopped_at + 1} of {len(files)}; the {len(done)} finished one(s) are saved.</p>'
    if skipped:
        parts = [f"{html.escape(r)}: " + ", ".join(html.escape(n) for n in names[:6]) + (" …" if len(names) > 6 else "") for r, names in skipped.items()]
        msg += f'<p style="color:#f9e2af;font-size:13px;">Skipped {sum(len(v) for v in skipped.values())} — ' + " · ".join(parts) + "</p>"
    if fallbacks:
        msg += (f'<p style="color:#f9e2af;font-size:13px;">⚠ {len(fallbacks)} used the loaded model (no record or checkpoint not installed): '
                + ", ".join(html.escape(n) for n in fallbacks[:6]) + (" …" if len(fallbacks) > 6 else "") + "</p>")
    return msg


def _sharpen_core(image, progress=None, dest=None, stem=None):
    """The work of 🔬 Sharpen eyes (one picture; `_sharpen_eyes` and the folder button call it): returns (the 2× picture, an html message, whether the loaded model was used instead of the picture's own);
    every refusal raises _SharpenSkip(reason, html). `dest` / `stem`: save as <dest>/<stem>_md.png instead of outputs/.
    🔬 Sharpen eyes for an EXISTING picture (Upscale tab): Real-ESRGAN 2× (`_max_detail_pass`) + the eye pass on the 2× picture, with the picture's own record —
    prompt, seed, sampler, eye style / denoise, and the checkpoint + LoRAs it was made with (loaded for the job when installed; otherwise the loaded model is used and the
    result says so). Returns (the 2× picture or None, an html message). Refuses a picture whose 2× would be over 64 MP, one without a face, one that already is max detail,
    a Pony-family model (the eye pass blurs it), and a run with no model at all."""
    if progress is None:                      # (not `progress or …`: gr.Progress defines __len__, which raises outside a running event)
        progress = lambda *a, **k: None
    if image is None or not hasattr(image, "size"):
        raise _SharpenSkip("no picture", _sharpen_err("Drop a picture into the Input Image box first."))
    w, h = image.size
    if w * 2 * h * 2 > _SHARPEN_MAX_PIXELS:
        raise _SharpenSkip("over 64 MP", _sharpen_err(f"{w}×{h} at 2× would be {w * 2}×{h * 2} ({w * h * 4 / 1e6:.0f} MP) — over the 64 MP limit; use a smaller picture."))
    rgb = image.convert("RGB")
    from backend.detail_tools import (detect_faces, detail_schedule_steps, eye_detail, eye_detector_available, EYE_STYLE)
    try:
        faces = detect_faces(rgb, "anime")
    except Exception as e:
        raise _SharpenSkip("face detector failed", _sharpen_err(f"the face detector failed: {html.escape(str(e).splitlines()[0][:160] if str(e) else type(e).__name__)}"))
    if not faces:
        raise _SharpenSkip("no face", _sharpen_err("no face found in this picture — nothing to sharpen (the eye pass needs a face)."))
    try:
        from backend.png_info import read_png_info
        meta = read_png_info(image) if getattr(image, "info", None) else {}
        plan = _restore_plan(meta) if meta else {}
    except Exception:
        plan = {}
    if plan.get("max_detail"):
        raise _SharpenSkip("already max detail", _sharpen_err("this picture already is max detail (Real-ESRGAN 2× + eyes) — sharpening it again would only add noise."))
    notes = []
    fallback = False
    want = plan.get("model")
    if want and Path(str(want)).is_file():
        ok, status = _GEN_HELPERS["ensure_model"](want, plan.get("vae") or "none", progress)
        if not ok:
            raise _SharpenSkip("checkpoint load failed", _sharpen_err(f"could not load the picture's checkpoint: {html.escape(str(status)[:200])}"))
        if plan.get("loras") is not None:
            slots = (list(plan["loras"]) + [("none", None)] * 3)[:3]
            err = _GEN_HELPERS["sync_loras"]([(p, (0.8 if wt is None else wt)) for p, wt in slots], progress)
            if err:
                raise _SharpenSkip("LoRA problem", _sharpen_err(f"LoRA problem: {html.escape(str(err)[:200])}"))
        notes.append(f"made with {html.escape(Path(str(want)).stem)}" + (" + " + ", ".join(html.escape(Path(str(p)).stem) for p, _ in plan["loras"]) if plan.get("loras") else ""))
    elif getattr(sd, "pipe", None) is None:
        raise _SharpenSkip("no model", _sharpen_err("no model is loaded and this picture's own checkpoint isn't installed — load a checkpoint on the Generate tab first."))
    else:
        fallback = True
        which = Path(str(sd.current_model)).stem
        why = "the picture's checkpoint isn't installed" if plan.get("prompt") else "the picture has no generation record"
        notes.append(f'<span style="color:#f9e2af;">⚠ {why} — used the loaded model ({html.escape(which)}); eyes may look a little different</span>')
    if _eye_pass_skipped(sd):
        raise _SharpenSkip("Pony-family model", _sharpen_err("the eye pass is skipped on Pony-family checkpoints (it blurs them) — nothing to do with this model."))
    if not eye_detector_available():
        raise _SharpenSkip("eye detector missing", _sharpen_err("the eye detector couldn't be loaded (it is retried in 5 minutes)."))
    prompt = plan.get("prompt") or "1girl, solo, detailed eyes"
    neg = plan.get("negative_prompt") or ""
    seed = int(_num(plan.get("seed"), 0)) % 2**32
    cfg = float(_num(plan.get("cfg_scale"), 6.0))
    steps = int(_num(plan.get("steps"), 12))
    sched = plan.get("scheduler") if plan.get("scheduler") in SCHEDULER_MAP else "DPM++ 2M"
    clip_skip = 2 if int(_num(plan.get("clip_skip"), 1)) >= 2 else 1
    ed = plan.get("eye_detail") or {}
    den = min(0.6, max(0.1, float(_num(ed.get("denoise"), 0.4))))
    style = ed.get("style") if ed.get("style") in ("round", "natural") else EYE_STYLE["mode"]
    t0 = time.time()
    old_style = EYE_STYLE["mode"]
    try:
        (big,), md_note = _max_detail_pass([rgb], progress)
        _thermal_wait(progress)
        if _generation_abort.is_set():
            raise _GenerationAborted()

        def cb(step, total):
            if _generation_abort.is_set():
                raise _GenerationAborted()
            progress(step / total, desc=f"Eye pass on the 2× picture: step {step}/{total}")
        EYE_STYLE["mode"] = style
        out, found = eye_detail(sd, big, prompt, neg, denoise=den, steps=detail_schedule_steps("eye", steps, den), cfg=cfg, seed=seed,
                                scheduler=sched, clip_skip=clip_skip, step_callback=cb)
    except _GenerationAborted:
        raise _SharpenSkip("stopped", '<p style="color:#fab387;font-size:13px;">⏹ Stopped — nothing was saved.</p>')
    except Exception as e:
        import traceback
        traceback.print_exc()
        if "out of memory" in str(e).lower():
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise _SharpenSkip("out of GPU memory", _sharpen_err("out of GPU memory — try a smaller picture."))
        raise _SharpenSkip("failed", _sharpen_err(f"sharpening failed: {html.escape(str(e).splitlines()[0][:200] if str(e) else type(e).__name__)}"))
    finally:
        EYE_STYLE["mode"] = old_style
    if not found:
        raise _SharpenSkip("no eyes found", _sharpen_err("the eye detector found no eyes on the 2× picture — nothing was saved."))
    rec_up = {"max_detail": {"scale": 2, "method": "Real-ESRGAN (ONNX)"}, "eye_detail": {"denoise": den, **({"style": "natural"} if style == "natural" else {})}}
    meta_out = _sharpen_params(image, rec_up, f"Max detail: 2× Real-ESRGAN, Eye detail: denoise {den:g}" + (", Eye style: natural" if style == "natural" else ""))
    src = (getattr(image, "info", None) or {}).get("saved_path")
    base = f"{stem}_md" if stem else (f"{Path(src).stem}_md" if src else f"sharpen_{int(time.time())}")
    path = _unique_output(base, dest) if dest is not None else _unique_output(base)
    out.save(path, pnginfo=meta_out)
    out.info["saved_path"] = str(path)
    msg = (f'<p style="color:#a5a3ad;font-size:13px;">🔬 Sharpened: {w}×{h} → {out.width}×{out.height} · {found} eye(s) re-drawn (denoise {den:g}'
           f'{", natural style" if style == "natural" else ""}) · {time.time() - t0:.0f}s<br>{" · ".join(notes)}<br>Saved: outputs/{(Path(dest).name + "/") if dest is not None else ""}{path.name}</p>')
    return out, msg, fallback


def _thermal_wait(progress=None) -> float:
    """Settings → 🌡 pause while hot: wait until the laptop is cooler before a picture or a post pass (Stop ends the wait).
    Returns the seconds waited."""
    from backend import thermal

    def say(text):
        try:
            if progress is not None:
                progress(0, desc=text)
        except Exception:
            pass
    return thermal.wait_cool(_generation_abort.is_set, say)


def _score_pause(progress=None, every: float = 10.0):
    """The `pause` callback of image_score.score_images: the 🌡 pause-while-hot wait before the first picture and then at most
    every `every` seconds of scoring (a zone read costs ~1 s). The ⭐ rating is CPU work and the zone follows the CPU die: with ORT's
    default threads a few seconds of it read 95–96 °C on the laptop (round 9). `pause.waited[0]` collects the seconds paused."""
    last, waited = [None], [0.0]

    def pause(k, n):
        if last[0] is not None and time.time() - last[0] < every:
            return
        waited[0] += _thermal_wait(progress)
        last[0] = time.time()
    pause.waited = waited
    return pause


def _eye_pass_skipped(pipe) -> bool:
    """The eye pass is skipped on Pony-family checkpoints: it softened them at every denoise (round 5, −28 % eye detail)."""
    return str(getattr(pipe, "model_family", "") or "").lower() == "pony"


from backend.identity_score import HAIR_COVER as _HAIR_COVER       # hats, hairstyles, glasses: shared with 🪄 Quick picture's check


def _identity_margins(card: dict, outfits, n_seeds: int, n: int) -> list:
    """Per picture of an outfit batch (outfit-major: n_seeds pictures per outfit) the CCIP flag margin: identity_score.Z_FLAG_HAIR for an outfit with a hat /
    hairstyle (CCIP reads those as part of the character: 46 % of her own pictures in such outfits fell below the normal margin, 13 % below this one),
    None (the normal margin) for the others."""
    from backend import identity_score as _ids
    texts = card.get("outfits") or {}
    return [(_ids.Z_FLAG_HAIR if _HAIR_COVER.search(texts.get(outfits[min(i // max(1, n_seeds), len(outfits) - 1)], "") or "") else None)
            for i in range(n)] if outfits else [None] * n


def _speck_note(scored) -> str:
    """The outfit batch's line for the colour-specks note (round 14: a note, not a star): how many pictures have it, or ''."""
    from backend.image_score import SPECK_NOTE
    n = sum(1 for r in scored if SPECK_NOTE in (r.get("notes") or []))
    if not n:
        return ""
    return (f'<br><span style="color:#c2c0ca;">📝 colour specks in {n} picture(s) — white lace, fur or (rarely) sampler noise: look at '
            f'{"it" if n == 1 else "them"}; no star was taken</span>')


def _hand_note(scored) -> str:
    """The outfit batch's line for the 'hand may be broken' note (round 48: the hand detector's score on the hand crop; a note, no star), or ''."""
    from backend.image_score import HAND_NOTE
    n = sum(1 for r in scored if HAND_NOTE in (r.get("notes") or []))
    if not n:
        return ""
    return (f'<br><span style="color:#c2c0ca;">📝 a hand may be broken in {n} picture(s) — look at {"it" if n == 1 else "them"}; '
            f'when this fires it is right about 9 times in 10, but it sees only about half of the broken hands; no star was taken</span>')


def _flag_text(card: dict, outfit: str, flags) -> str:
    """The ⭐ flags of one picture as the outfit batch message shows them. A "not her?" flag on an outfit whose text changes the hair or head
    (hat, ponytail, buns, veil …) says so: CCIP reads hair and headwear as part of the character — round 6 flagged 15 of the 33 outfits of the v3 card with
    12 daylight references (every picture was her by eye; references that include such outfits flag 11 %)."""
    txt = ", ".join(flags)
    if any(str(f).startswith("not her?") for f in flags) and _HAIR_COVER.search((card.get("outfits") or {}).get(outfit, "") or ""):
        txt += " — a hat / hairstyle in this outfit lowers it: check by eye"
    return txt


def _inpaint_steps(steps, denoise) -> int:
    """Schedule length for an inpaint pass so that int(length × denoise) = the Steps value (A1111's behaviour): the
    pass used to run int(steps × denoise), so at 12 steps 0.75 and 0.8 were the same picture and 0.4 ran 4 steps."""
    import math
    steps, den = int(steps), max(0.05, float(denoise))
    n = math.ceil(steps / den)
    while n > 1 and int((n - 1) * den) >= steps:     # float rounding can make ceil() one too long
        n -= 1
    while int(n * den) < steps:
        n += 1
    return min(150, n)


def _editor_parts(val):
    """(background image, mask of everything painted) from a gr.ImageEditor value."""
    import numpy as _np
    if not isinstance(val, dict) or val.get("background") is None:
        return None, None
    bg = val["background"]
    W, H = bg.size
    m = _np.zeros((H, W), dtype=_np.uint8)
    for layer in val.get("layers") or []:
        if layer is not None:
            a = _np.array(layer.convert("RGBA").resize((W, H)))[:, :, 3]
            m = _np.maximum(m, (a > 10).astype(_np.uint8) * 255)
    return bg.convert("RGB"), (Image.fromarray(m, "L") if m.any() else None)


def _upscale_to(img, width: int, height: int, method: str = "Lanczos"):
    """img resized to exactly width×height: Lanczos, or Real-ESRGAN ×2/×4 then Lanczos to size
    (falls back to Lanczos if the model can't run)."""
    from PIL import Image as _Image
    img = img.convert("RGB")
    if method and method != "Lanczos":
        try:
            factor = 2 if max(width / img.width, height / img.height) <= 2 else 4
            big, _ = upscaler.upscale(img, factor, method)
            return big.resize((width, height), _Image.LANCZOS)
        except Exception as e:
            print(f"[Hires] {method} failed ({e}) — using Lanczos")
    return img.resize((width, height), _Image.LANCZOS)


def _fit_init_image(img, max_side: int = 2048, min_side: int = 64):
    """An img2img input scaled into a size the pipelines can handle: a 4000 px photo would
    need far more VRAM than any consumer card has (WDDM then pages to system RAM and the
    run crawls), and a tiny icon collapses to nothing in latent space."""
    from PIL import Image as _Image
    if not hasattr(img, "size"):
        return img, []
    w, h = img.size
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
    if min(w, h) * scale < min_side:
        scale = min_side / max(1, min(w, h))
    if scale == 1.0:
        return img, []
    nw, nh = max(8, round(w * scale)), max(8, round(h * scale))
    out = img.resize((nw, nh), _Image.LANCZOS)
    note = f"init image {w}×{h} → {nw}×{nh}"
    # a sliver (1×2000) can't meet both limits: lifting its short side used to make it 64×128000
    if max(nw, nh) > max_side:
        cw, ch = min(nw, max_side), min(nh, max_side)
        x0, y0 = (nw - cw) // 2, (nh - ch) // 2
        out = out.crop((x0, y0, x0 + cw, y0 + ch))
        note += f", centre-cropped to {cw}×{ch}"
    out.info = dict(getattr(img, "info", {}) or {})
    return out, [note]


def _load_generation_settings(name: str):
    """Load saved settings. Returns tuple for all Gradio outputs or None."""
    name = _settings_name(name)
    if not name or name.casefold() in _RESERVED_SETTINGS:
        return [gr.update()] * 9
    f = SETTINGS_DIR / f"{name}.json"
    if not f.is_file():
        return [gr.update()] * 9
    try:
        d = _json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            return [gr.update()] * 9
        steps, cfg, width, height, batch, seed, _, _ = _clean_gen_args(
            d.get("steps", DEFAULT_STEPS), d.get("cfg_scale", DEFAULT_CFG),
            d.get("width", DEFAULT_WIDTH), d.get("height", DEFAULT_HEIGHT),
            d.get("batch_size", 1), d.get("seed", -1))
        d.update(steps=steps, cfg_scale=cfg, width=width, height=height, batch_size=batch, seed=seed)
        return [
            gr.update(value=str(d.get("prompt") or "")),
            gr.update(value=str(d.get("negative_prompt") or "")),
            gr.update(value=d.get("scheduler") if d.get("scheduler") in SCHEDULER_MAP else "DPM++ 2M Karras"),
            gr.update(value=d.get("steps", DEFAULT_STEPS)),
            gr.update(value=d.get("cfg_scale", DEFAULT_CFG)),
            gr.update(value=d.get("width", DEFAULT_WIDTH)),
            gr.update(value=d.get("height", DEFAULT_HEIGHT)),
            gr.update(value=d.get("batch_size", 1)),
            gr.update(value=d.get("seed", -1)),
        ]
    except Exception:
        return [gr.update()] * 9


# ═════════════════════════════════════════════════════════════════════════════
# Tab 4: 🎓 Train LoRA
# ═════════════════════════════════════════════════════════════════════════════

# ── inline help CSS (re-uses Help tab palette) ─────────────────────────────
_TRAIN_CSS = (
    '<style>'
    '.tr-note{background:#141416;border-left:3px solid #fab387;padding:8px 12px;'
    'margin:6px 0;border-radius:0 6px 6px 0;font-size:13px;color:#a5a3ad;line-height:1.55}'
    '.tr-tip{background:#141416;border-left:3px solid #a6e3a1;padding:8px 12px;'
    'margin:6px 0;border-radius:0 6px 6px 0;font-size:13px;color:#a5a3ad;line-height:1.55}'
    '.tr-warn{background:#141416;border-left:3px solid #f38ba8;padding:8px 12px;'
    'margin:6px 0;border-radius:0 6px 6px 0;font-size:13px;color:#a5a3ad;line-height:1.55}'
    '.tr-h{color:#cba6f7;font-weight:700;font-size:14px;margin:10px 0 4px}'
    '.tr-dim{color:#a5a3ad;font-size:13px}'
    '</style>'
)

# Module-level trainer state (same pattern as sd / upscaler singletons)
_trainer = None          # LoRATrainer instance (lives across callbacks)
_train_dataset = None    # last scan_images() result
_train_assignments = None  # last bucket assignments

# ── Settings tab helper renderers ─────────────────────────────────────────────
def _build_gpu_notes_html(profile) -> str:
    notes = []
    for g in profile.gpus:
        if g.notes:
            notes.append(f'<li><b>GPU {g.index} ({g.name}):</b> {g.notes}</li>')
    if not notes:
        return ""
    return (
        '<ul style="font-size:13px;color:#a5a3ad;padding-left:16px;margin:4px 0;">'
        + "".join(notes)
        + "</ul>"
    )


def _build_npu_info(npu: NPUInfo) -> str:
    if not npu.name or npu.name == "Not detected":
        return "No XDNA NPU detected on this system."
    lines = [f"Name    : {npu.name}", f"Backend : {npu.backend or 'N/A'}"]
    if npu.notes:
        lines.append("")
        lines.append(npu.notes)
    if npu.available:
        lines += [
            "",
            "Supported offload targets:",
            "  • Text Encoder (CLIP) — low latency, frees GPU VRAM",
            "  • VAE Decode — useful on systems with limited dGPU VRAM",
            "",
            "Enable via: Settings → SmartSplit → set Text Encoder to 'npu'",
            "NPU inference runs via the Ryzen AI environment's subprocess bridge.",
        ]
        from backend.npu_bridge import is_xdna1
        if is_xdna1():
            lines += [
                "",
                "This XDNA1 NPU runs quantized models only: SD's float text encoder falls back to the CPU",
                "(same speed, measured), so SmartSplit does not pick it by default.",
            ]
    return "\n".join(lines)


# ── SmartSplit helpers ─────────────────────────────────────────────────────────
_cached_smartsplit_cap: SmartSplitCapability | None = None

def _get_smartsplit_cap() -> SmartSplitCapability:
    global _cached_smartsplit_cap
    if _cached_smartsplit_cap is None:
        _cached_smartsplit_cap = detect_smartsplit_capability()
    return _cached_smartsplit_cap


def _build_smartsplit_cap_html(cap: SmartSplitCapability) -> str:
    if not cap.possible:
        return ""
    parts = []
    if cap.dgpu_available:
        parts.append(f'<span style="color:#ff9a6b;">dGPU: {cap.dgpu_name}</span>')
    if cap.igpu_name:
        parts.append(f'<span style="color:#a6e3a1;">iGPU: {cap.igpu_name}</span>')
    if cap.npu_available:
        parts.append(f'<span style="color:#cba6f7;">NPU: {cap.npu_name}</span>')
    inner = " &nbsp;|&nbsp; ".join(parts)
    return (
        f'<div style="background:#1b1b1f;border:1px solid #26262b;border-radius:8px;'
        f'padding:8px 12px;font-size:13px;margin:4px 0;">'
        f'🔀 <b>SmartSplit capable:</b>&nbsp; {inner}'
        f'</div>'
    )


def _build_smartsplit_banner() -> str:
    cap = _get_smartsplit_cap()
    if not (cap.possible and _smartsplit_cfg.enabled):
        return ""
    _style = ('background:#1e3a2e;border:1px solid #40a060;border-radius:6px;'
              'padding:4px 10px;font-size:13px;color:#a6e3a1;margin:4px 0;')
    if _smartsplit_cfg.unet_device == "dgpu_directml":
        dml_dgpu = cap.dgpu_name or f"DML:{_smartsplit_cfg.dgpu_dml_idx}"
        return (
            f'<div style="{_style}">'
            f'🔀 SmartSplit active: Text+VAE→CPU  |  UNet→{dml_dgpu}'
            f'</div>'
        )
    return (
        f'<div style="{_style}">'
        f'🔀 SmartSplit active: '
        f'Text→{_smartsplit_cfg.text_encoder_device.upper()}  '
        f'UNet→dGPU  '
        f'VAE→{_smartsplit_cfg.vae_device.upper()}'
        f'</div>'
    )


def _smartsplit_te_choices(cap: SmartSplitCapability) -> list[str]:
    choices = []
    if cap.npu_available:      choices.append("npu")
    if cap.igpu_te_available:  choices.append("igpu_directml")
    choices.append("cpu")
    return choices


def _smartsplit_vae_choices(cap: SmartSplitCapability) -> list[str]:
    choices = []
    if cap.igpu_vae_available: choices.append("igpu_directml")
    choices.append("cpu")
    return choices




_loras_from_meta = _records.loras_from_meta


_match_local = _records.match_local


def _restore_plan(meta: dict) -> dict:
    """What to put in the Generate controls to make an image again, from read_png_info() (backend/records.restore_plan with this app's model lists and sampler table)."""
    plan = _records.restore_plan(meta, list_checkpoints=list_checkpoints, list_vaes=list_vaes, list_loras=list_loras, scheduler_map=SCHEDULER_MAP)
    ed = plan.get("eye_detail") or {}
    if ed and ed.get("style") != "unknown":                                 # the eye style is a global (Settings / card), not a control: say when it differs from the picture's
        from backend.detail_tools import EYE_STYLE
        pic = "natural" if ed.get("style") == "natural" else "round"
        if pic != EYE_STYLE["mode"]:
            plan["notes"].append(f"this picture's eye pass used the {pic} eye style (Settings → Eye style is {EYE_STYLE['mode']})")
    return plan


def _plan_extra_updates(plan: dict) -> list:
    """CLIP skip, variation seed/strength, hires-fix and detail-pass controls for a restore plan (backend/records.plan_extra_updates; `gr.update()` = keep the control)."""
    pcr = plan.get("pose_control")
    name = None
    if pcr:
        name = _pose.ensure_pose_from_record(pcr)           # the record's keypoints become a saved pose when this machine lacks it
        if name:
            plan = dict(plan, pose_control=dict(pcr, pose=name))
    out = _records.plan_extra_updates(plan, _clean_extra, gr.update())
    if name:
        out[-6] = gr.update(choices=_pose.list_poses(), value=name)        # the pose dropdown: the choices must list the restored pose too
    return out


def _pose_control_setup(ex: dict, width: int, height: int, i2i: bool):
    """(control for sd.control, the record's `pose_control` / `composition_control`, error text, result-line note) for a Generate with 🧍 Pose / Composition control on."""
    comp = ex.get("pc_type") == _pose.TYPE_COMP
    word = "Composition control" if comp else "Pose control"
    if i2i:
        return None, None, "", f'<br><span style="color:#f9e2af;">🧍 {word} is not used for img2img — ignored.</span>'
    if sd.model_family not in _SDXL_FAMILIES:
        return None, None, f"{word} needs an SDXL / Illustrious / Pony checkpoint (the loaded one is {sd.model_family or 'not an SDXL model'}).", ""
    if "cuda" not in str(getattr(sd, "device", "")):
        return None, None, f"{word} needs the GPU runtime (CUDA / ZLUDA); it was measured nowhere else.", ""
    ctl, rec, err = (_comp.build_control if comp else _pose.build_control)(ex, width, height)
    if err:
        return None, None, err, ""
    if comp:
        return ctl, rec, "", (f'<br>🧍 Composition control: {html.escape(rec["model"])} · strength {rec["strength"]:g}'
                              + (f' · PAG {ex["pag_scale"]:g} → 0 (it runs without PAG)' if ex["pag_scale"] > 0 else " · PAG off"))
    note = (f'<br>🧍 Pose control: {html.escape(ctl["name"])} · {html.escape(rec["model"])} · strength {rec["strength"]:g}'
            + (" · legs hidden" if rec["legs"] == "hidden" else "")
            + (f' · PAG {ex["pag_scale"]:g} → 0 (pose control runs without PAG)' if ex["pag_scale"] > 0 else " · PAG off"))
    return ctl, rec, "", note


_MANIFEST_SEEN: dict = {}      # a picture's fingerprint -> its run-manifest hit (PNG Info's Send to Generate reuses the lookup its drop made)


def _manifest_hit(img, name: str = ""):
    """The run-manifest record of a picture that carries no parameters of its own (Settings → Run manifest folders,
    backend/run_manifests.py), or None. By its file name when the browser gave one, else the last lookup of the same pixels,
    else its pixels against the runs' best/ pictures."""
    from backend import run_manifests as _rm
    if img is None:
        return None
    try:
        if read_png_info(img).get("prompt"):
            return None
    except Exception:
        pass
    dirs = _rm.dirs_from_prefs(SETTINGS_DIR)
    if not dirs:
        return None
    key = tuple(_rm.fingerprint(img))
    if not name and key in _MANIFEST_SEEN:
        return _MANIFEST_SEEN[key]
    try:
        hit = _rm.find(img, name or "", dirs)
    except Exception as e:
        print(f"[manifests] lookup failed: {e}")
        hit = None
    if hit:
        if len(_MANIFEST_SEEN) > 64:
            _MANIFEST_SEEN.clear()
        _MANIFEST_SEEN[key] = hit
    return hit


def _manifest_advice(hit) -> tuple:
    """(restore meta, advice lines) for a manifest hit: what a 12 GB card should change, and the time per picture here."""
    from backend import run_manifests as _rm, settings_info as _si
    rec = hit["record"]
    meta = _rm.to_meta(rec)
    h = meta.get("hires") or {}
    est = _si.estimate_seconds({"prompt": meta["prompt"], "negative_prompt": meta["negative_prompt"], "steps": meta["steps"],
                                "width": meta["width"], "height": meta["height"]},
                               {"pag_scale": meta["pag_scale"], "hires_on": bool(h), "hires_scale": h.get("scale", 1.5),
                                "hires_steps": h.get("steps", 12), "hires_upscaler": h.get("upscaler", ""), "fd_on": "face_detail" in meta,
                                "hd_on": "hand_detail" in meta, "ed_on": "eye_detail" in meta})
    return meta, _rm.advice(rec, [n for n, _ in list_checkpoints()], [n for n, _ in list_loras()], est)


def _plan_summary(plan: dict) -> str:
    bits = []
    if plan.get("model"):
        bits.append(f"model <b>{html.escape(Path(str(plan['model'])).stem)}</b>")
    if plan.get("vae") and plan["vae"] != "none":
        bits.append(f"VAE {html.escape(Path(plan['vae']).stem)}")
    if plan.get("loras"):
        bits.append("LoRAs " + ", ".join(f"{html.escape(Path(p).stem)} ×{w:g}" for p, w in plan["loras"]))
    for k, lbl in (("seed", "seed"), ("steps", "steps"), ("cfg_scale", "CFG")):
        if plan.get(k) is not None:
            bits.append(f"{lbl} {plan[k]}")
    if plan.get("clip_skip", 1) > 1:
        bits.append(f"CLIP skip {plan['clip_skip']}")
    if plan.get("var_strength"):
        bits.append(f"variation {plan['var_seed']} ×{plan['var_strength']:g}")
    if plan.get("hires"):
        h = plan["hires"]
        bits.append(f"hires fix ×{h.get('scale')} (denoise {h.get('denoise')})")
    if plan.get("face_detail"):
        bits.append(f"face detail (denoise {plan['face_detail'].get('denoise')})")
    if plan.get("hand_detail"):
        bits.append(f"hand detail (denoise {plan['hand_detail'].get('denoise')})")
    if plan.get("max_detail"):
        bits.append("max detail (Real-ESRGAN 2×)")
    if plan.get("colour"):
        bits.append(f"colour strength {_num((plan['colour'] or {}).get('strength'), 1.0):g}")
    if plan.get("pose_control"):
        pcr = plan["pose_control"] or {}
        bits.append(f"pose control ({html.escape(str(pcr.get('model') or ''))}, strength {_num(pcr.get('strength'), 0.8):g})")
    if plan.get("composition_control"):
        ccr = plan["composition_control"] or {}
        bits.append(f"composition control ({html.escape(str(ccr.get('model') or ''))}, strength {_num(ccr.get('strength'), 0.5):g})")
    if plan.get("eye_detail"):
        bits.append(f"eye detail (denoise {plan['eye_detail'].get('denoise')}{', natural style' if plan['eye_detail'].get('style') == 'natural' else ''})")
    if plan.get("scheduler"):
        bits.append(plan["scheduler"])
    out = ", ".join(bits)
    if plan["missing"]:
        out += (' · <span style="color:#f38ba8;">not found locally: '
                + ", ".join(html.escape(m) for m in plan["missing"]) + "</span>")
    if plan["notes"]:
        out += " · " + "; ".join(plan["notes"])
    return out


def _kernel_cache_note() -> str:
    """Warning HTML when ZLUDA hasn't compiled its GPU kernels on this PC yet ('' otherwise).
    Measured on the RX 6800M: with an empty cache the first SD 1.5 image took ~15 min
    (every kernel compiles once); afterwards it's seconds. Nothing tells users that."""
    if not str(DEVICE).startswith("cuda") or config.NATIVE_ROCM:
        return ""
    cache = Path(os.environ.get("LOCALAPPDATA", "")) / "zluda" / "ComputeCache"
    try:                                       # zluda2.db since ZLUDA v6 stable, zluda.db before
        if any(db.exists() and db.stat().st_size > 20 * 2**20 for db in (cache / "zluda2.db", cache / "zluda.db")):
            return ""
    except OSError:
        return ""
    return ('<p style="color:#f9e2af;margin-top:6px;">⏳ <b>First run on this PC:</b> the GPU compiles '
            'its kernels once, so the <b>first image can take 10–15 minutes</b> (it may look stuck — '
            'it isn\'t). After that, images take seconds. SDXL compiles a few more the first time.</p>')


def _hf_download_gb(model_path) -> float | None:
    """GB a HuggingFace repo ID will download on first load (fp16 weights), None if it's a
    local file or already cached."""
    p = str(model_path or "")
    if not p or Path(p).exists() or "/" not in p:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        # model_index.json alone proves nothing: from_single_file caches the repo's configs
        if any(isinstance(try_to_load_from_cache(p, f), str) for f in (
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "unet/diffusion_pytorch_model.safetensors")):
            return None
    except Exception:
        pass
    return 7.0 if "xl" in p.lower() else 2.0


def _hf_disk_problem(model_path) -> str:
    """Error text if a pending HuggingFace download won't fit on the cache drive, else ''."""
    gb = _hf_download_gb(model_path)
    if not gb:
        return ""
    try:
        import shutil
        from huggingface_hub import constants
        cache = Path(constants.HF_HUB_CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache).free / 2**30
    except Exception:
        return ""
    if free >= gb + 1:
        return ""
    return (f"{model_path} needs a ~{gb:g} GB download, but only {free:.1f} GB is free on "
            f"{cache.anchor}. Free up space or pick a local checkpoint.")


def _unique_output(base: str, folder: Path | None = None) -> Path:
    """outputs/<base>.png (or in `folder`), or <base>_1.png, _2… — never overwrites an earlier result."""
    folder = Path(folder) if folder is not None else OUTPUTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path, n = folder / f"{base}.png", 1
    while path.exists():
        path, n = folder / f"{base}_{n}.png", n + 1
    return path


def _booster_record(pipe, ex: dict) -> dict:
    """PAG / FreeU / CFG rescale as they were applied (auto CFG rescale resolved), only
    the ones in use — so a plain image's record stays as before."""
    from backend.sampling import boosters
    b = boosters(pipe)
    out = {}
    if b["pag"] > 0:
        out["pag_scale"] = b["pag"]
    if b["freeu"]:
        out["freeu"] = True
    if b["cfg_rescale"] > 0:
        out["cfg_rescale"] = round(b["cfg_rescale"], 3)
    return out


_PREFS_FILE = SETTINGS_DIR / "_prefs.json"


def _load_prefs() -> dict:
    try:
        return _json.loads(_PREFS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_pref(key: str, value) -> None:
    prefs = _load_prefs(); prefs[key] = value
    try:
        safe_write.write_text(_PREFS_FILE, _json.dumps(prefs, indent=1))
    except OSError as e:
        print(f"[Prefs] could not save {key}: {e}")


from backend.ui_settings import POWER_LABELS as _POWER_LABELS, POWER_INFO as _POWER_INFO, power_choice as _power_choice      # the Settings tab's preference block lives there


_gen_record = _records.gen_record


def _params_text(rec: dict) -> str:
    """A1111 'parameters' text (read by A1111/Forge/Civitai and by PNG Info)."""
    text = rec.get("prompt", "") or ""
    if rec.get("negative_prompt"):
        text += f"\nNegative prompt: {rec['negative_prompt']}"
    parts = []
    for key, label in (("steps", "Steps"), ("scheduler", "Sampler"), ("cfg_scale", "CFG scale"), ("seed", "Seed")):
        if rec.get(key) is not None:
            parts.append(f"{label}: {rec[key]}")
    if rec.get("width") and rec.get("height"):
        parts.append(f"Size: {rec['width']}x{rec['height']}")
    if rec.get("var_seed") is not None and rec.get("var_strength"):
        parts.append(f"Variation seed: {rec['var_seed']}, Variation seed strength: {rec['var_strength']:g}")
    if rec.get("clip_skip"):
        parts.append(f"Clip skip: {rec['clip_skip']}")
    hires = rec.get("hires") or {}
    if hires:
        parts.append(f"Hires upscale: {hires['scale']:g}, Hires steps: {hires['steps']}, "
                     f"Hires upscaler: {hires['upscaler']}, Denoising strength: {hires['denoise']:g}")
    fd = rec.get("face_detail") or {}
    if fd:
        parts.append(f"Face detail: denoise {fd['denoise']:g} ({fd['detector']})")
    if (rec.get("hand_detail") or {}).get("denoise") is not None:
        parts.append(f"Hand detail: denoise {_num(rec['hand_detail']['denoise'], 0.35):g}")
    if isinstance(rec.get("max_detail"), dict):
        parts.append("Max detail: 2× Real-ESRGAN")
    if isinstance(rec.get("polish"), dict) and rec["polish"].get("auto") and rec["polish"].get("recipe"):
        parts.append(f"Polish: {rec['polish']['recipe']} (auto{' — best' if rec['polish'].get('best') else ''})")
    if isinstance(rec.get("colour"), dict) and rec["colour"].get("strength") is not None:
        parts.append(f"Colour strength: {_num(rec['colour']['strength'], 1.0):g}")
    if isinstance(rec.get("composition_control"), dict) and rec["composition_control"].get("model"):
        parts.append(f"Composition control: {rec['composition_control']['model']}, {_num(rec['composition_control'].get('strength'), 0.5):g}")
    if isinstance(rec.get("pose_control"), dict) and rec["pose_control"].get("model"):
        parts.append(f"Pose control: {rec['pose_control']['model']}, {_num(rec['pose_control'].get('strength'), 0.8):g}"
                     + (", legs hidden" if rec["pose_control"].get("legs") == "hidden" else ""))
    if (rec.get("eye_detail") or {}).get("denoise") is not None:
        parts.append(f"Eye detail: denoise {_num(rec['eye_detail']['denoise'], 0.3):g}")
        if rec["eye_detail"].get("style") == "natural":
            parts.append("Eye style: natural")
    if rec.get("emphasis") in ("compel", "a1111_normkeep"):      # no line = A1111's own maths (what A1111 / Forge pictures use)
        parts.append("Emphasis: " + ("Compel" if rec["emphasis"] == "compel" else "Norm-keep"))
    if rec.get("pag_scale"):
        parts.append(f"PAG scale: {rec['pag_scale']:g}")
    if rec.get("freeu"):
        parts.append("FreeU: on")
    if rec.get("cfg_rescale"):
        parts.append(f"CFG rescale: {rec['cfg_rescale']:g}")
    if rec.get("mode") == "inpaint":
        parts.append(f"Inpaint: denoise {rec.get('strength')}, padding {rec.get('inpaint_padding')}")
    model = rec.get("model") or {}
    if model.get("sha256_10"):
        parts.append(f"Model hash: {model['sha256_10']}")
    if model.get("file"):
        f = str(model["file"])
        parts.append(f"Model: {Path(f).stem if f.lower().endswith(('.safetensors', '.ckpt', '.pt', '.bin')) else f}")
    if rec.get("vae"):
        parts.append(f"VAE: {rec['vae']['file']}")
    if rec.get("strength") is not None:
        parts.append(f"Denoising strength: {rec['strength']}")
    if rec.get("source_image"):
        parts.append(f"img2img source: {rec['source_image']}")
    parts.append("Version: NaviDiffusion")
    if rec.get("loras"):   # last: PNG Info reads "LoRAs:" to the end of the line
        parts.append("LoRAs: " + ", ".join(f"{Path(l['file']).stem}:{l['weight']:g}" for l in rec["loras"]))
    return text + ("\n" + ", ".join(parts) if parts else "")


_SAVE_LOG: list | None = None          # a list while 🪄 一键出图 runs: every saved file's path is appended


def _save_outputs(images: list, meta: dict | None = None, pipe=None) -> list[Path]:
    """Save images with their generation record: A1111 'parameters' text plus an 'imagegen'
    JSON chunk with the exact model / VAE / LoRA files and weights. meta['seeds'] holds the
    seed actually used for each image (so every file is reproducible on its own)."""
    from PIL.PngImagePlugin import PngInfo
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    seeds = list(meta.pop("seeds", None) or [meta.pop("seed", -1)])
    var_seeds = list(meta.pop("var_seeds", None) or [])
    if "img2img_strength" in meta:
        meta["strength"] = meta.pop("img2img_strength")
    legacy_model, legacy_loras = meta.pop("model", None), meta.pop("loras", None)
    ts = int(time.time())
    saved = []
    for i, img in enumerate(images):
        seed_i = seeds[i] if i < len(seeds) else seeds[-1]
        extra_i = {"var_seed": var_seeds[i] if i < len(var_seeds) else var_seeds[-1]} if var_seeds else {}
        rec = _gen_record(pipe, **dict(meta, seed=seed_i, **extra_i))
        if pipe is None and legacy_model:
            rec["model"] = {"file": legacy_model}
        if pipe is None and legacy_loras:
            rec["loras"] = [{"file": n, "weight": w} for n, w in _loras_from_meta("", legacy_loras)[0]]
        if not rec.get("width") and hasattr(img, "size"):
            rec["width"], rec["height"] = img.size
        pnginfo = PngInfo()
        params_text = _params_text(rec)
        pnginfo.add_text("parameters", params_text)
        pnginfo.add_itxt("imagegen", _json.dumps(rec, ensure_ascii=False))
        img.info["parameters"] = params_text   # travels with the image to Upscale / img2img
        img.info["imagegen"] = _json.dumps(rec, ensure_ascii=False)
        path = OUTPUTS_DIR / f"{ts}_seed{seed_i}_{i}.png"
        n = 1
        while path.exists():   # two runs in the same second with the same seed
            path = OUTPUTS_DIR / f"{ts}_seed{seed_i}_{i}_{n}.png"
            n += 1
        img.save(path, pnginfo=pnginfo)
        img.info["saved_path"] = str(path)   # lets "📂 Show in folder" highlight this file
        saved.append(path)
    if _SAVE_LOG is not None:
        _SAVE_LOG.extend(saved)          # 🪄 一键出图 collects the files its run saved (⭐ favourite, the follow-up buttons)
    return saved


_ARCH_TAG = {"sd1": "SD 1.5", "sd2": "SD 2", "sdxl": "SDXL"}


def _tagged(items: list, arch_fn) -> list:
    """(name, path) → ("SDXL · name", path): the base model is read from the file header,
    so an SD 1.5 LoRA is easy to tell apart from an SDXL one before anything loads."""
    out = []
    for name, path in items:
        tag = _ARCH_TAG.get(arch_fn(path))
        out.append((f"{tag} · {name}" if tag else name, path))
    return out


def _checkpoint_choices() -> list:
    from backend.model_manager import checkpoint_arch
    return _tagged(list_checkpoints(), checkpoint_arch)


def _train_model_choices() -> list:
    """The Train tab's base models. With none installed, one entry whose value is "" (Prepare then asks for a model): the empty
    list left the dropdown's "" outside its choices, which Gradio warned about at every start of a fresh install."""
    return _checkpoint_choices() or [("(no checkpoint in models/checkpoints yet: add one, then 🔄 Refresh)", "")]


def _lora_choices(model_path=None) -> list:
    """LoRA dropdown choices. With a checkpoint given, the LoRAs made for its model family
    come first (alphabetical within each group), so the ones that can work are on top."""
    from backend.model_manager import lora_arch
    items = _tagged(list_loras(), lora_arch)
    if model_path:
        from backend.sd_pipeline import _is_sdxl
        try:
            want = "SDXL" if _is_sdxl(str(model_path)) else "SD 1.5"
        except Exception:
            want = None
        if want:
            items.sort(key=lambda c: not c[0].startswith(want + " ·"))   # stable: keeps A→Z
    return ["none"] + items


def _refresh_checkpoints() -> list:
    """Return checkpoints + common HF defaults if nothing local is installed."""
    local = _checkpoint_choices()  # list of ("SDXL · file", full_path) tuples
    local_values = {v for _, v in local}
    defaults = [
        # runwayml/… is only a redirect now and stabilityai/…-2-1 is no longer public (401)
        ("SD 1.5 base — Hugging Face, ~2 GB download", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
        ("SDXL base — Hugging Face, ~7 GB download", "stabilityai/stable-diffusion-xl-base-1.0"),
    ]
    return local + [d for d in defaults if d[1] not in local_values]


# ═════════════════════════════════════════════════════════════════════════════
# Choice lists
# ═════════════════════════════════════════════════════════════════════════════
_LIVE_LISTS: list = []        # (dropdown, its choices for the model selected on Generate): filled by the tabs, see _wire_live_lists


def _wire_live_lists(app, main_tabs, model_dd) -> None:
    """Fresh choice lists whenever the page loads or a tab is opened. Gradio keeps the lists a page was BUILT with, so a LoRA trained today, a
    downloaded model, a new card or saved setting was missing after a page reload (and on other tabs) until 🔄 Refresh or a restart."""
    lists = list(_LIVE_LISTS)

    def fresh(model):
        out = []
        for _, choices in lists:
            try:
                out.append(gr.update(choices=choices(model)))
            except Exception as e:                                  # one unreadable folder must not stop the others
                print(f"[Lists] {e}")
                out.append(gr.update())
        return out
    for event in (app.load, main_tabs.select):
        event(fresh, [model_dd], [dd for dd, _ in lists], api_name=False, show_progress="hidden", queue=False)


# ═════════════════════════════════════════════════════════════════════════════
# Build & launch
# ═════════════════════════════════════════════════════════════════════════════
# Ctrl+Enter (Cmd+Enter on Mac) presses Generate while the Generate tab is visible
_KEYBOARD_JS = """
() => {
  // The whole UI is styled for dark mode (inline colours included). Gradio otherwise
  // follows the OS light/dark setting, which gave white panels with light-grey text.
  const keepDark = () => { if (!document.body.classList.contains('dark')) document.body.classList.add('dark'); };
  keepDark();
  new MutationObserver(keepDark).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      const b = document.getElementById('gen-btn');
      if (b && b.offsetParent !== null) { e.preventDefault(); b.click(); }
    }
  });
  // Finished while you were in another tab? Say so in the tab title until you come back.
  // Gradio marks the outputs of a running event with the "pending" class.
  const baseTitle = document.title;
  let busy = false, busySince = 0;
  const check = () => {
    const now = !!document.querySelector('.pending');
    if (now && !busy) busySince = Date.now();
    if (!now && busy && document.hidden && Date.now() - busySince > 3000) {
      document.title = '✅ Done — ' + baseTitle;
    }
    busy = now;
  };
  new MutationObserver(check).observe(document.body,
    { subtree: true, attributes: true, attributeFilter: ['class'], childList: true });
  const reset = () => { if (document.title !== baseTitle && !document.hidden) document.title = baseTitle; };
  document.addEventListener('visibilitychange', reset);
  window.addEventListener('focus', reset);
  document.addEventListener('pointerdown', reset, true);
  document.addEventListener('keydown', reset, true);
}
"""


def build_app() -> gr.Blocks:
    # one file per tab; each gets this module and looks names up when it uses them
    from backend import (tab_bridge, tab_civitai, tab_generate, tab_history, tab_png_info, tab_settings, tab_train,
                         tab_upscale, tab_watermark)
    ns = sys.modules[__name__]
    from backend import theme as _theme
    css = _i18n.CSS + _theme.CSS
    _LIVE_LISTS.clear()

    with gr.Blocks(
        title="NaviDiffusion",
        analytics_enabled=False,
    ) as app:
        _profile = get_profile()
        gr.HTML(
            _theme.header_html(_device_badge() + (_npu_badge(_profile.npu) if _profile.npu.available else ''),
                               _theme.hints_button_html() + _i18n.toggle_button_html())
        )

        with gr.Tabs() as main_tabs:
            from backend import ui_simple as _ui_simple                  # 🪄 一键出图 first: a few plain choices, one button (it runs Generate's own pipeline)
            _simple_ui = _ui_simple.build_tab(ns)
            _gen_model_dd, _gen_lora_dd, _gen_vae_dd, _gen_ctrl = tab_generate.build_tab(ns)
            _ui_simple.wire(ns, _simple_ui, main_tabs)
            tab_bridge.build_tab(ns)
            _up_input = tab_upscale.build_tab(ns)
            tab_watermark.build_tab(ns)
            _png_btns = tab_png_info.build_tab(ns, _gen_ctrl, _up_input)
            tab_civitai.build_tab(ns, _gen_model_dd, _gen_lora_dd, _gen_vae_dd,
                                  (_gen_ctrl["lora_dd2"], _gen_ctrl["lora_dd3"]))
            tab_train.build_tab(ns, (_gen_lora_dd, _gen_ctrl["lora_dd2"], _gen_ctrl["lora_dd3"]))
            _hist_btns = tab_history.build_tab(ns, _gen_ctrl, _up_input, _png_btns["input"])
            from backend import ui_loop as _ui_loop
            _ui_loop.build_tab(ns)
            tab_settings.build_tab(ns)
            build_help_tab()
        _wire_live_lists(app, main_tabs, _gen_model_dd)

        # "Send to …" buttons take you to where the image went
        _TO_TOP_JS = "() => window.scrollTo({top: 0, behavior: 'smooth'})"
        for _b in _png_btns["to_generate"]:
            _b.click(lambda: gr.Tabs(selected="generate"), None, main_tabs)
        _hist_btns["to_png"].click(lambda: gr.Tabs(selected="pnginfo"), None, main_tabs)
        _hist_btns["to_generate"].click(lambda: gr.Tabs(selected="generate"), None, main_tabs)
        _hist_btns["to_upscale"].click(lambda: gr.Tabs(selected="upscale"), None, main_tabs)
        for _b in _png_btns["to_upscale"]:
            _b.click(lambda: gr.Tabs(selected="upscale"), None, main_tabs).then(
                None, None, None, js=_TO_TOP_JS)

        # Wire Gallery -> Upscale button
        def do_send_gal_to_up(sel, imgs):
            target = sel if sel is not None else (imgs[0] if imgs else None)
            if target is None:
                return gr.update(), '<p style="color:#f38ba8;font-size:13px;">⚠ No image available to send.</p>'
            return target, '<p style="color:#a6e3a1;font-size:13px;">✅ Image sent to Upscale tab!</p>'

        _gen_ctrl["gal_send_up_btn"].click(
            do_send_gal_to_up,
            [_gen_ctrl["selected_image"], _gen_ctrl["last_images"]],
            [_up_input, _gen_ctrl["gal_status"]],
        ).then(
            lambda imgs: gr.Tabs(selected="upscale") if imgs else gr.update(),
            [_gen_ctrl["last_images"]], main_tabs,
        ).then(None, None, None, js=_TO_TOP_JS)

    # 中文 / English: the labels (the API's names) stay English on the server; the page swaps what it shows (backend/i18n.py).
    # The table is read after every tab was built, so it holds every hint registered with T().
    # Gradio 6 takes the theme, stylesheet and page script in launch(); main() passes these on.
    app.page_options = dict(
        theme=_theme.make_theme(),
        css=css,
        js=_i18n.page_js("() => { (" + _KEYBOARD_JS.strip() + ")(); (" + _theme.JS.strip() + ")(); }"),
    )
    _serialize_gpu_events(app)
    return app


# Events that load, change or run the pipelines / the GPU. Gradio limits concurrency per event, so
# Generate could start while an X/Y grid, Auto-Loop or Bridge run was still going: both threads then
# loaded models / fused LoRAs on the same pipelines and the process died (access violation in
# safetensors load_file, 2026-09-30). One shared queue slot runs them one after another; Stop,
# typing helpers and the CPU-only taggers stay outside it.
_GPU_FNS = {"do_generate_ui", "do_xy_grid", "do_autoloop", "do_bridge", "do_inpaint_ui", "do_load_model",
            "do_upscale", "do_upscale_folder", "do_detect", "do_remove", "do_remove_folder", "do_train_start",
            "do_autocaption", "do_unload_blip", "on_apply_split", "on_gpu_select", "on_accel_te_toggle"}


def _serialize_gpu_events(blocks) -> int:
    n = 0
    for f in blocks.fns.values():
        if f.fn is not None and (getattr(f.fn, "__name__", "") in _GPU_FNS or getattr(f.fn, "_gpu_job", False)):
            f.concurrency_id, f.concurrency_limit = "gpu", 1
            if not getattr(f.fn, "_gpu_locked", False):
                f.fn = _locked(f.fn)
                f.fn._gpu_locked = f.fn._gpu_job = True
            n += 1
    return n


def _exit_with_parent() -> None:
    """Desktop window (Electron) sets IMAGEGEN_PARENT_PID: exit when that process is gone,
    so a crashed or force-closed window can't leave the backend holding the GPU."""
    pid = os.environ.get("IMAGEGEN_PARENT_PID", "")
    if not pid.isdigit() or sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Explicit types: with ctypes' default (signed 32-bit int) INFINITE = 0xFFFFFFFF overflows
    # and the watcher thread died silently.
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.WaitForSingleObject.restype = wintypes.DWORD
    handle = k32.OpenProcess(0x00100000, False, int(pid))   # SYNCHRONIZE
    if not handle:
        print(f"[Desktop] Parent process {pid} already gone — exiting.", flush=True)
        os._exit(0)

    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)

    def _watch():
        try:
            k32.WaitForSingleObject(handle, 0xFFFFFFFF)      # blocks until the window exits
            # stdout is a pipe to the (now dead) window: printing raises, so it must not
            # be able to stop the termination below.
            print("[Desktop] Window closed — stopping the backend.", flush=True)
        except BaseException:
            pass
        finally:
            # Not os._exit(): that runs DLL unload, where ZLUDA can hang (measured — the
            # process stayed alive holding the GPU). TerminateProcess skips it.
            k32.TerminateProcess(k32.GetCurrentProcess(), 0)
    threading.Thread(target=_watch, name="parent-watch", daemon=True).start()
    print(f"[Desktop] Will stop when the desktop window (PID {pid}) closes.", flush=True)


def main():
    args = _ARGS or _parse_args()
    _exit_with_parent()
    app = build_app()
    app.queue(max_size=50)
    # Gradio's quiet start leaves this line out, and the desktop window reads the port from it when a busy one had to move
    print(f"* Running on local URL:  http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}", flush=True)
    if _LOGIN:
        if args.host == "0.0.0.0":
            print(f"[Login] On a phone or another PC in your network: http://{_lan_address() or '<address of this PC>'}:{args.port}", flush=True)
        print(f"[Login] User name: {_LOGIN[0]}   Password: {_LOGIN[1]}", flush=True)
    app.launch(
        auth=_LOGIN,
        auth_message=_i18n.both("NaviDiffusion: the user name and password are in the window the app was started from.",
                                "用户名和密码显示在启动程序的那个窗口里。") if _LOGIN else None,
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        show_error=True,
        footer_links=[],
        run_history=False,          # Gradio 6 would keep every run (prompts, pictures) in the browser
        ssr_mode=False,
        quiet=True,
        # pictures kept in a folder outside the app (IMAGEGEN_OUTPUTS_DIR): without this Gradio refuses to show them in History and Studio Loop
        allowed_paths=[] if Path(OUTPUTS_DIR).resolve().is_relative_to(Path.cwd()) else [str(Path(OUTPUTS_DIR).resolve())],
        **app.page_options,
    )


if __name__ == "__main__":
    main()
