"""
tab_settings.py: the Settings tab.
`build_tab(ns)` is called from app.build_app; `ns` is the app module, looked up when a name is used: the loaded model (`ns.sd`) is rebound on a
switch, and the tests replace names on the app module. Nothing here imports app.
"""
from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr

from backend import about as _about
from backend.i18n import L, T          # 中文 / English (backend/i18n.py)


def build_tab(ns):
    profile = ns.get_profile()

    with gr.Tab("⚙️ Settings"):
        with gr.Row():
            with gr.Column():
                from backend.ui_settings import build_prefs_section
                build_prefs_section(ns)
                gr.Markdown("### 🖥 GPU")

                # ── GPU picker ──────────────────────────────────────────────
                gpu_choices = [ns._gpu_choice_label(g) for g in profile.gpus] or ["CPU (no GPU detected)"]
                best_idx    = next(
                    (i for i, g in enumerate(profile.gpus) if g == profile.best_gpu), 0
                )
                import config as _gpu_cfg
                native_run = _gpu_cfg.NATIVE_ROCM and str(_gpu_cfg.DEVICE).startswith("cuda")
                gpu_radio = gr.Radio(
                    choices=gpu_choices,
                    value=gpu_choices[best_idx] if gpu_choices else None,
                    label="Active GPU for inference",
                    info=ns._native_gpu_note() if native_run else T("★ = the best GPU, picked by itself. You can choose another.", "★ = 自动选出的最好的 GPU。也可以换一个。"),
                    interactive=not native_run,
                )
                gpu_status = gr.HTML("")

                # ── GPU notes (warnings for RDNA4, iGPU, etc.) ─────────────
                gpu_notes_html = gr.HTML(
                    ns._build_gpu_notes_html(profile)
                )


                gr.Markdown("### 📂 Output folder")
                gr.HTML(f'<p style="color:#a5a3ad;font-size:14px;">Generated images are saved to '
                        f'<code>{ns.OUTPUTS_DIR}</code></p>')
                settings_open_out = gr.Button("📂 Open output folder", size="sm")
                settings_open_msg = gr.HTML("")

                def _open_outputs():
                    try:
                        os.startfile(str(ns.OUTPUTS_DIR))
                        return ""
                    except Exception as e:
                        return f'<p style="color:#f38ba8;">Could not open the folder: {html.escape(str(e))}</p>'
                settings_open_out.click(_open_outputs, None, settings_open_msg)

                gr.Markdown("### 🔑 Hugging Face token (optional)")
                hf_token_txt = gr.Textbox(
                    label="HF Token",
                    value="",                    # stored tokens stay out of Gradio's /config
                    type="password",
                    placeholder=T("●●● token saved — paste a new one to replace it", "●●● 令牌已保存 — 粘贴新的可替换") if ns.HF_TOKEN else T("hf_…", "hf_…（粘贴 HuggingFace 令牌）"),
                    info=T("Only needed for gated downloads (e.g. FLUX.1-dev, SD 3.x); the built-in SD 1.5 / SDXL downloads don't need one. Get one at huggingface.co/settings/tokens.", "只有受限的下载才需要（例如 FLUX.1-dev、SD 3.x）；自带的 SD 1.5 / SDXL 下载不需要。在 huggingface.co/settings/tokens 申请。"),
                )
                save_hf_btn    = gr.Button("Save HF Token")
                hf_token_status = gr.HTML("")

            with gr.Column():
                gr.Markdown("### 📁 Installed models")
                inventory_txt = gr.Textbox(
                    value=ns.model_dir_summary(),
                    label="Installed Models",
                    lines=6, interactive=False,
                )
                gr.Button("🔄 Refresh inventory").click(
                    lambda: ns.model_dir_summary(), [], [inventory_txt]
                )

                with gr.Accordion("🔍 Hardware report", open=False):
                    hw_report = gr.Textbox(
                        value=profile.summary,
                        label="Detected Hardware",
                        lines=12,
                        interactive=False,
                    )
                    refresh_hw_btn = gr.Button("🔄 Re-detect Hardware")

                with gr.Accordion("🩺 Report a problem", open=False):
                    gr.HTML(L('Makes a text with your app version, GPU, driver and package versions, to paste into a '
                              '<a href="https://github.com/kyzh99610/NaviDiffusion/issues/new/choose" target="_blank">bug report ↗</a>. '
                              'Your user name, folders and keys are left out, and nothing is sent anywhere. '
                              '<code>ImageGenApp\\report.bat</code> adds the GPU self-test.',
                              '生成一段文字：程序版本、显卡、驱动和各个包的版本，可以贴到 '
                              '<a href="https://github.com/kyzh99610/NaviDiffusion/issues/new/choose" target="_blank">问题反馈 ↗</a> 里。'
                              '用户名、文件夹和密钥都不会写进去，也不会发送到任何地方。'
                              '运行 <code>ImageGenApp\\report.bat</code> 还会加上显卡自检。'))
                    report_btn = gr.Button("🩺 Make the report")
                    report_txt = gr.Textbox(label="Problem report", lines=12, interactive=False, buttons=["copy"])
                    report_btn.click(_about.report, [], [report_txt])

                gr.Markdown("### 🔗 Links")
                gr.HTML(
                    '<p style="font-size:14px;line-height:1.9;">'
                    '<a href="https://civitai.com" target="_blank">Civitai — models &amp; LoRAs ↗</a><br>'
                    '<a href="https://huggingface.co/models?pipeline_tag=text-to-image" target="_blank">Hugging Face models ↗</a><br>'
                    '<a href="https://github.com/vosen/ZLUDA" target="_blank">ZLUDA (CUDA on AMD) ↗</a>'
                    '</p>'
                )

        with gr.Accordion("🧪 Advanced — experimental features (not needed on most PCs)", open=False):
            # ── NPU (only shown when one is detected) ─────────────────────
            if profile.npu.available:
                gr.Markdown("### ⚡ AMD XDNA NPU (Ryzen AI)")
                gr.HTML(ns._npu_badge(profile.npu))
                gr.Textbox(value=ns._build_npu_info(profile.npu), lines=5,
                           interactive=False, label="NPU Details")

            # Accelerated text encoding for SDXL (iGPU DML)
            _has_dml = "DmlExecutionProvider" in __import__("onnxruntime").get_available_providers()
            npu_sdxl_te = gr.Checkbox(
                label="⚡ Accelerated SDXL text encoding (iGPU)",
                value=False,
                interactive=_has_dml,
                info=(
                    T("Runs the SDXL text encoders on the integrated GPU. Only helps the DirectML backend: on native ROCm and ZLUDA they "
                      "already run on the graphics card. Prepared once on first use.",
                      "把 SDXL 的文本编码放到核显上运行。只对 DirectML 后端有用：native ROCm 和 ZLUDA 下它们本来就在独显上。第一次使用时准备一次。")
                    if _has_dml else
                    T("DirectML isn't available — install onnxruntime-directml.", "DirectML 不可用 — 需要安装 onnxruntime-directml。")
                ),
            )

            # ── SmartSplit — heterogeneous pipeline parallelism ──────────
            gr.Markdown("### 🔀 SmartSplit — Multi-Unit Pipeline")
            _cap = ns._get_smartsplit_cap()
            gr.HTML(ns._build_smartsplit_cap_html(_cap))

            if _cap.possible:
                if _cap.dgpu_dml_idx >= 0:
                    gr.HTML(
                        f'<p style="color:#cba6f7;font-size:13px;margin:4px 0 8px;">'
                        f'🎮 <b>DirectML split mode</b> — no ZLUDA required.<br>'
                        f'UNet stays on <b>{_cap.dgpu_name}</b> (dGPU DirectML).<br>'
                        f'Text Encoder + VAE offloaded to <b>CPU</b>, freeing ~3 GB dGPU VRAM.<br>'
                        f'Device dropdowns below are ignored in this mode.</p>'
                    )
                smartsplit_enable = gr.Checkbox(
                    label="Enable SmartSplit (iGPU + NPU + dGPU)",
                    value=False,
                    info=(
                        T("Spreads the work over every chip: text encoder on the NPU / integrated GPU, drawing on the graphics card, decoding on the integrated GPU. Frees up to ~3-4 GB on the graphics card.", "把工作分给所有芯片：文本编码放 NPU / 核显，画图放独显，解码放核显。最多能给独显省出约 3–4 GB 显存。")
                    ),
                )

                te_device_dd = gr.Dropdown(
                    choices=ns._smartsplit_te_choices(_cap),
                    value=ns._smartsplit_te_choices(_cap)[0],
                    label="Text Encoder device",
                    info=T("Where the text encoder runs. The NPU frees ~1 GB on the graphics card; the integrated GPU is next best.", "文本编码器在哪里运行。放 NPU 能给独显省约 1 GB；其次是核显。"),
                )
                vae_device_dd = gr.Dropdown(
                    choices=ns._smartsplit_vae_choices(_cap),
                    value=ns._smartsplit_vae_choices(_cap)[0],
                    label="VAE Decode device",
                    info=T("Where the finished picture is decoded. The integrated GPU frees ~2 GB on the graphics card; the CPU works but is slower.", "最后解码成图片的地方。放核显能给独显省约 2 GB；CPU 也行，但更慢。"),
                )
                apply_split_btn = gr.Button("⚙ Apply SmartSplit Config", variant="secondary")
                split_status    = gr.HTML("")

                def on_apply_split(enabled, te_dev, vae_dev):
                    _cap_now = ns._get_smartsplit_cap()
                    is_dml_split = enabled and _cap_now.dgpu_dml_idx >= 0
                    if not enabled or te_dev != "npu":      # the worker and its session would stay in memory for nothing
                        from backend.npu_bridge import get_npu_bridge
                        get_npu_bridge().stop()

                    if is_dml_split:
                        # DirectML multi-GPU mode — auto-configured, no ZLUDA needed. The split runs the text encoder and the VAE
                        # decode on the CPU (SmartSplitPipeline._setup exports nothing there): it said igpu_directml for both, so the
                        # applied status and describe() named the iGPU while Settings, the banner and auto() said CPU
                        ns._smartsplit_cfg = ns.SmartSplitConfig(
                            enabled=True,
                            text_encoder_device="cpu",
                            unet_device="dgpu_directml",
                            vae_device="cpu",
                            dgpu_dml_idx=_cap_now.dgpu_dml_idx,
                            igpu_dml_idx=_cap_now.igpu_dml_idx,
                        )
                    else:
                        ns._smartsplit_cfg = ns.SmartSplitConfig(
                            enabled=enabled,
                            text_encoder_device=te_dev,
                            unet_device="cuda",
                            vae_device=vae_dev,
                        )

                    # SmartSplit only applies to SD 1.5 pipeline
                    ns._sd15.unet_only_dml = is_dml_split

                    ns._smartsplit_pipe = None
                    reload_msg = ""
                    # SmartSplit only works with SD 1.5 — skip if SDXL model is active
                    if enabled and isinstance(ns.sd, ns.SDXLPipeline):
                        msg = '<p style="color:#f5c6a0;">⚠ SmartSplit not supported for SDXL/Pony/Illustrious. Load an SD 1.5 model first.</p>'
                    elif enabled and ns.sd.current_model:
                        # Force a reload so device placement takes effect immediately.
                        # torch_directml cannot free VRAM after allocation, so we must
                        # reload the model with the correct placement from the start.
                        prev = ns.sd.current_model
                        # Preserve active LoRAs so we can re-apply them after reload.
                        saved_adapters = dict(ns.sd._lora_adapters)
                        ns.sd.current_model = None  # bypass "already loaded" guard
                        r = ns.sd.load_model(prev, ns.sd._last_vae_path)
                        reload_msg = f" (model reloaded: {Path(prev).stem})"
                        # Re-apply LoRAs that were active before the reload.
                        if ns.sd.pipe is not None and saved_adapters:
                            ns.sd._lora_adapters = saved_adapters
                            try:
                                ns.sd._reload_all_loras()
                            except Exception as e:
                                print(f"[SmartSplit] LoRA re-apply after reload failed: {e}")
                        if ns.sd.pipe is not None:
                            try:
                                stem = Path(prev).stem
                                ns._smartsplit_pipe = ns.SmartSplitPipeline(ns.sd.pipe, ns._smartsplit_cfg, stem)
                                msg = f'<p style="color:#a6e3a1;">✅ {ns._smartsplit_cfg.describe()}{reload_msg}</p>'
                                te_on, vae_on = ns._smartsplit_pipe.te_on, ns._smartsplit_pipe.vae_on
                                if not is_dml_split and (te_on, vae_on) != (te_dev.upper(), vae_dev.upper()):
                                    msg += (f'<p style="color:#f9e2af;">⚠ It really runs: Text Encoder → {te_on}, VAE Decode → {vae_on}. '
                                            f'The console says why.</p>')
                            except Exception as e:
                                msg = f'<p style="color:#f38ba8;">❌ SmartSplit init failed: {e}</p>'
                        else:
                            msg = f'<p style="color:#f38ba8;">❌ Model reload failed: {r}</p>'
                    elif enabled:
                        msg = '<p style="color:#f5c6a0;">⚠ Load a model in Generate first, then re-apply.</p>'
                    else:
                        if ns._sd15.pipe is not None and hasattr(ns._sd15.pipe, "text_encoder"):      # "Text Encoder → cpu" moved it off the GPU
                            ns._sd15.pipe.text_encoder.to(ns._sd15.device)
                        msg = '<p style="color:#a5a3ad;">SmartSplit disabled.</p>'
                    return msg

                apply_split_btn.click(
                    on_apply_split,
                    [smartsplit_enable, te_device_dd, vae_device_dd],
                    [split_status],
                )

            else:
                gr.HTML(
                    f'<p style="color:#a5a3ad;font-size:13px;">'
                    f'SmartSplit not available on this system.<br>'
                    f'{_cap.reason}</p>'
                )

            # ── Accelerated TE toggle handler ─────────────────────────────
            def on_accel_te_toggle(enabled):
                from backend.sdxl_pipeline import set_sdxl_npu_te, _dml_igpu_id, accel_te_problem
                why = accel_te_problem(ns._sdxl.device) if enabled else None
                if why:
                    set_sdxl_npu_te(False)
                    return gr.update(value=False, info=ns._i18n.both("⚠ " + why, "⚠ 在这个后端上保持关闭：文本编码已经在你的显卡上跑了（新提示词约 0.5 秒，重复的有缓存）。用核显每条最多省 0.3 秒，却要占约 6 GB 内存。这个选项是给 DirectML 后端的，那里文本编码在 CPU 上跑。"))
                try:
                    if enabled:
                        _dml_igpu_id()
                except RuntimeError as e:      # no iGPU, or a Vega-class one (it hung under SmartSplit's VAE)
                    set_sdxl_npu_te(False)
                    why = str(e)
                    return gr.update(value=False, info=ns._i18n.both(f"⚠ {why[:1].upper()}{why[1:]}. The text encoders run on the GPU as usual.",
                                                                  "⚠ 没有可用的核显，所以保持关闭。文本编码照常在独显上运行。"))
                set_sdxl_npu_te(enabled)
                return gr.update(info=ns._i18n.both("Accelerated text encoding ✅ enabled (integrated GPU)" if enabled else "Accelerated text encoding disabled",
                                                 "核显加速文本编码 ✅ 已打开" if enabled else "核显加速文本编码已关闭"))

            npu_sdxl_te.input(
                on_accel_te_toggle,
                [npu_sdxl_te],
                [npu_sdxl_te],
            )


    # ── GPU change handler ────────────────────────────────────────────────────
    def on_gpu_select(choice):
        import config as _cfg
        # Parse index from label "GPU 0: ..."  or "★ GPU 0: ..."
        g = next((g for g in profile.gpus if f"GPU {g.index}:" in (choice or "")), None)
        if g is None:
            return '<p style="color:#f38ba8;">❌ Unknown GPU selection.</p>'
        if _cfg.NATIVE_ROCM and g.backend != "cuda_zluda":      # the radio is read-only there, the API isn't
            return f'<p style="color:#f9e2af;">{ns._native_gpu_note()}</p>'
        if g.backend == "cuda_zluda":
            ns.set_active_gpu(max(g.hip_index, 0), backend="cuda")
        elif g.backend == "directml":
            # DirectML numbers devices in its own order — find this GPU by name
            try:
                import torch_directml
                names = [torch_directml.device_name(i).rstrip("\x00")
                         for i in range(torch_directml.device_count())]
                dml_idx = next(i for i, n in enumerate(names)
                               if n.lower() == g.name.lower())
            except Exception:
                return (f'<p style="color:#f38ba8;">❌ {g.name} is not available through DirectML '
                        f'(install torch-directml).</p>')
            ns.set_active_gpu(dml_idx, backend="directml")
        else:
            ns.set_active_gpu(0, backend="cpu")
        for _p in (ns._sd15, ns._sdxl):     # weights live on the old device
            _p._unload()
        ns._smartsplit_pipe = None       # built for the old device
        dev = _cfg.DEVICE
        slow = (' iGPUs are much slower than the dGPU for image generation.'
                if g.is_igpu else '')
        return (f'<p style="color:#a6e3a1;">✅ Now using {g.name} ({dev}). The model reloads '
                f'on your next Generate.{slow}</p>')

    gpu_radio.change(on_gpu_select, [gpu_radio], [gpu_status])

    def on_refresh_hw():
        from backend import hardware_detector as _hd
        _hd._PROFILE = None  # clear cache
        p = _hd.get_profile()
        return p.summary

    refresh_hw_btn.click(on_refresh_hw, [], [hw_report])

    def save_hf_token(token):
        t = token.strip()
        if t:
            ns._persist_key("huggingface", t)
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t
            try:
                from huggingface_hub import login
                login(token=t, add_to_git_credential=False)
                return '<p style="color:#a6e3a1;">✅ HF token saved (persists across restarts).</p>'
            except Exception as e:
                return f'<p style="color:#f38ba8;">⚠ Saved to disk but HF login failed: {e}</p>'
        return '<p style="color:#f38ba8;">Token is empty.</p>'

    save_hf_btn.click(save_hf_token, [hf_token_txt], [hf_token_status])
