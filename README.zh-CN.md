<p align="center">
  <img src="docs/assets/header.svg" alt="NaviDiffusion：在 Windows 上用 AMD Radeon 显卡运行 Stable Diffusion" width="100%">
</p>

<p align="center"><a href="README.md">English</a> · <b>中文</b></p>

<p align="center">
  <a href="#快速开始"><b>快速开始</b></a> ·
  <a href="#我的显卡能用吗">支持的显卡</a> ·
  <a href="#速度">速度</a> ·
  <a href="#功能">功能</a> ·
  <a href="#文档">文档</a>
</p>

在自己的 Radeon 显卡上运行 Stable Diffusion 1.5、SDXL、Pony 和 Illustrious 模型，普通的 Windows 就行。一个脚本把所有东西装进一个文件夹，然后在浏览器里使用，界面可以在中文和英文之间切换。

这个项目最早是为 **RX 6700 XT 系列**（包括 6750 GRE）做的，AMD 自己的 Windows 工具不支持这些卡。现在它也能在 **RX 9070 XT** 上使用 AMD 的原生 ROCm PyTorch。2026 年 12 月之前，它叫 ImageGen Studio。

<p align="center"><img src="docs/assets/screenshot.png" alt="生成页面：左边选模型，中间写提示词，右边是画好的灯塔图片" width="100%"></p>

## 我的显卡能用吗

| 显卡 | 运行方式 | 状态 |
|---|---|---|
| **RX 9070 XT** (gfx1201) | 原生 ROCm | ✅ 已测试，最快 |
| **Radeon 780M** 核显 (gfx1103) | 原生 ROCm | ✅ 已测试，能用但慢 |
| **RX 6700 / 6700 XT / 6750 XT / 6750 GRE / 6700M / 6800M / 6850M XT** (gfx1031) | ZLUDA | ✅ 在 RX 6800M 上测试过 |
| RX 6800 / 6800 XT / 6900 XT / 6950 XT (gfx1030) | ZLUDA | 🟡 应该可以，欢迎反馈 |
| 其他 RX 7000 / 9000 | ZLUDA | 🟡 测试较少，欢迎反馈 |
| 其他支持 DirectX 12 的显卡 | DirectML | 🟠 能用，较慢 |

## 快速开始

需要 Windows 10（1803 以上）或 11、较新的 Adrenalin 驱动、16 GB 内存和约 20 GB 硬盘空间。每个 SDXL 模型另外需要约 7 GB。文件夹名里不要有 `!` 或 `%`。

**RX 9070 XT 或 780M**

1. 安装 Python 3.12：`winget install Python.Python.3.12`
2. [下载 ZIP](https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip)，解压到较短的路径，例如 `C:\ImageGen`
3. 运行 `ImageGenApp\install_rocm.bat`
4. 运行 `ImageGenApp\launch.bat`

**RX 6000 系列和其他显卡**

1. 安装 [AMD HIP SDK **6.4**](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html)（免费）
2. [下载 ZIP](https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip) 并解压，例如到 `C:\ImageGen`
3. 运行 `installer\setup.bat`
4. 运行 `ImageGenApp\launch.bat`

浏览器会打开 `http://127.0.0.1:7860`。还没有模型？在 **Civitai Hub** 标签页里可以搜索和下载。

> [!NOTE]
> 第一张图会很慢，但只慢这一次。显卡内核要先为你的卡编译：ZLUDA 最多约 15 分钟，原生 ROCm 每种图片尺寸约 1 分钟。之后每张图只要几秒到几十秒，取决于显卡。

**更新：** 关闭程序，运行 `installer\update.bat`。模型、设置和图片都会保留。

## 速度

RX 9070 XT，2026 年 12 月 30 日在程序里测得，内核已编译好：

| | 原生 ROCm | ZLUDA |
|---|---|---|
| SD 1.5 | **0.9 秒** | 2.4 秒 |
| SDXL | **3.4 秒** | 10.4 秒 |

两种方式下 SDXL 的显存峰值都约为 8.3 GB。RX 6800M 笔记本（12 GB，ZLUDA）上，SD 1.5 约 16 秒，SDXL 832 × 1216 约 90 秒。

## 功能

- 🪄 **一键出图**：选模型，说要画什么，按一个按钮。常用的中文词会自动换成标签。
- 🎨 **完整控制**：文生图、图生图、局部重绘、高清修复、14 种采样器、姿势和构图控制、X/Y 对比图、三个 LoRA 槽位（支持 LyCORIS）
- ✨ **细节修复**：自动找到脸、手和眼睛，用完整分辨率重画
- 🔁 **可以重现**：每张 PNG 都保存了设置，与 A1111 兼容。把图片拖进来，设置就全部恢复。
- 🎓 **LoRA 训练**：SD 1.5 和 SDXL，用同一张显卡
- 🔍 **后期处理**：Real-ESRGAN 放大、分块细化、去水印，可以处理单张或整个文件夹
- 🌐 **模型**：在程序里搜索和下载 Civitai 的模型
- 🧪 **告诉你哪里有问题**：显卡自检逐项对比显卡和 CPU 的结果；图片可能超出显存时会提前提醒

所有计算都在你自己的电脑上进行。程序不发送使用数据，页面也不从其他服务器加载任何内容。

## 文档

详细文档目前是英文的：[安装和启动选项](docs/INSTALL.md) · [硬件和性能](docs/HARDWARE.md) · [每个标签页的说明](ImageGenApp/README.md) · [故障排除](docs/TROUBLESHOOTING.md) · [工作原理](docs/HOW-IT-WORKS.md)。程序里的 Help 标签页有完整的中文说明。

## 反馈

最有用的是还没测试过的显卡的结果。运行 `ImageGenApp\report.bat`，它会收集显卡、驱动和版本信息并做一次自检，不会发送任何东西。看过内容后，贴到[新的 issue](https://github.com/kyzh99610/NaviDiffusion/issues/new/choose) 里。用中文写就可以。

## 致谢和许可证

MIT 许可证，见 [LICENSE](LICENSE)。本项目基于 [ZLUDA](https://github.com/vosen/ZLUDA)、[likelovewant](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU) 的 gfx1031 内核、AMD 的 ROCm、PyTorch、diffusers 和 Gradio。下载内容和许可证列在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型有各自的许可证，使用图片前请先查看。

本项目与 AMD、NVIDIA 和 ZLUDA 没有关联。
