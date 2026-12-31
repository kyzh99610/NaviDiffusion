r"""
about.py: the version of this copy, and the problem report a bug report needs.

Standard library only, and nothing here imports torch or config: `report.bat` has to work when the installation is what's broken.

    report.bat               the report plus the GPU self-test -> ImageGenApp\logs\report.txt
    report.bat --no-test     without the self-test
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = APP_DIR.parent
ENVS = (("native ROCm (python-rocm)", "python-rocm"), ("ZLUDA / DirectML (python-3.12)", "python-3.12"))
PACKAGES = ("torch", "torch-directml", "torchvision", "diffusers", "transformers", "accelerate", "peft", "compel", "gradio", "onnxruntime-directml",
            "numpy", "safetensors")


def version() -> str:
    try:
        return (APP_DIR / "VERSION").read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


def scrub(text: str) -> str:
    """Take out what names the person: the install folder, user folders, the user and PC name, API keys and tokens."""
    for path, to in ((str(REPO_DIR), "<app>"), (os.path.expanduser("~"), "<user>")):
        for p in {path, path.replace("\\", "/"), path.replace("\\", "\\\\")}:
            if len(p) > 3:                                       # never a bare drive
                text = re.sub(re.escape(p), lambda _m: to, text, flags=re.I)
    text = re.sub(r"(?i)([a-z]:[\\/]+users[\\/]+)[^\\/\r\n\"']+", r"\1<user>", text)
    text = re.sub(r"\b(hf_|sk-|ghp_|github_pat_)[A-Za-z0-9_\-]{8,}", r"\1<removed>", text)
    text = re.sub(r"(?i)\b(token|api[_-]?key|authorization|bearer)(\s*[=:]\s*|\s+)[A-Za-z0-9_\-.]{16,}", r"\1\2<removed>", text)
    for name in (os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")):
        if name and len(name) > 2:
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", "<name>", text, flags=re.I)
    return text


def packages(env_dir: Path) -> dict[str, str]:
    """Installed versions, read from the folder names: works for an environment that doesn't start."""
    site = env_dir / "Lib" / "site-packages"
    found = {}
    for d in site.glob("*.dist-info") if site.is_dir() else ():
        name, _, ver = d.name[:-len(".dist-info")].partition("-")
        found[name.lower().replace("_", "-")] = ver
    return {p: found[p] for p in PACKAGES if p in found}


def display_drivers() -> list[str]:
    """'AMD Radeon RX 9070 XT, driver 32.0.x (Adrenalin 26.10.1)' for every display adapter Windows has a driver for."""
    try:
        import winreg
    except ImportError:
        return []
    out, base = [], r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for i in range(16):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{base}\{i:04d}") as k:
                def val(name, k=k):
                    try:
                        return str(winreg.QueryValueEx(k, name)[0])
                    except OSError:
                        return ""
                name, drv, adr = val("DriverDesc"), val("DriverVersion"), val("RadeonSoftwareVersion")
        except OSError:
            continue
        line = f"{name}, driver {drv or '?'}" + (f" (Adrenalin {adr})" if adr else "")
        if name and line not in out:
            out.append(line)
    return out


def memory() -> str:
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("ram", "ram_free", "commit", "commit_free", "virt", "virt_free", "ext")]
    st = Status(size=ctypes.sizeof(Status))
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return "?"
    except AttributeError:
        return "?"
    gb = 1024 ** 3
    return (f"{st.ram / gb:.0f} GB RAM ({st.ram_free / gb:.1f} free), commit limit {st.commit / gb:.0f} GB "
            f"({st.commit_free / gb:.1f} free)")


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor()


def _runtime() -> list[str]:
    try:
        sys.path.insert(0, str(APP_DIR))
        from backend import rocm_env
        bins = [p for _, p in rocm_env._candidates()] + [rocm_env.NATIVE_SITE / "_rocm_sdk_core" / "bin"]
        gpus = [f"HIP GPU {d.get('index', i)}: {d.get('name', '?')} ({d.get('arch', '?')})" for i, d in enumerate(rocm_env.gpu_devices(bins, unfiltered=True))]
        res = rocm_env.choose()
        if res.get("native_python"):
            problem = res.get("native_note")                      # a folder moved deeper after the install: the kernels don't open, and torch crashes
            return (gpus or ["HIP GPUs: none found"]) + [f"Runtime picked: native ROCm, {res.get('arch') or '?'}"] + ([f"PROBLEM: {problem}"] if problem else [])
        return (gpus or ["HIP GPUs: none found"]) + [f"Runtime picked: {res.get('runtime') or 'none'}, {res.get('arch') or '?'}"
                                                     + (f". Note: {res['note']}" if res.get("note") else "")]
    except Exception as e:                                       # a report never fails because one line of it did
        return [f"HIP runtime: could not be read ({type(e).__name__}: {e})"]


def report() -> str:
    lines = [f"NaviDiffusion {version()}", f"Windows {platform.version()} ({platform.machine()})", f"CPU: {cpu_name()}", f"Memory: {memory()}"]
    lines += [f"GPU: {d}" for d in display_drivers()] or ["GPU: no display driver found"]
    lines += _runtime()
    lines.append(f"ZLUDA v6: {'yes' if (REPO_DIR / 'ZLUDA_v6' / 'zluda' / 'zluda.exe').is_file() else 'no'}, "
                 f"gfx1031 kernels: {'yes' if (REPO_DIR / '_gfx1031_rocm624').is_dir() else 'no'}")
    for label, folder in ENVS:
        if (REPO_DIR / folder).is_dir():
            got = packages(REPO_DIR / folder)
            lines.append(f"{label}: " + (", ".join(f"{k} {v}" for k, v in got.items()) or "no packages installed"))
        else:
            lines.append(f"{label}: not installed")
    lines.append(f"Install path: {len(str(REPO_DIR))} characters" + (", with characters outside ASCII" if not str(REPO_DIR).isascii() else ""))
    return scrub("\n".join(lines))


def shorten(text: str, head: int = 3000, tail: int = 2000) -> str:
    """The start of a long output says what went wrong, the end how it ended: a native crash prints pages of addresses between them."""
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters left out ...]\n{text[-tail:]}"


def self_test(timeout: int = 1500) -> str:
    """selftest_zluda.py through the launcher this GPU uses. The first run on ZLUDA compiles kernels, which takes minutes."""
    sys.path.insert(0, str(APP_DIR))
    try:
        from backend import rocm_env
        native = bool(rocm_env.choose().get("native_python"))
    except Exception:
        native = (REPO_DIR / "python-rocm").is_dir()
    bat = "run_rocm.bat" if native else "run_zluda.bat"
    try:
        r = subprocess.run(["cmd", "/c", str(APP_DIR / bat), "selftest_zluda.py"], cwd=APP_DIR, capture_output=True, timeout=timeout,
                           env=dict(os.environ, PYTHONUTF8="1"), stdin=subprocess.DEVNULL)
        out = (r.stdout + r.stderr).decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        return scrub(f"{bat}, exit code {r.returncode}\n{shorten(out)}")
    except subprocess.TimeoutExpired:
        return f"{bat}: no result after {timeout // 60} minutes"
    except OSError as e:
        return scrub(f"{bat}: {e}")


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text = report()
    print(text, flush=True)
    if "--no-test" not in argv:
        print("\nTesting the GPU. This can take several minutes the first time on ZLUDA...", flush=True)
        test = self_test()
        print("\n" + test, flush=True)
        text += "\n\n" + test
    out = APP_DIR / "logs" / "report.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {out}\nNothing was sent anywhere. Read it, then paste it into your report.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
