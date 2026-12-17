from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return path if path.is_absolute() else (ROOT / path).resolve()


def find_ffmpeg() -> Path | None:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        candidates = sorted(winget_root.glob("Gyan.FFmpeg*/ffmpeg-*full_build/bin/ffmpeg.exe"), reverse=True)
        if candidates:
            return candidates[0]
    return None


def check_python_imports() -> list[tuple[bool, str]]:
    results = []
    modules = {
        "moviepy": "moviepy",
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "requests": "requests",
        "httpx": "httpx",
        "yaml": "PyYAML",
        "soundfile": "soundfile",
        "PIL": "Pillow",
        "cv2": "opencv-python-headless",
        "matplotlib": "matplotlib",
        "cartopy": "cartopy",
    }
    for module, package in modules.items():
        try:
            imported = importlib.import_module(module)
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = getattr(imported, "__version__", "sin versión expuesta")
            results.append((True, f"{package} importable ({version})"))
        except Exception as exc:
            results.append((False, f"{package} no importable: {exc}"))
    return results


def check_qwen_venv(qwen_root: Path) -> tuple[bool, str]:
    python = qwen_root / "venv" / "Scripts" / "python.exe"
    if not python.exists():
        return False, f"no existe {python}; ejecuta scripts/install_qwen3_tts.ps1"
    code = (
        "import json, torch, importlib.metadata as m;"
        "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
        "'cuda_available':torch.cuda.is_available(),"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
        "'qwen_tts':m.version('qwen-tts')}))"
    )
    proc = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, "error verificando Qwen3-TTS: " + (proc.stderr or proc.stdout)[-800:]
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return False, f"salida inesperada verificando Qwen3-TTS: {proc.stdout[-500:]} ({exc})"
    if not data.get("cuda_available"):
        return False, f"PyTorch del venv no ve CUDA: {data}"
    return True, f"Qwen3-TTS {data['qwen_tts']}; torch {data['torch']}; CUDA {data['cuda']}; GPU {data['gpu']}"


def service_ok(url: str) -> bool:
    try:
        return requests.get(url, timeout=5).ok
    except requests.RequestException:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verificación del entorno de producción documental")
    parser.add_argument("--services", action="store_true", help="Comprueba también ComfyUI:8188 y Qwen3-TTS:8880")
    parser.add_argument("--qwen-root", default=r"C:\AI\Qwen3-TTS")
    parser.add_argument("--comfy-root", default=r"C:\AI\ComfyUI")
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []

    def ok(message: str) -> None:
        print(f"[OK] {message}")

    def fail(message: str) -> None:
        failures.append(message)
        print(f"[ERROR] {message}")

    def warn(message: str) -> None:
        warnings.append(message)
        print(f"[AVISO] {message}")

    print("== Python del pipeline ==")
    if sys.version_info >= (3, 10):
        ok(f"Python {sys.version.split()[0]} en {sys.executable}")
    else:
        fail(f"Se necesita Python 3.10+; actual: {sys.version}")

    for passed, message in check_python_imports():
        ok(message) if passed else fail(message)

    print("\n== ffmpeg ==")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        fail("ffmpeg no encontrado; ejecuta scripts/install_ffmpeg.ps1")
    else:
        proc = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            ok(f"{ffmpeg} :: {proc.stdout.splitlines()[0]}")
        else:
            fail(f"ffmpeg no ejecuta correctamente: {ffmpeg}")

    print("\n== Configuración del proyecto ==")
    for file_name in ["config/pipeline.yaml", "config/voices.yaml", "config/maps.yaml"]:
        try:
            data = yaml.safe_load((ROOT / file_name).read_text(encoding="utf-8"))
            ok(f"{file_name} YAML válido ({len(data or {})} claves)")
        except Exception as exc:
            fail(f"{file_name} inválido: {exc}")
    try:
        json.loads((ROOT / "workflows/qwen_image_api.json").read_text(encoding="utf-8"))
        ok("workflows/qwen_image_api.json JSON válido en formato API")
    except Exception as exc:
        fail(f"workflow API inválido: {exc}")

    print("\n== ComfyUI ==")
    comfy_root = Path(args.comfy_root)
    if (comfy_root / "main.py").exists():
        ok(f"ComfyUI encontrado en {comfy_root}")
    else:
        fail(f"No se encontró ComfyUI en {comfy_root}")
    model = comfy_root / "models" / "diffusion_models" / "qwen_image_2.1_int8_convrot.safetensors"
    clip = comfy_root / "models" / "text_encoders" / "qwen3vl_8b_w4a8.safetensors"
    vae = comfy_root / "models" / "vae" / "qwen_image_2.1_vae_bf16.safetensors"
    for artifact in [model, clip, vae]:
        if artifact.exists():
            ok(f"modelo disponible: {artifact.name} ({artifact.stat().st_size / 1e9:.2f} GB)")
        else:
            fail(f"falta modelo de ComfyUI: {artifact}")

    print("\n== Qwen3-TTS / CUDA ==")
    passed, message = check_qwen_venv(Path(args.qwen_root))
    ok(message) if passed else fail(message)

    if args.services:
        print("\n== Servicios locales ==")
        if service_ok("http://127.0.0.1:8188/system_stats"):
            ok("ComfyUI responde en http://127.0.0.1:8188")
        else:
            warn("ComfyUI no responde en 8188; arráncalo con scripts/start_comfyui.ps1 antes de generar")
        if service_ok("http://127.0.0.1:8880/health"):
            ok("Qwen3-TTS responde en http://127.0.0.1:8880")
        else:
            warn("Qwen3-TTS no responde en 8880; arráncalo con scripts/start_tts_server.ps1 antes de generar")

    print("\n== Resumen ==")
    print(f"errores={len(failures)} avisos={len(warnings)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
