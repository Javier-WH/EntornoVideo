from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.gpu_lock import exclusive_gpu_lock
from orchestrator.progress import SceneProgressStore
from orchestrator.script_loader import DocumentaryScript, Scene, load_script, slugify
from skills.audio_utils import normalize_wav
from skills.images_skill import ComfyUIClient
from skills.layered_assets import has_transparency, remove_background
from skills.maps_skill import generate_map
from skills.sfx_skill import prepare_scene_sfx
from skills.tts_skill import QwenTTSClient
from skills.video_assembler import assemble_video, build_scene_asset

LOGGER = logging.getLogger("pipeline")


def resolve_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return path if path.is_absolute() else (base / path).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = resolve_path(path)
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_ffmpeg_binary(configured: str = "ffmpeg") -> Path:
    if configured and configured != "ffmpeg":
        candidate = resolve_path(configured)
        if candidate.exists():
            return candidate
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        for candidate in sorted(winget_root.glob("Gyan.FFmpeg*/ffmpeg-*full_build/bin/ffmpeg.exe"), reverse=True):
            if candidate.exists():
                return candidate
    raise FileNotFoundError("No se encontró ffmpeg. Ejecuta scripts/install_ffmpeg.ps1 o añade ffmpeg al PATH")


def configure_ffmpeg(config: dict[str, Any]) -> Path:
    binary = resolve_ffmpeg_binary(str((config.get("ffmpeg") or {}).get("binary") or "ffmpeg"))
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(binary)
    try:
        version = subprocess.run([str(binary), "-version"], capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()[0]
    except Exception as exc:
        raise RuntimeError(f"ffmpeg existe pero no se puede ejecutar: {binary}") from exc
    LOGGER.info("ffmpeg verificado: %s", version)
    return binary


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _output_dirs(
    config: dict[str, Any],
    script: DocumentaryScript,
    script_path: Path,
    output_root_override: str | None = None,
) -> dict[str, Path]:
    project_config = config.get("project") or {}
    if output_root_override:
        output_root = resolve_path(output_root_override, base=script_path.parent)
    else:
        output_mode = str(project_config.get("output_mode", "auto")).lower()
        external_script = not _is_within(script_path, ROOT)
        if external_script and output_mode in {"auto", "script_dir"}:
            output_root = (script_path.parent / "output").resolve()
        else:
            output_root = resolve_path(project_config.get("output_root", "outputs"))
    temp_root = resolve_path(project_config.get("temp_root", "temp"))
    project_dir = output_root / script.slug
    dirs = {
        "output_root": output_root,
        "temp_root": temp_root,
        "project": project_dir,
        "images": project_dir / "assets" / "images",
        "maps": project_dir / "assets" / "maps",
        "audio": project_dir / "assets" / "audio",
        "audio_normalized": project_dir / "assets" / "audio_normalized",
        "sfx": project_dir / "assets" / "sfx",
        "frames": project_dir / "assets" / "frames",
        "shorts_frames": project_dir / "assets" / "frames_shorts",
        "manifests": project_dir / "assets" / "manifests",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _shorts_output_root(
    shorts_config: dict[str, Any],
    script_path: Path,
    output_dir_override: str | None = None,
) -> Path:
    if output_dir_override:
        return resolve_path(output_dir_override, base=script_path.parent)
    external_script = not _is_within(script_path, ROOT)
    output_mode = str(shorts_config.get("output_mode", "auto")).lower()
    if external_script and output_mode in {"auto", "script_dir"}:
        return (script_path.parent / "shorts").resolve()
    return resolve_path(shorts_config.get("output_dir", "outputs/shorts"))


def _external_image_path(scene: Scene, script_path: Path) -> Path | None:
    if not scene.image_path:
        return None
    raw = Path(os.path.expandvars(os.path.expanduser(scene.image_path)))
    if raw.is_absolute():
        return raw
    relative_to_script = (script_path.parent / raw).resolve()
    if relative_to_script.exists():
        return relative_to_script
    return (ROOT / raw).resolve()


def valid_image_file(path: str | Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def valid_audio_file(path: str | Path) -> bool:
    try:
        with sf.SoundFile(str(path)) as audio:
            return len(audio) > 0 and audio.samplerate > 0
    except (OSError, RuntimeError, sf.SoundFileError):
        return False


def _optional_asset_path(value: Any, script_path: Path) -> Path | None:
    if not value:
        return None
    raw = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if raw.is_absolute():
        return raw
    relative_to_script = (script_path.parent / raw).resolve()
    if relative_to_script.exists():
        return relative_to_script
    return (ROOT / raw).resolve()


def layered_asset_paths(scene: Scene, dirs: dict[str, Path], script_path: Path) -> dict[str, Any]:
    background = dict(scene.layered_background or {})
    background_external = _optional_asset_path(background.get("image_path") or background.get("path"), script_path)
    background_path = background_external or (dirs["images"] / f"{scene.index:02d}_{scene.id}_background.png")
    overlays: list[dict[str, Any]] = []
    for position, item in enumerate(scene.layered_overlays or [], start=1):
        overlay = dict(item)
        overlay_id = slugify(str(overlay.get("overlay_id") or f"overlay_{position:02d}"), fallback=f"overlay-{position:02d}")
        external = _optional_asset_path(overlay.get("image_path") or overlay.get("path"), script_path)
        raw_path = external or (dirs["images"] / f"{scene.index:02d}_{scene.id}_{overlay_id}_raw.png")
        cutout_path = dirs["images"] / f"{scene.index:02d}_{scene.id}_{overlay_id}_cutout.png"
        final_path = cutout_path if overlay.get("remove_bg") else raw_path
        overlay.update({
            "overlay_id": overlay_id,
            "source_path": str(raw_path),
            "path": str(final_path),
            "external": bool(external),
        })
        overlays.append(overlay)
    return {
        "background": background,
        "background_path": background_path,
        "background_external": bool(background_external),
        "overlays": overlays,
    }


def generate_maps(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    maps_config: dict[str, Any],
    force: bool = False,
    progress: SceneProgressStore | None = None,
) -> dict[int, Path]:
    generated: dict[int, Path] = {}
    for scene in script.scenes:
        if scene.type != "map":
            continue
        output = dirs["maps"] / f"{scene.index:02d}_{scene.id}.png"
        reusable = output.exists() and valid_image_file(output) and not force
        if reusable:
            LOGGER.info("Mapa reutilizado escena %s: %s", scene.index, output)
            if progress:
                progress.mark_completed(scene.index, scene.id, "map", output, reused=True)
        else:
            LOGGER.info("Generando mapa escena %s: %s", scene.index, output)
            if progress:
                progress.mark_started(scene.index, scene.id, "map", output)
            try:
                result = generate_map(scene.map_spec or {}, output, maps_config)
                if not valid_image_file(output):
                    raise RuntimeError(f"El mapa generado no es una imagen válida: {output}")
            except Exception as exc:
                if progress:
                    progress.mark_failed(scene.index, scene.id, "map", exc, output)
                    progress.finish("failed", str(exc))
                raise
            if progress:
                progress.mark_completed(scene.index, scene.id, "map", output, renderer=result.renderer, reused=False)
            LOGGER.info("Mapa escena %s generado con %s", scene.index, result.renderer)
        generated[scene.index] = output
    return generated


def generate_images(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    config: dict[str, Any],
    script_path: Path,
    force: bool = False,
    progress: SceneProgressStore | None = None,
) -> dict[int, Path]:
    comfy_config = config.get("comfyui") or {}
    image_config = comfy_config.get("image") or {}
    client = ComfyUIClient(
        endpoint=comfy_config.get("endpoint", "http://127.0.0.1:8188"),
        workflow_path=resolve_path(comfy_config.get("workflow", "workflows/qwen_image_api.json")),
        timeout_sec=float(comfy_config.get("timeout_sec", 900)),
        poll_interval_sec=float(comfy_config.get("poll_interval_sec", 1.0)),
    )
    outputs: dict[int, Path] = {}
    generated_any = False
    cutout_jobs: list[tuple[Scene, dict[str, Any]]] = []

    def produce_image(
        scene: Scene,
        *,
        phase: str,
        output: Path,
        prompt_text: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
        prefix: str,
        **metadata: Any,
    ) -> bool:
        reusable = output.exists() and valid_image_file(output) and not force
        if reusable:
            LOGGER.info("Imagen reutilizada escena %s (%s): %s", scene.index, phase, output)
            if progress:
                progress.mark_completed(scene.index, scene.id, phase, output, reused=True, seed=seed, **metadata)
            return False
        LOGGER.info("Generando imagen escena %s (%s) de forma síncrona: %s", scene.index, phase, output)
        scene_style = scene.visual_style or {}
        if progress:
            progress.mark_started(scene.index, scene.id, phase, output, seed=seed, **metadata)
        try:
            client.generate_image(
                prompt_text=prompt_text,
                output_path=output,
                negative_prompt=negative_prompt or image_config.get("negative_prompt", ""),
                width=int(width),
                height=int(height),
                steps=int(scene_style.get("steps", image_config.get("steps", 20))),
                cfg=float(scene_style.get("cfg", image_config.get("cfg", 3.8))),
                sampler=image_config.get("sampler", "euler"),
                scheduler_internal=image_config.get("scheduler_internal", "simple"),
                seed=int(seed),
                model=image_config.get("model", "qwen_image_2.1_int8_convrot.safetensors"),
                clip=image_config.get("clip", "qwen3vl_8b_w4a8.safetensors"),
                vae=image_config.get("vae", "qwen_image_2.1_vae_bf16.safetensors"),
                filename_prefix=prefix,
                overwrite=True,
            )
            if not valid_image_file(output):
                raise RuntimeError(f"La imagen generada no es válida: {output}")
        except Exception as exc:
            if progress:
                progress.mark_failed(scene.index, scene.id, phase, exc, output, seed=seed, **metadata)
                progress.finish("failed", str(exc))
            raise
        if progress:
            progress.mark_completed(scene.index, scene.id, phase, output, seed=seed, reused=False, **metadata)
        return True

    for scene in script.scenes:
        if scene.type not in {"image", "layered_25d"}:
            continue
        scene_style = scene.visual_style or {}
        base_seed = scene.seed if scene.seed is not None else 100000 + scene.index * 100
        default_width = int(scene_style.get("width", image_config.get("width", 1344)))
        default_height = int(scene_style.get("height", image_config.get("height", 768)))

        if scene.type == "image":
            external = _external_image_path(scene, script_path)
            if external:
                if not external.exists() or not valid_image_file(external):
                    error = FileNotFoundError(f"La imagen externa de la escena {scene.index} no existe o no es válida: {external}")
                    if progress:
                        progress.mark_failed(scene.index, scene.id, "image", error, external)
                    raise error
                outputs[scene.index] = external
                if progress:
                    progress.mark_completed(scene.index, scene.id, "image", external, reused=True, external=True)
                continue
            output = dirs["images"] / f"{scene.index:02d}_{scene.id}.png"
            generated_any = produce_image(
                scene,
                phase="image",
                output=output,
                prompt_text=scene.visual_prompt,
                negative_prompt=scene.negative_prompt,
                width=default_width,
                height=default_height,
                seed=base_seed,
                prefix=f"{script.slug}_{scene.index:02d}_{scene.id}",
            ) or generated_any
            outputs[scene.index] = output
            continue

        layered = layered_asset_paths(scene, dirs, script_path)
        layered_negative = str(
            scene.negative_prompt
            or scene_style.get("negative_prompt")
            or image_config.get("layered_negative_prompt")
            or image_config.get("negative_prompt", "")
        )
        background_path = Path(layered["background_path"])
        outputs[scene.index] = background_path
        if layered["background_external"]:
            if not background_path.exists() or not valid_image_file(background_path):
                error = FileNotFoundError(f"El fondo externo de la escena {scene.index} no existe o no es válido: {background_path}")
                if progress:
                    progress.mark_failed(scene.index, scene.id, "image", error, background_path)
                raise error
            if progress:
                progress.mark_completed(scene.index, scene.id, "image", background_path, reused=True, external=True)
        else:
            generated_any = produce_image(
                scene,
                phase="image",
                output=background_path,
                prompt_text=str(layered["background"].get("prompt") or scene.visual_prompt),
                negative_prompt=str(layered["background"].get("negative_prompt") or layered_negative),
                width=int(layered["background"].get("width", default_width)),
                height=int(layered["background"].get("height", default_height)),
                seed=int(layered["background"].get("seed", base_seed)),
                prefix=f"{script.slug}_{scene.index:02d}_{scene.id}_background",
                layer="background",
            ) or generated_any

        for overlay_position, overlay in enumerate(layered["overlays"], start=1):
            overlay_id = str(overlay["overlay_id"])
            source_path = Path(overlay["source_path"])
            final_path = Path(overlay["path"])
            phase = f"overlay_{overlay_id}"
            remove_bg = bool(overlay.get("remove_bg"))
            cutout_ready = final_path.exists() and valid_image_file(final_path) and has_transparency(final_path) and not force
            cutout_stale = (
                remove_bg
                and final_path.exists()
                and source_path.exists()
                and final_path.stat().st_mtime < source_path.stat().st_mtime
            )
            if remove_bg and cutout_ready and not cutout_stale:
                LOGGER.info("Recorte reutilizado escena %s overlay %s: %s", scene.index, overlay_id, final_path)
                if progress:
                    progress.mark_completed(scene.index, scene.id, phase, final_path, reused=True, overlay_id=overlay_id)
                continue

            if overlay.get("external"):
                if not source_path.exists() or not valid_image_file(source_path):
                    error = FileNotFoundError(f"El overlay externo {overlay_id} de la escena {scene.index} no existe o no es válido: {source_path}")
                    if progress:
                        progress.mark_failed(scene.index, scene.id, phase, error, source_path, overlay_id=overlay_id)
                    raise error
                generated_source = False
                if progress:
                    progress.mark_completed(scene.index, scene.id, phase, source_path, reused=True, external=True, overlay_id=overlay_id)
            else:
                overlay_width = int(overlay.get("width", scene_style.get("overlay_width", image_config.get("overlay_width", 768))))
                overlay_height = int(overlay.get("height", scene_style.get("overlay_height", image_config.get("overlay_height", 1344))))
                overlay_seed = int(overlay.get("seed", base_seed + overlay_position))
                generated_source = produce_image(
                    scene,
                    phase=phase,
                    output=source_path,
                    prompt_text=str(overlay.get("prompt") or ""),
                    negative_prompt=str(overlay.get("negative_prompt") or layered_negative),
                    width=overlay_width,
                    height=overlay_height,
                    seed=overlay_seed,
                    prefix=f"{script.slug}_{scene.index:02d}_{scene.id}_{overlay_id}",
                    overlay_id=overlay_id,
                )
                generated_any = generated_source or generated_any

            if remove_bg:
                needs_cutout = generated_source or cutout_stale or not cutout_ready
                if needs_cutout:
                    cutout_jobs.append((scene, overlay))
            elif not final_path.exists() or not valid_image_file(final_path):
                raise RuntimeError(f"El overlay generado no es válido: {final_path}")

    if generated_any and comfy_config.get("free_after_images", True):
        client.free_memory(unload_models=True, free_memory=True)
        LOGGER.info("Solicitada liberación de modelos/caché de ComfyUI antes del recorte CPU y la fase TTS")

    for scene, overlay in cutout_jobs:
        overlay_id = str(overlay["overlay_id"])
        source_path = Path(overlay["source_path"])
        final_path = Path(overlay["path"])
        phase = f"cutout_{overlay_id}"
        if progress:
            progress.mark_started(scene.index, scene.id, phase, final_path, source=str(source_path), overlay_id=overlay_id)
        try:
            remove_background(source_path, final_path, overwrite=True)
            if not valid_image_file(final_path) or not has_transparency(final_path):
                raise RuntimeError(f"El recorte transparente no es válido: {final_path}")
        except Exception as exc:
            if progress:
                progress.mark_failed(scene.index, scene.id, phase, exc, final_path, source=str(source_path), overlay_id=overlay_id)
                progress.finish("failed", str(exc))
            raise
        if progress:
            progress.mark_completed(scene.index, scene.id, phase, final_path, reused=False, overlay_id=overlay_id)
        LOGGER.info("Recorte transparente generado escena %s overlay %s: %s", scene.index, overlay_id, final_path)
    return outputs


def generate_audios(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    config: dict[str, Any],
    voices_config: dict[str, Any],
    force: bool = False,
    progress: SceneProgressStore | None = None,
) -> dict[int, tuple[Path, float]]:
    tts_config = config.get("tts") or {}
    client = QwenTTSClient(
        endpoint=tts_config.get("endpoint", "http://127.0.0.1:8880"),
        synthesize_path=tts_config.get("synthesize_path", "/synthesize"),
        timeout_sec=float(tts_config.get("timeout_sec", 600)),
    )
    outputs: dict[int, tuple[Path, float]] = {}
    voices = voices_config.get("voices") or {}
    generated_any = False
    for scene in script.scenes:
        output = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        voice = (scene.voice or tts_config.get("default_voice") or voices_config.get("default_voice") or "eric").lower()
        voice_profile = voices.get(voice) or {}
        instruct = scene.instruct or voice_profile.get("instruct") or voices_config.get("default_instruct") or ""
        language = scene.language or script.language or tts_config.get("default_language") or voices_config.get("default_language") or "spanish"
        reusable = output.exists() and valid_audio_file(output) and not force
        if reusable:
            with sf.SoundFile(str(output)) as audio:
                duration = len(audio) / float(audio.samplerate)
            LOGGER.info("Audio reutilizado escena %s: %s", scene.index, output)
            outputs[scene.index] = (output, duration)
            if progress:
                progress.mark_completed(scene.index, scene.id, "audio", output, reused=True, voice=voice, duration_sec=duration)
            continue
        LOGGER.info("Generando audio escena %s con voz %s de forma síncrona", scene.index, voice)
        if progress:
            progress.mark_started(scene.index, scene.id, "audio", output, voice=voice)
        try:
            result = client.synthesize(
                text=scene.narration,
                output_path=output,
                speaker=voice,
                language=language,
                instruct=instruct,
                overwrite=True,
            )
            if not valid_audio_file(result.path):
                raise RuntimeError(f"El audio generado no es válido: {result.path}")
        except Exception as exc:
            if progress:
                progress.mark_failed(scene.index, scene.id, "audio", exc, output, voice=voice)
                progress.finish("failed", str(exc))
            raise
        if progress:
            progress.mark_completed(scene.index, scene.id, "audio", result.path, reused=False, voice=voice, duration_sec=result.duration_sec)
        outputs[scene.index] = (result.path, result.duration_sec)
        generated_any = True
    if generated_any and tts_config.get("free_after_audio", True):
        if client.free_memory():
            LOGGER.info("Solicitada liberación del modelo Qwen3-TTS antes del ensamblaje")
        else:
            LOGGER.warning("Qwen3-TTS no confirmó la liberación de memoria antes del ensamblaje")
    return outputs


def prepare_sfx_assets(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    progress: SceneProgressStore | None = None,
) -> dict[int, list[dict[str, Any]]]:
    prepared: dict[int, list[dict[str, Any]]] = {}
    for scene in script.scenes:
        if progress:
            progress.mark_started(scene.index, scene.id, "sfx", dirs["sfx"])
        try:
            events = prepare_scene_sfx(scene, dirs["sfx"]) if scene.sfx_enabled else []
        except Exception as exc:
            if progress:
                progress.mark_failed(scene.index, scene.id, "sfx", exc, dirs["sfx"])
                progress.finish("failed", str(exc))
            raise
        scene.sfx = events
        prepared[scene.index] = events
        if progress:
            progress.mark_completed(scene.index, scene.id, "sfx", dirs["sfx"], count=len(events))
        if events:
            LOGGER.info("SFX preparados para escena %s: %s", scene.index, len(events))
    return prepared


def prepare_normalized_audios(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    config: dict[str, Any],
    progress: SceneProgressStore | None = None,
) -> dict[int, tuple[Path, float]]:
    audio_config = config.get("audio") or {}
    normalization = audio_config.get("narration") or {}
    outputs: dict[int, tuple[Path, float]] = {}
    if not normalization.get("enabled", True):
        return outputs
    voice_defaults = (script.defaults or {}).get("voice") or {}
    normalization_settings = {
        "target_rms_db": float(normalization.get("target_rms_db", -20.0)),
        "peak_ceiling_db": float(voice_defaults.get("normalize_peak_db", normalization.get("peak_ceiling_db", -1.5))),
        "max_gain_db": float(normalization.get("max_gain_db", 14.0)),
        "max_attenuation_db": float(normalization.get("max_attenuation_db", 12.0)),
    }
    for scene in script.scenes:
        source = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        target = dirs["audio_normalized"] / f"{scene.index:02d}_{scene.id}.wav"
        metadata_path = target.with_suffix(".json")
        if not source.exists():
            continue
        metadata_matches = False
        if metadata_path.exists():
            try:
                metadata_matches = json.loads(metadata_path.read_text(encoding="utf-8")).get("normalization") == normalization_settings
            except (OSError, ValueError):
                metadata_matches = False
        reusable = (
            target.exists()
            and valid_audio_file(target)
            and target.stat().st_mtime >= source.stat().st_mtime
            and target.stat().st_size > 0
            and metadata_matches
        )
        if reusable:
            with sf.SoundFile(str(target)) as audio:
                duration = len(audio) / float(audio.samplerate)
            outputs[scene.index] = (target, duration)
            if progress:
                progress.mark_completed(scene.index, scene.id, "audio_normalized", target, reused=True, duration_sec=duration)
            continue
        if progress:
            progress.mark_started(scene.index, scene.id, "audio_normalized", target, source=str(source))
        try:
            result = normalize_wav(source, target, **normalization_settings)
            write_json(metadata_path, {"normalization": normalization_settings, "source": str(source)})
        except Exception as exc:
            if progress:
                progress.mark_failed(scene.index, scene.id, "audio_normalized", exc, target, source=str(source))
                progress.finish("failed", str(exc))
            raise
        outputs[scene.index] = (target, float(result["duration_sec"]))
        if progress:
            progress.mark_completed(
                scene.index,
                scene.id,
                "audio_normalized",
                target,
                reused=False,
                duration_sec=float(result["duration_sec"]),
                gain_db=float(result["gain_db"]),
                input_rms_db=float(result["input_rms_db"]),
                input_peak_db=float(result["input_peak_db"]),
                output_rms_db=float(result["rms_db"]),
                output_peak_db=float(result["peak_db"]),
            )
        LOGGER.info(
            "Audio normalizado escena %s: gain %.2f dB, RMS %.1f -> %.1f dBFS, pico %.1f dBFS",
            scene.index,
            float(result["gain_db"]),
            float(result["input_rms_db"]),
            float(result["rms_db"]),
            float(result["peak_db"]),
        )
    return outputs


def expected_assets(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    script_path: Path,
    normalized_audio: dict[int, tuple[Path, float]] | None = None,
) -> dict[int, dict[str, Any]]:
    assets: dict[int, dict[str, Any]] = {}
    normalized_audio = normalized_audio or {}
    for scene in script.scenes:
        image_path = dirs["maps"] / f"{scene.index:02d}_{scene.id}.png" if scene.type == "map" else dirs["images"] / f"{scene.index:02d}_{scene.id}.png"
        external = _external_image_path(scene, script_path)
        if scene.type == "image" and external:
            image_path = external
        layered_overlays: list[dict[str, Any]] = []
        if scene.type == "layered_25d":
            layered = layered_asset_paths(scene, dirs, script_path)
            image_path = Path(layered["background_path"])
            layered_overlays = layered["overlays"]
        audio_path = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        normalized = normalized_audio.get(scene.index)
        if normalized and normalized[0].exists():
            audio_path = normalized[0]
        asset = build_scene_asset(scene, image_path, audio_path)
        if scene.type == "layered_25d":
            asset["layered_overlays"] = layered_overlays
        assets[scene.index] = asset
    return assets


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_services(config: dict[str, Any], need_comfy: bool, need_tts: bool) -> None:
    if need_comfy:
        comfy_config = config.get("comfyui") or {}
        client = ComfyUIClient(
            endpoint=comfy_config.get("endpoint", "http://127.0.0.1:8188"),
            workflow_path=resolve_path(comfy_config.get("workflow", "workflows/qwen_image_api.json")),
        )
        if not client.health():
            raise RuntimeError("ComfyUI no responde en http://127.0.0.1:8188. Ejecuta scripts/start_comfyui.ps1")
    if need_tts:
        tts_config = config.get("tts") or {}
        client = QwenTTSClient(tts_config.get("endpoint", "http://127.0.0.1:8880"), tts_config.get("synthesize_path", "/synthesize"))
        if not client.health():
            raise RuntimeError("Qwen3-TTS no responde en http://127.0.0.1:8880. Ejecuta scripts/start_tts_server.ps1")


def scenes_needing_images(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    script_path: Path,
    force: bool = False,
) -> list[Scene]:
    pending = []
    for scene in script.scenes:
        if scene.type == "image":
            if _external_image_path(scene, script_path):
                continue
            output = dirs["images"] / f"{scene.index:02d}_{scene.id}.png"
            if force or not output.exists() or not valid_image_file(output):
                pending.append(scene)
            continue
        if scene.type != "layered_25d":
            continue
        layered = layered_asset_paths(scene, dirs, script_path)
        needs_background = force or not layered["background_external"] and (
            not Path(layered["background_path"]).exists() or not valid_image_file(layered["background_path"])
        )
        needs_overlay = False
        for overlay in layered["overlays"]:
            if overlay.get("external") and not force:
                continue
            source_path = Path(overlay["source_path"])
            if force or not source_path.exists() or not valid_image_file(source_path):
                needs_overlay = True
                break
        if needs_background or needs_overlay:
            pending.append(scene)
    return pending


def scenes_needing_audio(script: DocumentaryScript, dirs: dict[str, Path], force: bool = False) -> list[Scene]:
    pending = []
    for scene in script.scenes:
        output = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        if force or not output.exists() or not valid_audio_file(output):
            pending.append(scene)
    return pending


def _assemble_with_progress(progress: SceneProgressStore, *args, **kwargs) -> dict[str, Any]:
    try:
        return assemble_video(*args, **kwargs)
    except Exception as exc:
        progress.finish("failed", str(exc))
        raise


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    ca_bundle = os.environ.get("CURL_CA_BUNDLE")
    if ca_bundle and not Path(ca_bundle).exists():
        os.environ.pop("CURL_CA_BUNDLE", None)
    config = load_yaml(args.config)
    voices_config = load_yaml(args.voices_config)
    maps_config = load_yaml(args.maps_config)
    script_path = Path(args.script).resolve()
    script = load_script(script_path)
    dirs = _output_dirs(config, script, script_path, output_root_override=args.output_root)
    ffmpeg_binary = configure_ffmpeg(config)

    LOGGER.info("Guion cargado: %s (%s escenas, %s shorts)", script.title, len(script.scenes), len(script.shorts))
    if args.dry_run:
        plan = {
            "title": script.title,
            "slug": script.slug,
            "scenes": [{"index": s.index, "id": s.id, "type": s.type, "narration_chars": len(s.narration)} for s in script.scenes],
            "shorts": [{"title": s.title, "slug": s.slug, "scenes": s.scene_indices, "order": s.order} for s in script.shorts],
        }
        write_json(dirs["manifests"] / "dry_run_plan.json", plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    progress = SceneProgressStore(
        dirs["manifests"] / "generation_state.json",
        script_slug=script.slug,
        script_title=script.title,
        total_scenes=len(script.scenes),
    )
    need_comfy = not args.skip_images and bool(scenes_needing_images(script, dirs, script_path, force=args.force_images))
    need_tts = not args.skip_audio and bool(scenes_needing_audio(script, dirs, force=args.force_audio))
    if not args.no_service_check:
        check_services(config, need_comfy=need_comfy, need_tts=need_tts)

    image_outputs: dict[int, Path] = {}
    audio_outputs: dict[int, tuple[Path, float]] = {}
    if not args.skip_maps:
        image_outputs.update(generate_maps(script, dirs, maps_config, force=args.force_maps, progress=progress))

    lock_file = resolve_path((config.get("gpu") or {}).get("lock_file", "temp/gpu.lock"))
    lock_timeout = float((config.get("gpu") or {}).get("acquire_timeout_sec", 0))
    LOGGER.info("Adquiriendo lock exclusivo de GPU para imágenes y audios: %s", lock_file)
    with exclusive_gpu_lock(lock_file, timeout_sec=lock_timeout):
        if not args.skip_images:
            image_outputs.update(generate_images(script, dirs, config, script_path, force=args.force_images, progress=progress))
        if not args.skip_audio:
            audio_outputs = generate_audios(script, dirs, config, voices_config, force=args.force_audio, progress=progress)
    LOGGER.info("Lock exclusivo de GPU liberado")

    sfx_outputs = prepare_sfx_assets(script, dirs, progress=progress)
    normalized_audio_outputs = prepare_normalized_audios(script, dirs, config, progress=progress)
    assets = expected_assets(script, dirs, script_path, normalized_audio_outputs)
    generation_manifest = {
        "script": str(script_path),
        "title": script.title,
        "slug": script.slug,
        "scenes": assets,
        "generated_images": {str(k): str(v) for k, v in image_outputs.items()},
        "generated_audio": {str(k): {"path": str(v[0]), "duration_sec": v[1]} for k, v in audio_outputs.items()},
        "normalized_audio": {str(k): {"path": str(v[0]), "duration_sec": v[1]} for k, v in normalized_audio_outputs.items()},
        "generated_sfx": {str(k): v for k, v in sfx_outputs.items() if v},
        "progress_state": str(dirs["manifests"] / "generation_state.json"),
    }
    write_json(dirs["manifests"] / "generation_assets.json", generation_manifest)

    missing = []
    for scene in script.scenes:
        asset = assets[scene.index]
        if not Path(asset["image_path"]).exists() or not valid_image_file(asset["image_path"]):
            missing.append(f"imagen escena {scene.index}: {asset['image_path']}")
        if scene.type == "layered_25d":
            for overlay in asset.get("layered_overlays") or []:
                overlay_path = overlay.get("path")
                if not overlay_path or not Path(overlay_path).exists() or not valid_image_file(overlay_path):
                    missing.append(f"overlay escena {scene.index} ({overlay.get('overlay_id')}): {overlay_path}")
                elif overlay.get("remove_bg") and not has_transparency(overlay_path):
                    missing.append(f"overlay sin transparencia escena {scene.index} ({overlay.get('overlay_id')}): {overlay_path}")
        if not Path(asset["audio_path"]).exists() or not valid_audio_file(asset["audio_path"]):
            missing.append(f"audio escena {scene.index}: {asset['audio_path']}")
    if missing:
        error = FileNotFoundError("Faltan assets para ensamblar:\n" + "\n".join(missing))
        progress.finish("failed", str(error))
        raise error
    for scene in script.scenes:
        progress.mark_scene_completed(scene.index, scene.id)

    video_config = config.get("video") or {}
    main_output = dirs["project"] / str(video_config.get("output_name", "video_final.mp4"))
    main_assets = [assets[scene.index] for scene in script.scenes]
    main_resolution = script.resolution or video_config.get("resolution", [1920, 1080])
    main_fps = int(script.fps or video_config.get("fps", 24))
    LOGGER.info("Ensamblando video principal en %s", main_output)
    main_result = _assemble_with_progress(
        progress,
        main_assets,
        main_output,
        resolution=main_resolution,
        fps=main_fps,
        temp_dir=dirs["frames"] / "main",
        fit=video_config.get("fit", "cover"),
        codec=video_config.get("codec", "libx264"),
        audio_codec=video_config.get("audio_codec", "aac"),
        bitrate=video_config.get("bitrate", "8000k"),
        audio_bitrate=video_config.get("audio_bitrate", "192k"),
        preset=video_config.get("preset", "medium"),
        threads=int((config.get("ffmpeg") or {}).get("threads", 0)),
        metadata_path=dirs["manifests"] / "video_main.json",
        camera_config=video_config.get("camera") or {},
        audio_config=config.get("audio") or {},
        export_config=video_config.get("export") or {},
        ffmpeg_binary=str(ffmpeg_binary),
    )

    shorts_results = []
    shorts_config = config.get("shorts") or {}
    if shorts_config.get("enabled", True) and not args.skip_shorts and script.shorts:
        shorts_output_root = _shorts_output_root(shorts_config, script_path, output_dir_override=args.shorts_output_dir)
        shorts_output_root.mkdir(parents=True, exist_ok=True)
        for short in sorted(script.shorts, key=lambda item: (item.order, item.slug)):
            selected = [assets[idx] for idx in short.scene_indices if idx in assets]
            if len(selected) < int(shorts_config.get("min_scenes", 1)):
                LOGGER.warning("Short %s omitido por no tener suficientes escenas", short.slug)
                continue
            output = shorts_output_root / f"{script.slug}_{short.slug}.mp4"
            short_resolution = short.resolution or shorts_config.get("resolution", [1080, 1920])
            short_fit = short.crop_strategy or shorts_config.get("framing_strategy", "smart_center_crop")
            LOGGER.info("Ensamblando Short %s con escenas %s reutilizando assets ya generados", short.slug, short.scene_indices)
            result = _assemble_with_progress(
                progress,
                selected,
                output,
                resolution=short_resolution,
                fps=int(shorts_config.get("fps", main_fps)),
                temp_dir=dirs["shorts_frames"] / short.slug,
                fit=short_fit,
                codec=shorts_config.get("codec", video_config.get("codec", "libx264")),
                audio_codec=shorts_config.get("audio_codec", video_config.get("audio_codec", "aac")),
                bitrate=shorts_config.get("bitrate", "6000k"),
                audio_bitrate=video_config.get("audio_bitrate", "192k"),
                preset=video_config.get("preset", "medium"),
                threads=int((config.get("ffmpeg") or {}).get("threads", 0)),
                max_duration_sec=float(shorts_config.get("max_duration_sec", 59)),
                metadata_path=dirs["manifests"] / f"short_{short.slug}.json",
                camera_config=video_config.get("camera") or {},
                audio_config=config.get("audio") or {},
                export_config=video_config.get("export") or {},
                ffmpeg_binary=str(ffmpeg_binary),
            )
            result.update({"title": short.title, "slug": short.slug, "scene_indices": short.scene_indices})
            shorts_results.append(result)
    elif script.shorts:
        LOGGER.info("Generación de Shorts omitida por configuración o argumento")

    final_manifest = {
        "script": str(script_path),
        "title": script.title,
        "slug": script.slug,
        "main_video": main_result,
        "shorts": shorts_results,
        "assets_manifest": str(dirs["manifests"] / "generation_assets.json"),
        "progress_state": str(dirs["manifests"] / "generation_state.json"),
    }
    write_json(dirs["project"] / "pipeline_manifest.json", final_manifest)
    progress.finish("completed")
    LOGGER.info("Pipeline completado: %s", main_output)
    return final_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline local de videos documentales en español")
    parser.add_argument("script", help="Ruta al guion JSON/YAML")
    parser.add_argument("--config", default="config/pipeline.yaml", help="Configuración principal")
    parser.add_argument("--voices-config", default="config/voices.yaml", help="Configuración de voces")
    parser.add_argument("--maps-config", default="config/maps.yaml", help="Configuración de mapas")
    parser.add_argument("--output-root", help="Sobrescribe la raíz de salida del proyecto")
    parser.add_argument("--shorts-output-dir", help="Sobrescribe la carpeta de salida de Shorts")
    parser.add_argument("--dry-run", action="store_true", help="Valida el guion y escribe el plan sin generar")
    parser.add_argument("--skip-maps", action="store_true", help="No regenerar mapas")
    parser.add_argument("--skip-images", action="store_true", help="No regenerar imágenes")
    parser.add_argument("--skip-audio", action="store_true", help="No regenerar audios")
    parser.add_argument("--assemble-only", action="store_true", help="Usa assets existentes y solo ensambla")
    parser.add_argument("--skip-shorts", action="store_true", help="No generar Shorts")
    parser.add_argument("--force-maps", action="store_true", help="Regenerar mapas aunque existan")
    parser.add_argument("--force-images", action="store_true", help="Regenerar imágenes aunque existan")
    parser.add_argument("--force-audio", action="store_true", help="Regenerar audios aunque existan")
    parser.add_argument("--no-service-check", action="store_true", help="No comprobar servicios antes de generar")
    parser.add_argument("--verbose", action="store_true", help="Log detallado")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.assemble_only:
        args.skip_maps = True
        args.skip_images = True
        args.skip_audio = True
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    try:
        result = run_pipeline(args)
    except Exception as exc:
        LOGGER.error("Pipeline falló: %s", exc)
        if args.verbose:
            LOGGER.exception("Detalle")
        return 1
    if not args.dry_run:
        print(json.dumps({
            "main_video": result["main_video"]["output_path"],
            "shorts": [item["output_path"] for item in result.get("shorts", [])],
            "manifest": str(Path(result["main_video"]["output_path"]).parent / "pipeline_manifest.json"),
        }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
