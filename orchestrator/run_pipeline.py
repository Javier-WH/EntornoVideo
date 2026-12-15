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

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.gpu_lock import exclusive_gpu_lock
from orchestrator.script_loader import DocumentaryScript, Scene, load_script
from skills.images_skill import ComfyUIClient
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


def generate_maps(script: DocumentaryScript, dirs: dict[str, Path], maps_config: dict[str, Any], force: bool = False) -> dict[int, Path]:
    generated: dict[int, Path] = {}
    for scene in script.scenes:
        if scene.type != "map":
            continue
        output = dirs["maps"] / f"{scene.index:02d}_{scene.id}.png"
        if output.exists() and not force:
            LOGGER.info("Mapa reutilizado escena %s: %s", scene.index, output)
        else:
            LOGGER.info("Generando mapa escena %s: %s", scene.index, output)
            result = generate_map(scene.map_spec or {}, output, maps_config)
            LOGGER.info("Mapa escena %s generado con %s", scene.index, result.renderer)
        generated[scene.index] = output
    return generated


def generate_images(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    config: dict[str, Any],
    script_path: Path,
    force: bool = False,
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
    for scene in script.scenes:
        if scene.type != "image":
            continue
        external = _external_image_path(scene, script_path)
        if external:
            if not external.exists():
                raise FileNotFoundError(f"La imagen externa de la escena {scene.index} no existe: {external}")
            outputs[scene.index] = external
            continue
        output = dirs["images"] / f"{scene.index:02d}_{scene.id}.png"
        seed = scene.seed if scene.seed is not None else 100000 + scene.index
        prefix = f"{script.slug}_{scene.index:02d}_{scene.id}"
        LOGGER.info("Generando imagen escena %s de forma síncrona: %s", scene.index, output)
        scene_style = scene.visual_style or {}
        client.generate_image(
            prompt_text=scene.visual_prompt,
            output_path=output,
            negative_prompt=scene.negative_prompt or image_config.get("negative_prompt", ""),
            width=int(scene_style.get("width", image_config.get("width", 1344))),
            height=int(scene_style.get("height", image_config.get("height", 768))),
            steps=int(scene_style.get("steps", image_config.get("steps", 20))),
            cfg=float(scene_style.get("cfg", image_config.get("cfg", 3.8))),
            sampler=image_config.get("sampler", "euler"),
            scheduler_internal=image_config.get("scheduler_internal", "simple"),
            seed=seed,
            model=image_config.get("model", "qwen_image_2.1_int8_convrot.safetensors"),
            clip=image_config.get("clip", "qwen3vl_8b_w4a8.safetensors"),
            vae=image_config.get("vae", "qwen_image_2.1_vae_bf16.safetensors"),
            filename_prefix=prefix,
            overwrite=force,
        )
        outputs[scene.index] = output
    if outputs and comfy_config.get("free_after_images", True):
        client.free_memory(unload_models=True, free_memory=True)
        LOGGER.info("Solicitada liberación de modelos/caché de ComfyUI antes de la fase TTS")
    return outputs


def generate_audios(
    script: DocumentaryScript,
    dirs: dict[str, Path],
    config: dict[str, Any],
    voices_config: dict[str, Any],
    force: bool = False,
) -> dict[int, tuple[Path, float]]:
    tts_config = config.get("tts") or {}
    client = QwenTTSClient(
        endpoint=tts_config.get("endpoint", "http://127.0.0.1:8880"),
        synthesize_path=tts_config.get("synthesize_path", "/synthesize"),
        timeout_sec=float(tts_config.get("timeout_sec", 600)),
    )
    outputs: dict[int, tuple[Path, float]] = {}
    voices = voices_config.get("voices") or {}
    for scene in script.scenes:
        output = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        voice = (scene.voice or tts_config.get("default_voice") or voices_config.get("default_voice") or "eric").lower()
        voice_profile = voices.get(voice) or {}
        instruct = scene.instruct or voice_profile.get("instruct") or voices_config.get("default_instruct") or ""
        language = scene.language or script.language or tts_config.get("default_language") or voices_config.get("default_language") or "spanish"
        LOGGER.info("Generando audio escena %s con voz %s de forma síncrona", scene.index, voice)
        result = client.synthesize(
            text=scene.narration,
            output_path=output,
            speaker=voice,
            language=language,
            instruct=instruct,
            overwrite=force,
        )
        outputs[scene.index] = (result.path, result.duration_sec)
    return outputs


def prepare_sfx_assets(script: DocumentaryScript, dirs: dict[str, Path]) -> dict[int, list[dict[str, Any]]]:
    prepared: dict[int, list[dict[str, Any]]] = {}
    for scene in script.scenes:
        events = prepare_scene_sfx(scene, dirs["sfx"]) if scene.sfx_enabled else []
        scene.sfx = events
        prepared[scene.index] = events
        if events:
            LOGGER.info("SFX preparados para escena %s: %s", scene.index, len(events))
    return prepared


def expected_assets(script: DocumentaryScript, dirs: dict[str, Path], script_path: Path) -> dict[int, dict[str, Any]]:
    assets: dict[int, dict[str, Any]] = {}
    for scene in script.scenes:
        image_path = dirs["maps"] / f"{scene.index:02d}_{scene.id}.png" if scene.type == "map" else dirs["images"] / f"{scene.index:02d}_{scene.id}.png"
        external = _external_image_path(scene, script_path)
        if scene.type == "image" and external:
            image_path = external
        audio_path = dirs["audio"] / f"{scene.index:02d}_{scene.id}.wav"
        assets[scene.index] = build_scene_asset(scene, image_path, audio_path)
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


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    config = load_yaml(args.config)
    voices_config = load_yaml(args.voices_config)
    maps_config = load_yaml(args.maps_config)
    script_path = Path(args.script).resolve()
    script = load_script(script_path)
    dirs = _output_dirs(config, script, script_path, output_root_override=args.output_root)
    configure_ffmpeg(config)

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

    need_comfy = not args.skip_images and any(scene.type == "image" and not scene.image_path for scene in script.scenes)
    need_tts = not args.skip_audio
    if not args.no_service_check:
        check_services(config, need_comfy=need_comfy, need_tts=need_tts)

    image_outputs: dict[int, Path] = {}
    audio_outputs: dict[int, tuple[Path, float]] = {}
    if not args.skip_maps:
        image_outputs.update(generate_maps(script, dirs, maps_config, force=args.force_maps))

    lock_file = resolve_path((config.get("gpu") or {}).get("lock_file", "temp/gpu.lock"))
    lock_timeout = float((config.get("gpu") or {}).get("acquire_timeout_sec", 0))
    LOGGER.info("Adquiriendo lock exclusivo de GPU para imágenes y audios: %s", lock_file)
    with exclusive_gpu_lock(lock_file, timeout_sec=lock_timeout):
        if not args.skip_images:
            image_outputs.update(generate_images(script, dirs, config, script_path, force=args.force_images))
        if not args.skip_audio:
            audio_outputs = generate_audios(script, dirs, config, voices_config, force=args.force_audio)
    LOGGER.info("Lock exclusivo de GPU liberado")

    sfx_outputs = prepare_sfx_assets(script, dirs)
    assets = expected_assets(script, dirs, script_path)
    generation_manifest = {
        "script": str(script_path),
        "title": script.title,
        "slug": script.slug,
        "scenes": assets,
        "generated_images": {str(k): str(v) for k, v in image_outputs.items()},
        "generated_audio": {str(k): {"path": str(v[0]), "duration_sec": v[1]} for k, v in audio_outputs.items()},
        "generated_sfx": {str(k): v for k, v in sfx_outputs.items() if v},
    }
    write_json(dirs["manifests"] / "generation_assets.json", generation_manifest)

    missing = []
    for scene in script.scenes:
        asset = assets[scene.index]
        if not Path(asset["image_path"]).exists():
            missing.append(f"imagen escena {scene.index}: {asset['image_path']}")
        if not Path(asset["audio_path"]).exists():
            missing.append(f"audio escena {scene.index}: {asset['audio_path']}")
    if missing:
        raise FileNotFoundError("Faltan assets para ensamblar:\n" + "\n".join(missing))

    video_config = config.get("video") or {}
    main_output = dirs["project"] / str(video_config.get("output_name", "video_final.mp4"))
    main_assets = [assets[scene.index] for scene in script.scenes]
    main_resolution = script.resolution or video_config.get("resolution", [1920, 1080])
    main_fps = int(script.fps or video_config.get("fps", 24))
    LOGGER.info("Ensamblando video principal en %s", main_output)
    main_result = assemble_video(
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
            result = assemble_video(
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
    }
    write_json(dirs["project"] / "pipeline_manifest.json", final_manifest)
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
