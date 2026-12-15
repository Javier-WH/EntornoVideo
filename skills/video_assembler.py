from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageFilter, ImageOps

try:
    from moviepy import AudioFileClip, ImageClip, concatenate_videoclips
except ImportError:  # moviepy 1.x
    from moviepy.editor import AudioFileClip, ImageClip, concatenate_videoclips


class VideoAssemblyError(RuntimeError):
    pass


def _get(scene: Any, name: str, default: Any = None) -> Any:
    if isinstance(scene, dict):
        return scene.get(name, default)
    return getattr(scene, name, default)


def _with_duration(clip, duration: float):
    if hasattr(clip, "with_duration"):
        return clip.with_duration(duration)
    return clip.set_duration(duration)


def _with_audio(clip, audio):
    if hasattr(clip, "with_audio"):
        return clip.with_audio(audio)
    return clip.set_audio(audio)


def _subclip(clip, start: float, end: float):
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start, end)
    return clip.subclip(start, end)


def prepare_frame(
    image_path: str | Path,
    output_path: str | Path,
    resolution: tuple[int, int] | list[int],
    *,
    fit: str = "cover",
    focus: tuple[float, float] = (0.5, 0.5),
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = int(resolution[0]), int(resolution[1])
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        mode = "cover" if fit in {"smart_center_crop", "center_crop", "crop"} else fit
        if mode == "cover":
            frame = ImageOps.fit(image, (width, height), method=resampling, centering=focus)
        elif mode in {"contain", "pad"}:
            frame = ImageOps.pad(image, (width, height), method=resampling, color=(0, 0, 0), centering=focus)
        elif mode == "blur_pad":
            frame = ImageOps.fit(image, (width, height), method=resampling, centering=focus).filter(ImageFilter.GaussianBlur(32))
            foreground = ImageOps.contain(image, (width, height), method=resampling)
            x = int((width - foreground.width) * focus[0])
            y = int((height - foreground.height) * focus[1])
            frame.paste(foreground, (x, y))
        else:
            raise VideoAssemblyError(f"Estrategia de encuadre no soportada: {fit}")
        frame.save(output_path, format="PNG")
    return output_path


def assemble_video(
    scenes: Iterable[Any],
    output_path: str | Path,
    *,
    resolution: tuple[int, int] | list[int],
    fps: int,
    temp_dir: str | Path,
    fit: str = "cover",
    codec: str = "libx264",
    audio_codec: str = "aac",
    bitrate: str = "8000k",
    audio_bitrate: str = "192k",
    preset: str = "medium",
    threads: int = 0,
    max_duration_sec: float | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    scenes = list(scenes)
    if not scenes:
        raise VideoAssemblyError("No hay escenas para ensamblar")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    audio_clips = []
    final = None
    scene_manifest = []
    try:
        for position, scene in enumerate(scenes, start=1):
            image_path = _get(scene, "image_path")
            audio_path = _get(scene, "audio_path")
            duration_hint = _get(scene, "duration_hint")
            scene_id = str(_get(scene, "id", f"escena_{position:02d}"))
            focus = _get(scene, "focus", (0.5, 0.5)) or (0.5, 0.5)
            if not image_path or not Path(image_path).exists():
                raise VideoAssemblyError(f"La escena {scene_id} no tiene imagen/mapa válido: {image_path}")

            duration = float(duration_hint or 0)
            audio = None
            if audio_path:
                if not Path(audio_path).exists():
                    raise VideoAssemblyError(f"La escena {scene_id} no tiene audio válido: {audio_path}")
                audio = AudioFileClip(str(audio_path))
                audio_clips.append(audio)
                duration = float(audio.duration)
            if duration <= 0:
                raise VideoAssemblyError(f"La escena {scene_id} no tiene duración de audio ni duration_hint")

            frame_path = temp_dir / f"{position:02d}_{scene_id}_{resolution[0]}x{resolution[1]}.png"
            prepare_frame(image_path, frame_path, resolution, fit=fit, focus=focus)
            clip = ImageClip(str(frame_path))
            clip = _with_duration(clip, duration)
            if audio is not None:
                clip = _with_audio(clip, audio)
            clips.append(clip)
            scene_manifest.append({
                "id": scene_id,
                "image_path": str(image_path),
                "audio_path": str(audio_path) if audio_path else None,
                "duration_sec": duration,
                "frame_path": str(frame_path),
            })

        final = concatenate_videoclips(clips, method="compose")
        total_duration = float(final.duration)
        trimmed = False
        if max_duration_sec and total_duration > max_duration_sec:
            trimmed_final = _subclip(final, 0, float(max_duration_sec))
            final.close()
            final = trimmed_final
            total_duration = float(max_duration_sec)
            trimmed = True

        write_kwargs = {
            "fps": int(fps),
            "codec": codec,
            "audio_codec": audio_codec,
            "bitrate": bitrate,
            "audio_bitrate": audio_bitrate,
            "preset": preset,
        }
        if threads and int(threads) > 0:
            write_kwargs["threads"] = int(threads)
        final.write_videofile(str(output_path), **write_kwargs)

        result = {
            "output_path": str(output_path),
            "duration_sec": total_duration,
            "fps": int(fps),
            "resolution": [int(resolution[0]), int(resolution[1])],
            "scenes": scene_manifest,
            "trimmed": trimmed,
        }
        if metadata_path:
            metadata_path = Path(metadata_path)
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        if final is not None:
            try:
                final.close()
            except Exception:
                pass
        for clip in clips:
            try:
                clip.close()
            except Exception:
                pass
        for audio in audio_clips:
            try:
                audio.close()
            except Exception:
                pass


def build_scene_asset(scene: Any, image_path: str | Path, audio_path: str | Path | None) -> dict[str, Any]:
    return {
        "index": int(_get(scene, "index", 0)),
        "id": str(_get(scene, "id", "escena")),
        "image_path": str(image_path),
        "audio_path": str(audio_path) if audio_path else None,
        "duration_hint": _get(scene, "duration_hint"),
        "focus": _get(scene, "focus", (0.5, 0.5)),
    }
