from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    from moviepy import AudioFileClip, CompositeAudioClip, ImageClip, VideoClip, concatenate_videoclips
except ImportError:  # moviepy 1.x
    from moviepy.editor import AudioFileClip, CompositeAudioClip, ImageClip, VideoClip, concatenate_videoclips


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


def _with_volume(clip, volume: float):
    if hasattr(clip, "with_volume_scaled"):
        return clip.with_volume_scaled(volume)
    return clip.volumex(volume)


def _subclip(clip, start: float, end: float):
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start, end)
    return clip.subclip(start, end)


def _crossfadein(clip, duration: float):
    try:
        from moviepy import vfx

        return clip.with_effects([vfx.CrossFadeIn(duration)])
    except Exception:
        if hasattr(clip, "crossfadein"):
            return clip.crossfadein(duration)
    return clip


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
        mode = "cover" if fit in {"smart_center_crop", "smart_center_pan", "center_crop", "crop"} else fit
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


def _clamp(value: float, minimum: float, maximum: float) -> float:
    if maximum < minimum:
        return minimum
    return min(max(value, minimum), maximum)


def _ease(progress: float, mode: str) -> float:
    p = min(max(progress, 0.0), 1.0)
    mode = (mode or "linear").lower()
    if mode == "ease_in_out":
        return p * p * (3.0 - 2.0 * p)
    if mode == "ease_in":
        return p * p
    if mode == "ease_out":
        return 1.0 - (1.0 - p) ** 2
    return p


def _camera_pan(camera: dict[str, Any] | None, fit: str) -> dict[str, Any] | None:
    camera = dict(camera or {})
    pan = camera.get("pan") if isinstance(camera.get("pan"), dict) else {}
    if not pan and fit == "smart_center_pan":
        pan = {"mode": "slow_pan_right", "zoom_start": 1.02, "zoom_end": 1.10, "ease": "ease_in_out"}
    if not pan:
        return None
    zoom_start = max(1.0, float(pan.get("zoom_start", 1.0) or 1.0))
    zoom_end = max(1.0, float(pan.get("zoom_end", zoom_start) or zoom_start))
    mode = str(pan.get("mode") or "").lower()
    if not mode:
        if zoom_end > zoom_start:
            mode = "slow_zoom_in"
        elif zoom_end < zoom_start:
            mode = "slow_zoom_out"
    if not mode and abs(zoom_end - zoom_start) < 0.001:
        return None
    return {
        "mode": mode or "slow_zoom_in",
        "zoom_start": zoom_start,
        "zoom_end": zoom_end,
        "ease": str(pan.get("ease") or "linear"),
    }


def animated_image_clip(
    image_path: str | Path,
    *,
    resolution: tuple[int, int] | list[int],
    duration: float,
    focus: tuple[float, float],
    camera: dict[str, Any] | None,
    fit: str,
):
    pan = _camera_pan(camera, fit)
    if pan is None or fit in {"contain", "pad", "blur_pad"}:
        return None
    width, height = int(resolution[0]), int(resolution[1])
    resampling = getattr(Image, "Resampling", Image).BICUBIC
    with Image.open(image_path) as source:
        source_array = np.asarray(source.convert("RGB")).copy()
    source_height, source_width = source_array.shape[:2]
    output_aspect = width / float(height)
    if source_width / float(source_height) >= output_aspect:
        base_crop_height = float(source_height)
        base_crop_width = base_crop_height * output_aspect
    else:
        base_crop_width = float(source_width)
        base_crop_height = base_crop_width / output_aspect

    def make_frame(t: float):
        linear_progress = min(max(t / max(duration, 0.001), 0.0), 1.0)
        progress = _ease(linear_progress, pan["ease"])
        zoom = pan["zoom_start"] + (pan["zoom_end"] - pan["zoom_start"]) * progress
        crop_width = max(8, min(source_width, int(round(base_crop_width / max(zoom, 1.0)))))
        crop_height = max(8, min(source_height, int(round(base_crop_height / max(zoom, 1.0)))))

        min_cx = crop_width / 2.0
        max_cx = source_width - crop_width / 2.0
        min_cy = crop_height / 2.0
        max_cy = source_height - crop_height / 2.0
        focus_cx = _clamp(float(focus[0]) * source_width, min_cx, max_cx)
        focus_cy = _clamp(float(focus[1]) * source_height, min_cy, max_cy)

        mode = pan["mode"]
        cx = focus_cx
        horizontal_room = max(0.0, max_cx - min_cx)
        travel = horizontal_room * 0.65
        if "pan_right" in mode:
            start = _clamp(focus_cx - travel / 2.0, min_cx, max_cx)
            end = _clamp(focus_cx + travel / 2.0, min_cx, max_cx)
            cx = start + (end - start) * progress
        elif "pan_left" in mode:
            start = _clamp(focus_cx + travel / 2.0, min_cx, max_cx)
            end = _clamp(focus_cx - travel / 2.0, min_cx, max_cx)
            cx = start + (end - start) * progress

        x0 = int(round(_clamp(cx - crop_width / 2.0, 0.0, max(0.0, source_width - crop_width))))
        y0 = int(round(_clamp(focus_cy - crop_height / 2.0, 0.0, max(0.0, source_height - crop_height))))
        crop = source_array[y0:y0 + crop_height, x0:x0 + crop_width]
        if crop.size == 0:
            crop = source_array
        frame = Image.fromarray(crop).resize((width, height), resampling)
        return np.asarray(frame).copy()

    return VideoClip(frame_function=make_frame, duration=float(duration))


def _scene_transition(scenes: list[Any], explicit: str | None, explicit_duration: float | None) -> tuple[str | None, float]:
    if explicit:
        for scene in scenes:
            camera = _get(scene, "camera", {}) or {}
            duration = camera.get("transition_duration_sec", explicit_duration or 0.0)
            return explicit, float(duration or 0.0)
        return explicit, float(explicit_duration or 0.0)
    for scene in scenes:
        camera = _get(scene, "camera", {}) or {}
        if camera.get("transition"):
            return str(camera.get("transition")), float(camera.get("transition_duration_sec", 0.0) or 0.0)
    return None, 0.0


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
    transition: str | None = None,
    transition_duration_sec: float | None = None,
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
            pause_after = float(_get(scene, "pause_after_sec", 0.0) or 0.0)
            camera = _get(scene, "camera", {}) or {}
            sfx_events = _get(scene, "sfx", []) or []
            scene_id = str(_get(scene, "id", f"escena_{position:02d}"))
            focus = _get(scene, "focus", (0.5, 0.5)) or (0.5, 0.5)
            if not image_path or not Path(image_path).exists():
                raise VideoAssemblyError(f"La escena {scene_id} no tiene imagen/mapa válido: {image_path}")

            duration = float(duration_hint or 0)
            narration = None
            if audio_path:
                if not Path(audio_path).exists():
                    raise VideoAssemblyError(f"La escena {scene_id} no tiene audio válido: {audio_path}")
                narration = AudioFileClip(str(audio_path))
                audio_clips.append(narration)
                duration = max(duration, float(narration.duration) + pause_after)
            if duration <= 0:
                raise VideoAssemblyError(f"La escena {scene_id} no tiene duración de audio ni duration_hint")

            frame_path = temp_dir / f"{position:02d}_{scene_id}_{resolution[0]}x{resolution[1]}.png"
            prepare_frame(image_path, frame_path, resolution, fit=fit, focus=focus)
            clip = animated_image_clip(
                image_path,
                resolution=resolution,
                duration=duration,
                focus=focus,
                camera=camera,
                fit=fit,
            )
            if clip is None:
                clip = ImageClip(str(frame_path))
                clip = _with_duration(clip, duration)

            if narration is not None:
                audio_parts = [narration]
                for sfx_event in sfx_events:
                    if not sfx_event.get("enabled", True):
                        continue
                    sfx_path = sfx_event.get("path")
                    if not sfx_path or not Path(sfx_path).exists():
                        raise VideoAssemblyError(f"La escena {scene_id} referencia un sfx inexistente: {sfx_path}")
                    at_sec = max(0.0, float(sfx_event.get("at_sec", 0.0) or 0.0))
                    available = duration - at_sec
                    if available <= 0.03:
                        continue
                    sfx_audio = AudioFileClip(str(sfx_path))
                    if float(sfx_audio.duration) > available:
                        sfx_audio = _subclip(sfx_audio, 0, available)
                    sfx_audio = sfx_audio.with_start(at_sec)
                    sfx_audio = _with_volume(sfx_audio, max(0.0, float(sfx_event.get("volume", 0.18) or 0.0)))
                    audio_clips.append(sfx_audio)
                    audio_parts.append(sfx_audio)
                scene_audio = audio_parts[0] if len(audio_parts) == 1 else CompositeAudioClip(audio_parts)
                scene_audio = _with_duration(scene_audio, duration)
                audio_clips.append(scene_audio)
                clip = _with_audio(clip, scene_audio)
            clips.append(clip)
            scene_manifest.append({
                "id": scene_id,
                "image_path": str(image_path),
                "audio_path": str(audio_path) if audio_path else None,
                "duration_sec": duration,
                "pause_after_sec": pause_after,
                "frame_path": str(frame_path),
                "camera": camera,
                "sfx": sfx_events,
            })

        transition_name, fade_duration = _scene_transition(scenes, transition, transition_duration_sec)
        use_crossfade = transition_name in {"crossfade", "cross_fade", "cross-fade"} and len(clips) > 1 and fade_duration > 0
        if use_crossfade:
            fade_duration = min(fade_duration, min(float(clip.duration) for clip in clips) / 2.0)
        if use_crossfade and fade_duration > 0.03:
            transition_clips = [clips[0]] + [_crossfadein(clip, fade_duration) for clip in clips[1:]]
            final = concatenate_videoclips(transition_clips, method="compose", padding=-fade_duration, bg_color=(0, 0, 0))
        else:
            final = concatenate_videoclips(clips, method="chain")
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
            "transition": transition_name if use_crossfade else None,
            "transition_duration_sec": fade_duration if use_crossfade else 0.0,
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
        "pause_after_sec": _get(scene, "pause_after_sec", 0.0),
        "focus": _get(scene, "focus", (0.5, 0.5)),
        "camera": _get(scene, "camera", {}) or {},
        "sfx": _get(scene, "sfx", []) or [],
    }
