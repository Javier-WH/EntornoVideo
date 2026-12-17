from __future__ import annotations

import json
import logging
import subprocess
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
except ImportError:
    cv2 = None

from skills.audio_utils import measure_wav_levels, normalization_gain_db

try:
    from moviepy import AudioFileClip, CompositeAudioClip, ImageClip, VideoClip, concatenate_videoclips
except ImportError:  # moviepy 1.x
    from moviepy.editor import AudioFileClip, CompositeAudioClip, ImageClip, VideoClip, concatenate_videoclips


LOGGER = logging.getLogger(__name__)
_NVENC_AVAILABILITY: dict[str, bool] = {}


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


def _with_start(clip, start: float):
    if hasattr(clip, "with_start"):
        return clip.with_start(start)
    return clip.set_start(start)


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
        mode = "cover" if fit in {"smart_center_crop", "smart_center_pan", "smart_center_25d", "center_crop", "crop"} else fit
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


def _affine_resampling(name: str):
    resampling = getattr(Image, "Resampling", Image)
    value = str(name or "bicubic").lower()
    if value == "lanczos":
        return resampling.LANCZOS
    if value == "bicubic":
        return resampling.BICUBIC
    if value == "bilinear":
        return resampling.BILINEAR
    if value == "nearest":
        return resampling.NEAREST
    raise VideoAssemblyError(f"Resampling de cámara no soportado: {name}")


def _cv_interpolation(name: str):
    value = str(name or "bicubic").lower()
    if value == "lanczos":
        return cv2.INTER_LANCZOS4
    if value == "bicubic":
        return cv2.INTER_CUBIC
    if value == "bilinear":
        return cv2.INTER_LINEAR
    if value == "nearest":
        return cv2.INTER_NEAREST
    raise VideoAssemblyError(f"Resampling de cámara no soportado: {name}")


def animated_image_clip(
    image_path: str | Path,
    *,
    resolution: tuple[int, int] | list[int],
    duration: float,
    focus: tuple[float, float],
    camera: dict[str, Any] | None,
    fit: str,
    camera_config: dict[str, Any] | None = None,
):
    pan = _camera_pan(camera, fit)
    if pan is None or fit in {"contain", "pad", "blur_pad"}:
        return None
    camera_config = dict(camera_config or {})
    width, height = int(resolution[0]), int(resolution[1])
    supersample_factor = _clamp(
        float(camera_config.get("supersample_factor", camera_config.get("render_scale", 2.0)) or 1.0),
        1.0,
        4.0,
    )
    render_width = max(width, int(round(width * supersample_factor)))
    render_height = max(height, int(round(height * supersample_factor)))
    resampling_name = str(camera_config.get("resampling", "bicubic"))
    affine_resampling = _affine_resampling(resampling_name)
    final_resampling = affine_resampling
    crop_margin = _clamp(float(camera_config.get("crop_margin", 0.04) or 0.0), 0.0, 0.45)
    pan_travel = _clamp(float(camera_config.get("pan_travel", 0.65) or 0.0), 0.0, 1.0)
    zoom_interpolation = str(camera_config.get("zoom_interpolation", "exponential") or "exponential").lower()
    backend = str(camera_config.get("backend", "auto") or "auto").lower()
    use_opencv = backend in {"auto", "opencv", "cv2"} and cv2 is not None
    if backend in {"opencv", "cv2"} and cv2 is None:
        raise VideoAssemblyError("backend=opencv requiere opencv-python-headless")
    cv_interpolation = _cv_interpolation(resampling_name) if use_opencv else None

    with Image.open(image_path) as source:
        source_image = source.convert("RGB").copy()
    source_array = np.asarray(source_image) if use_opencv else None
    source_width, source_height = source_image.size
    output_aspect = width / float(height)
    if source_width / float(source_height) >= output_aspect:
        base_crop_height = float(source_height)
        base_crop_width = base_crop_height * output_aspect
    else:
        base_crop_width = float(source_width)
        base_crop_height = base_crop_width / output_aspect

    viewport_scale = max(render_width / base_crop_width, render_height / base_crop_height)
    supersampled_width = max(1, int(round(source_width * viewport_scale)))
    supersampled_height = max(1, int(round(source_height * viewport_scale)))
    supersample_x = supersampled_width / float(source_width)
    supersample_y = supersampled_height / float(source_height)
    if use_opencv:
        camera_array = cv2.resize(
            source_array,
            (supersampled_width, supersampled_height),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        resampling = getattr(Image, "Resampling", Image)
        camera_image = source_image.resize((supersampled_width, supersampled_height), resample=resampling.LANCZOS)

    zoom_start = float(pan["zoom_start"])
    zoom_end = float(pan["zoom_end"])
    constraint_zoom = max(1.0, min(zoom_start, zoom_end))
    constraint_crop_width = min(float(source_width), base_crop_width / constraint_zoom)
    constraint_crop_height = min(float(source_height), base_crop_height / constraint_zoom)
    slack_x = max(0.0, source_width - constraint_crop_width)
    slack_y = max(0.0, source_height - constraint_crop_height)
    margin_x = slack_x * crop_margin
    margin_y = slack_y * crop_margin
    min_cx = constraint_crop_width / 2.0 + margin_x
    max_cx = source_width - constraint_crop_width / 2.0 - margin_x
    min_cy = constraint_crop_height / 2.0 + margin_y
    max_cy = source_height - constraint_crop_height / 2.0 - margin_y
    if max_cx < min_cx:
        min_cx = max_cx = source_width / 2.0
    if max_cy < min_cy:
        min_cy = max_cy = source_height / 2.0
    focus_cx = _clamp(float(focus[0]) * source_width, min_cx, max_cx)
    focus_cy = _clamp(float(focus[1]) * source_height, min_cy, max_cy)

    horizontal_room = max(0.0, max_cx - min_cx)
    travel = horizontal_room * pan_travel
    pan_start_cx = focus_cx
    pan_end_cx = focus_cx
    mode = pan["mode"]
    if "pan_right" in mode:
        pan_start_cx = _clamp(focus_cx - travel / 2.0, min_cx, max_cx)
        pan_end_cx = _clamp(focus_cx + travel / 2.0, min_cx, max_cx)
    elif "pan_left" in mode:
        pan_start_cx = _clamp(focus_cx + travel / 2.0, min_cx, max_cx)
        pan_end_cx = _clamp(focus_cx - travel / 2.0, min_cx, max_cx)

    def make_frame(t: float):
        linear_progress = min(max(t / max(duration, 0.001), 0.0), 1.0)
        progress = _ease(linear_progress, pan["ease"])
        if zoom_interpolation.startswith("exp") and zoom_start > 0 and zoom_end > 0:
            zoom = zoom_start * ((zoom_end / zoom_start) ** progress)
        else:
            zoom = zoom_start + (zoom_end - zoom_start) * progress
        crop_width = max(8.0, min(float(source_width), base_crop_width / max(zoom, 1.0)))
        crop_height = max(8.0, min(float(source_height), base_crop_height / max(zoom, 1.0)))
        cx = pan_start_cx + (pan_end_cx - pan_start_cx) * progress

        max_x0 = max(0.0, source_width - crop_width)
        max_y0 = max(0.0, source_height - crop_height)
        x0 = _clamp(cx - crop_width / 2.0, 0.0, max_x0)
        y0 = _clamp(focus_cy - crop_height / 2.0, 0.0, max_y0)
        crop_width_ss = crop_width * supersample_x
        crop_height_ss = crop_height * supersample_y
        x0_ss = x0 * supersample_x
        y0_ss = y0 * supersample_y
        if use_opencv:
            matrix = np.array(
                [
                    [crop_width_ss / float(render_width), 0.0, x0_ss],
                    [0.0, crop_height_ss / float(render_height), y0_ss],
                ],
                dtype=np.float64,
            )
            frame_array = cv2.warpAffine(
                camera_array,
                matrix,
                (render_width, render_height),
                flags=cv_interpolation | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if render_width != width or render_height != height:
                frame_array = cv2.resize(frame_array, (width, height), interpolation=cv_interpolation)
            return frame_array

        coefficients = (
            crop_width_ss / float(render_width),
            0.0,
            x0_ss,
            0.0,
            crop_height_ss / float(render_height),
            y0_ss,
        )
        frame = camera_image.transform(
            (render_width, render_height),
            Image.AFFINE,
            coefficients,
            resample=affine_resampling,
        )
        if render_width != width or render_height != height:
            frame = frame.resize((width, height), final_resampling)
        return np.asarray(frame).copy()

    return VideoClip(frame_function=make_frame, duration=float(duration))


def _layered_axis_position(value: Any, frame_len: int, overlay_len: int, margin_fraction: float) -> float:
    available = float(frame_len - overlay_len)
    margin = float(frame_len) * margin_fraction
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        return available * numeric if abs(numeric) <= 1.0 else numeric
    text = str(value or "center").strip().lower()
    if text in {"left", "top", "start"}:
        return margin
    if text in {"right", "end"}:
        return float(frame_len) - float(overlay_len) - margin
    if text == "bottom":
        return float(frame_len) - float(overlay_len) - margin
    if text == "left_center":
        return float(frame_len) * 0.30 - float(overlay_len) / 2.0
    if text == "right_center":
        return float(frame_len) * 0.70 - float(overlay_len) / 2.0
    if text == "top_center":
        return margin
    return available / 2.0


def _load_overlay_rgba(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA")).copy()


def _resize_overlay_rgba(instance: dict[str, Any], width: int, height: int) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    key = (width, height)
    cache = instance.setdefault("resize_cache", {})
    if key in cache:
        return cache[key]
    source = instance["rgba"]
    if cv2 is not None:
        interpolation = cv2.INTER_AREA if width < source.shape[1] or height < source.shape[0] else cv2.INTER_CUBIC
        resized = cv2.resize(source, (width, height), interpolation=interpolation)
    else:
        image = Image.fromarray(source, mode="RGBA")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        resized = np.asarray(image.resize((width, height), resample=resampling)).copy()
    if len(cache) > 80:
        cache.clear()
    cache[key] = resized
    return resized


def _shift_overlay_subpixel(overlay: np.ndarray, fraction_x: float, fraction_y: float) -> np.ndarray:
    height, width = overlay.shape[:2]
    out_width = width + 1
    out_height = height + 1
    if cv2 is not None:
        matrix = np.array([[1.0, 0.0, -float(fraction_x)], [0.0, 1.0, -float(fraction_y)]], dtype=np.float32)
        return cv2.warpAffine(
            overlay,
            matrix,
            (out_width, out_height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
    image = Image.fromarray(overlay, mode="RGBA")
    shifted = image.transform(
        (out_width, out_height),
        Image.AFFINE,
        (1.0, 0.0, -float(fraction_x), 0.0, 1.0, -float(fraction_y)),
        resample=getattr(Image, "Resampling", Image).BILINEAR,
    )
    return np.asarray(shifted).copy()


def _alpha_blend_overlay(frame: np.ndarray, overlay: np.ndarray, x: float, y: float, alpha_multiplier: float = 1.0) -> None:
    frame_height, frame_width = frame.shape[:2]
    x_floor = int(np.floor(x))
    y_floor = int(np.floor(y))
    fraction_x = float(x - x_floor)
    fraction_y = float(y - y_floor)
    shifted = _shift_overlay_subpixel(overlay, fraction_x, fraction_y)
    overlay_height, overlay_width = shifted.shape[:2]
    x0 = max(0, x_floor)
    y0 = max(0, y_floor)
    x1 = min(frame_width, x_floor + overlay_width)
    y1 = min(frame_height, y_floor + overlay_height)
    if x1 <= x0 or y1 <= y0:
        return
    ox0 = x0 - x_floor
    oy0 = y0 - y_floor
    overlay_crop = shifted[oy0:oy0 + (y1 - y0), ox0:ox0 + (x1 - x0)]
    alpha = (overlay_crop[:, :, 3].astype(np.float32) / 255.0) * float(alpha_multiplier)
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    color = overlay_crop[:, :, :3].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(region * (1.0 - alpha) + color * alpha, 0.0, 255.0).astype(np.uint8)


def _prepare_layered_overlay_instances(overlays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = [dict(item) for item in overlays or []]
    by_id = {str(item.get("overlay_id")): item for item in prepared}
    for item in prepared:
        target_id = item.get("swap_with")
        exit_at = item.get("exit_at_sec")
        if target_id and exit_at is not None and str(target_id) in by_id:
            target = by_id[str(target_id)]
            target.setdefault("enter_at_sec", float(exit_at))
            target.setdefault("animation", "pop_in")
    instances: list[dict[str, Any]] = []
    for item in prepared:
        path = item.get("path") or item.get("image_path")
        if not path or not Path(path).exists():
            raise VideoAssemblyError(f"Overlay 2.5D inexistente: {path}")
        instance = dict(item)
        instance["rgba"] = _load_overlay_rgba(path)
        instance["resize_cache"] = {}
        instances.append(instance)
    return instances


def composite_layered_clip(
    base_clip,
    overlays: list[dict[str, Any]],
    *,
    resolution: tuple[int, int] | list[int],
    duration: float,
):
    width, height = int(resolution[0]), int(resolution[1])
    instances = _prepare_layered_overlay_instances(overlays)
    epsilon = 1.0 / 240.0

    for instance in instances:
        rgba = instance["rgba"]
        scale = max(0.02, float(instance.get("scale", 0.65) or 0.65))
        target_height = max(2.0, float(height) * scale)
        target_width = target_height * rgba.shape[1] / max(1, rgba.shape[0])
        instance["base_width"] = target_width
        instance["base_height"] = target_height
        position = instance.get("position") or ["center", "bottom"]
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            position = ["center", "bottom"]
        instance["final_x"] = _layered_axis_position(position[0], width, int(round(target_width)), 0.045)
        instance["final_y"] = _layered_axis_position(position[1], height, int(round(target_height)), 0.025)

    def render_instance(frame: np.ndarray, instance: dict[str, Any], t: float) -> None:
        enter_at = max(0.0, float(instance.get("enter_at_sec", 0.0) or 0.0))
        exit_value = instance.get("exit_at_sec")
        exit_at = float(exit_value) if exit_value is not None else float("inf")
        if t < enter_at or t >= exit_at:
            return
        animation = str(instance.get("animation") or "none").lower()
        anim_duration = max(0.0, float(instance.get("anim_duration_sec", 0.55) or 0.0))
        progress = 1.0 if anim_duration <= 0 else _ease((t - enter_at) / anim_duration, "ease_out")
        progress = _clamp(progress, 0.0, 1.0)
        scale_multiplier = 1.0
        alpha_multiplier = 1.0
        offset_x = 0.0
        offset_y = 0.0
        base_width = float(instance["base_width"])
        base_height = float(instance["base_height"])
        if animation == "slide_in_left":
            offset_x = -(1.0 - progress) * (base_width + float(width) * 0.08)
        elif animation == "slide_in_right":
            offset_x = (1.0 - progress) * (base_width + float(width) * 0.08)
        elif animation == "slide_up":
            offset_y = (1.0 - progress) * (base_height + float(height) * 0.08)
        elif animation == "pop_in":
            scale_multiplier = 0.55 + 0.45 * progress
            alpha_multiplier = progress
        render_width = max(2, int(round(base_width * scale_multiplier)))
        render_height = max(2, int(round(base_height * scale_multiplier)))
        overlay = _resize_overlay_rgba(instance, render_width, render_height)
        x = float(instance["final_x"]) + (base_width - render_width) / 2.0 + offset_x
        y = float(instance["final_y"]) + (base_height - render_height) / 2.0 + offset_y
        _alpha_blend_overlay(frame, overlay, x, y, alpha_multiplier)

    def make_frame(t: float):
        local_t = _clamp(float(t), 0.0, max(0.0, float(duration) - epsilon))
        frame = np.asarray(base_clip.get_frame(local_t)).copy()
        for instance in instances:
            render_instance(frame, instance, local_t)
        return frame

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


def _concatenate_with_crossfade(clips: list[Any], fade_duration: float):
    if len(clips) == 1:
        return clips[0]
    starts = [0.0]
    for index in range(1, len(clips)):
        starts.append(starts[-1] + float(clips[index - 1].duration) - fade_duration)
    total_duration = starts[-1] + float(clips[-1].duration)
    epsilon = 1.0 / 240.0

    def frame_at(clip, local_time: float):
        local_time = _clamp(float(local_time), 0.0, max(0.0, float(clip.duration) - epsilon))
        return clip.get_frame(local_time)

    def make_frame(t: float):
        t = _clamp(float(t), 0.0, max(0.0, total_duration - epsilon))
        index = max(0, bisect_right(starts, t) - 1)
        if index > 0:
            previous_end = starts[index - 1] + float(clips[index - 1].duration)
            if t < previous_end:
                alpha = _clamp((t - starts[index]) / max(fade_duration, 0.001), 0.0, 1.0)
                outgoing = np.asarray(frame_at(clips[index - 1], t - starts[index - 1]), dtype=np.float32)
                incoming = np.asarray(frame_at(clips[index], t - starts[index]), dtype=np.float32)
                return ((1.0 - alpha) * outgoing + alpha * incoming).astype(np.uint8)
        return frame_at(clips[index], t - starts[index])

    result = VideoClip(frame_function=make_frame, duration=float(total_duration))
    audio_parts = []
    for clip, start in zip(clips, starts):
        audio = getattr(clip, "audio", None)
        if audio is not None:
            audio_parts.append(_with_start(audio, start))
    if audio_parts:
        result = _with_audio(result, CompositeAudioClip(audio_parts))
    return result


def _nvenc_runtime_available(ffmpeg_binary: str) -> bool:
    binary = str(ffmpeg_binary)
    if binary in _NVENC_AVAILABILITY:
        return _NVENC_AVAILABILITY[binary]
    command = [
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=10",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p4",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        available = result.returncode == 0
        if not available:
            LOGGER.warning("h264_nvenc no superó la prueba de ejecución: %s", result.stderr.strip())
    except Exception as exc:
        LOGGER.warning("No se pudo comprobar h264_nvenc: %s", exc)
        available = False
    _NVENC_AVAILABILITY[binary] = available
    return available


def _write_nvenc_videofile(
    clip,
    output_path: Path,
    *,
    fps: int,
    preset: str,
    cq: int | float,
    audio_codec: str,
    audio_bitrate: str,
    temp_dir: Path,
    ffmpeg_binary: str,
) -> None:
    audio_temp = None
    audio = getattr(clip, "audio", None)
    try:
        if audio is not None:
            audio_temp = temp_dir / f"{output_path.stem}_nvenc_audio.wav"
            audio.write_audiofile(
                str(audio_temp),
                fps=44100,
                nbytes=2,
                codec="pcm_s16le",
                logger=None,
            )

        width, height = [int(value) for value in clip.size]
        ffmpeg_params = [
            "-preset",
            str(preset),
            "-rc",
            "vbr",
            "-cq",
            str(cq),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
        command = [
            str(ffmpeg_binary),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{width}x{height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            f"{float(fps):.2f}",
            "-an",
            "-i",
            "-",
        ]
        if audio_temp is not None:
            command.extend(["-i", str(audio_temp)])
        command.extend(["-map", "0:v:0"])
        if audio_temp is not None:
            command.extend(["-map", "1:a:0"])
        command.extend(["-c:v", "h264_nvenc"])
        command.extend(ffmpeg_params)
        if audio_temp is not None:
            command.extend(["-c:a", audio_codec, "-b:a", audio_bitrate])
        command.append(str(output_path))

        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        write_error = None
        try:
            for _t, frame in clip.iter_frames(logger="bar", with_times=True, fps=fps, dtype="uint8"):
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except Exception as exc:
            write_error = exc
        finally:
            try:
                if process.stdin:
                    process.stdin.close()
            except (BrokenPipeError, OSError):
                pass

        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        returncode = process.wait()
        if write_error is not None or returncode != 0:
            detail = stderr.strip() or str(write_error or f"ffmpeg terminó con código {returncode}")
            raise VideoAssemblyError(f"ffmpeg/h264_nvenc falló: {detail}")
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise VideoAssemblyError("ffmpeg/h264_nvenc terminó sin producir un MP4 válido")
    finally:
        if audio_temp is not None:
            try:
                audio_temp.unlink()
            except OSError:
                pass


def _write_video_with_export_fallback(
    clip,
    output_path: Path,
    *,
    fps: int,
    codec: str,
    fallback_codec: str,
    preset: str,
    cq: int | float,
    audio_codec: str,
    bitrate: str,
    audio_bitrate: str,
    threads: int,
    temp_dir: Path,
    ffmpeg_binary: str | None,
) -> str:
    if not ffmpeg_binary:
        from moviepy.video.io.ffmpeg_writer import FFMPEG_BINARY

        ffmpeg_binary = FFMPEG_BINARY
    used_codec = codec
    if codec == "h264_nvenc":
        nvenc_error = None
        if _nvenc_runtime_available(ffmpeg_binary):
            try:
                _write_nvenc_videofile(
                    clip,
                    output_path,
                    fps=fps,
                    preset=preset,
                    cq=cq,
                    audio_codec=audio_codec,
                    audio_bitrate=audio_bitrate,
                    temp_dir=temp_dir,
                    ffmpeg_binary=ffmpeg_binary,
                )
                return used_codec
            except Exception as exc:
                nvenc_error = exc
                LOGGER.warning("Falló la exportación NVENC; usando %s: %s", fallback_codec, exc)
        else:
            LOGGER.warning("h264_nvenc no está disponible; usando %s", fallback_codec)
        used_codec = fallback_codec
        preset = "medium"
        if nvenc_error is None:
            LOGGER.info("Exportando con codec de fallback %s", fallback_codec)

    write_kwargs = {
        "fps": int(fps),
        "codec": used_codec,
        "audio_codec": audio_codec,
        "bitrate": bitrate,
        "audio_bitrate": audio_bitrate,
        "preset": preset,
    }
    if threads and int(threads) > 0:
        write_kwargs["threads"] = int(threads)
    clip.write_videofile(str(output_path), **write_kwargs)
    return used_codec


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
    camera_config: dict[str, Any] | None = None,
    audio_config: dict[str, Any] | None = None,
    export_config: dict[str, Any] | None = None,
    ffmpeg_binary: str | None = None,
) -> dict[str, Any]:
    scenes = list(scenes)
    if not scenes:
        raise VideoAssemblyError("No hay escenas para ensamblar")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    camera_config = dict(camera_config or {})
    audio_config = dict(audio_config or {})
    narration_config = dict(audio_config.get("narration") or {})
    normalize_narration = bool(narration_config.get("enabled", True))
    sfx_volume_scale = max(0.0, float(audio_config.get("sfx_volume_scale", 1.0) or 0.0))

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
            audio_normalization = None
            if audio_path:
                if not Path(audio_path).exists():
                    raise VideoAssemblyError(f"La escena {scene_id} no tiene audio válido: {audio_path}")
                narration = AudioFileClip(str(audio_path))
                if normalize_narration:
                    levels = measure_wav_levels(audio_path)
                    mono_decode_compensation_db = 0.0
                    if int(levels.get("channels", 1)) == 1:
                        mono_decode_compensation_db = float(narration_config.get("mono_decode_compensation_db", 3.0103))
                    effective_peak_db = levels["peak_db"] - mono_decode_compensation_db
                    effective_rms_db = levels["rms_db"] - mono_decode_compensation_db
                    gain_db = normalization_gain_db(
                        peak_db=effective_peak_db,
                        rms_db=effective_rms_db,
                        target_rms_db=float(narration_config.get("target_rms_db", -20.0)),
                        peak_ceiling_db=float(narration_config.get("peak_ceiling_db", -1.5)),
                        max_gain_db=float(narration_config.get("max_gain_db", 14.0)),
                        max_attenuation_db=float(narration_config.get("max_attenuation_db", 12.0)),
                    )
                    if abs(gain_db) > 0.05:
                        narration = _with_volume(narration, float(10.0 ** (gain_db / 20.0)))
                    audio_normalization = {
                        "enabled": True,
                        "input_peak_db": levels["peak_db"],
                        "input_rms_db": levels["rms_db"],
                        "mono_decode_compensation_db": mono_decode_compensation_db,
                        "effective_input_peak_db": effective_peak_db,
                        "effective_input_rms_db": effective_rms_db,
                        "gain_db": gain_db,
                        "target_rms_db": float(narration_config.get("target_rms_db", -20.0)),
                        "peak_ceiling_db": float(narration_config.get("peak_ceiling_db", -1.5)),
                    }
                audio_clips.append(narration)
                duration = max(duration, float(narration.duration) + pause_after)
            if duration <= 0:
                raise VideoAssemblyError(f"La escena {scene_id} no tiene duración de audio ni duration_hint")

            frame_path = temp_dir / f"{position:02d}_{scene_id}_{resolution[0]}x{resolution[1]}.png"
            prepare_frame(image_path, frame_path, resolution, fit=fit, focus=focus)
            scene_camera_config = dict(camera_config)
            for key in ("supersample_factor", "render_scale", "resampling", "crop_margin", "pan_travel", "zoom_interpolation", "backend"):
                if key in camera:
                    scene_camera_config[key] = camera[key]
            clip = animated_image_clip(
                image_path,
                resolution=resolution,
                duration=duration,
                focus=focus,
                camera=camera,
                fit=fit,
                camera_config=scene_camera_config,
            )
            if clip is None:
                clip = ImageClip(str(frame_path))
                clip = _with_duration(clip, duration)
            layered_overlays = _get(scene, "layered_overlays", []) or []
            if str(_get(scene, "type", "")).lower() == "layered_25d" and layered_overlays:
                clip = composite_layered_clip(clip, layered_overlays, resolution=resolution, duration=duration)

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
                    sfx_audio = _with_start(sfx_audio, at_sec)
                    event_volume = max(0.0, float(sfx_event.get("volume", 0.18) or 0.0))
                    sfx_audio = _with_volume(sfx_audio, event_volume * sfx_volume_scale)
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
                "layered_overlays": [
                    {key: value for key, value in overlay.items() if key not in {"rgba", "resize_cache"}}
                    for overlay in layered_overlays
                ],
                "audio_normalization": audio_normalization,
            })

        transition_name, fade_duration = _scene_transition(scenes, transition, transition_duration_sec)
        use_crossfade = transition_name in {"crossfade", "cross_fade", "cross-fade"} and len(clips) > 1 and fade_duration > 0
        if use_crossfade:
            fade_duration = min(fade_duration, min(float(clip.duration) for clip in clips) / 2.0)
        if use_crossfade and fade_duration > 0.03:
            final = _concatenate_with_crossfade(clips, fade_duration)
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

        export_config = dict(export_config or {})
        export_codec = str(export_config.get("codec", codec))
        export_fallback_codec = str(export_config.get("fallback_codec", "libx264"))
        export_preset = str(export_config.get("preset", preset))
        export_cq = float(export_config.get("cq", 20))
        used_codec = _write_video_with_export_fallback(
            final,
            output_path,
            fps=int(fps),
            codec=export_codec,
            fallback_codec=export_fallback_codec,
            preset=export_preset,
            cq=export_cq,
            audio_codec=audio_codec,
            bitrate=bitrate,
            audio_bitrate=audio_bitrate,
            threads=int(threads or 0),
            temp_dir=temp_dir,
            ffmpeg_binary=ffmpeg_binary,
        )

        result = {
            "output_path": str(output_path),
            "duration_sec": total_duration,
            "fps": int(fps),
            "resolution": [int(resolution[0]), int(resolution[1])],
            "scenes": scene_manifest,
            "trimmed": trimmed,
            "transition": transition_name if use_crossfade else None,
            "transition_duration_sec": fade_duration if use_crossfade else 0.0,
            "camera_config": camera_config,
            "export": {
                "codec": used_codec,
                "requested_codec": export_codec,
                "fallback_codec": export_fallback_codec,
                "preset": export_preset if used_codec == export_codec else ("medium" if used_codec == "libx264" else export_preset),
                "cq": export_cq if export_codec == "h264_nvenc" else None,
                "ffmpeg_binary": str(ffmpeg_binary) if ffmpeg_binary else None,
            },
            "audio_config": {
                "narration": narration_config,
                "sfx_volume_scale": sfx_volume_scale,
            },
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
        "type": str(_get(scene, "type", "image")),
        "image_path": str(image_path),
        "audio_path": str(audio_path) if audio_path else None,
        "duration_hint": _get(scene, "duration_hint"),
        "pause_after_sec": _get(scene, "pause_after_sec", 0.0),
        "focus": _get(scene, "focus", (0.5, 0.5)),
        "camera": _get(scene, "camera", {}) or {},
        "sfx": _get(scene, "sfx", []) or [],
        "layered_background": _get(scene, "layered_background", None),
        "layered_overlays": _get(scene, "layered_overlays", []) or [],
    }
