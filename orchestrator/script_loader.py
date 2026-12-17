from __future__ import annotations

import copy
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ScriptFormatError(ValueError):
    pass


def slugify(value: str, fallback: str = "documental") -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return value or fallback


@dataclass
class Scene:
    index: int
    id: str
    type: str
    narration: str
    visual_prompt: str = ""
    negative_prompt: str = ""
    voice: str | None = None
    instruct: str | None = None
    language: str | None = None
    seed: int | None = None
    duration_hint: float | None = None
    pause_after_sec: float = 0.0
    map_spec: dict[str, Any] | None = None
    image_path: str | None = None
    focus: tuple[float, float] = (0.5, 0.5)
    camera: dict[str, Any] = field(default_factory=dict)
    visual_style: dict[str, Any] = field(default_factory=dict)
    sfx_enabled: bool = True
    sfx: list[dict[str, Any]] = field(default_factory=list)
    layered_background: dict[str, Any] | None = None
    layered_overlays: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShortSpec:
    title: str
    slug: str
    scene_indices: list[int]
    order: int = 1
    resolution: list[int] | None = None
    crop_strategy: str | None = None


@dataclass
class DocumentaryScript:
    title: str
    slug: str
    language: str
    scenes: list[Scene]
    shorts: list[ShortSpec]
    raw: dict[str, Any]
    resolution: list[int] | None = None
    fps: int | None = None
    defaults: dict[str, Any] = field(default_factory=dict)


def _first(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return default


def _deep_merge(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    result = copy.deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _split_narrative(text: str) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        is_heading = stripped.startswith("#") or bool(re.match(r"^(escena|scene)\s+\d+", stripped, re.I))
        if is_heading and current:
            chunks.append(" ".join(current).strip())
            current = []
            continue
        if not stripped:
            if current:
                chunks.append(" ".join(current).strip())
                current = []
            continue
        current.append(stripped)
    if current:
        chunks.append(" ".join(current).strip())
    return [chunk for chunk in chunks if chunk]


def _scene_index(value: Any, scenes_by_id: dict[str, int]) -> int:
    if isinstance(value, bool):
        raise ScriptFormatError("Los índices de escena no pueden ser booleanos")
    if isinstance(value, int):
        if value < 1:
            raise ScriptFormatError("Los índices de escena en shorts son 1-based; el mínimo es 1")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return _scene_index(int(stripped), scenes_by_id)
        if stripped in scenes_by_id:
            return scenes_by_id[stripped]
        normalized = slugify(stripped)
        if normalized in scenes_by_id:
            return scenes_by_id[normalized]
    raise ScriptFormatError(f"Referencia de escena no reconocida en short: {value!r}")


def _parse_range(value: Any) -> tuple[int, int] | None:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        match = re.match(r"^\s*(\d+)\s*[-–]\s*(\d+)\s*$", value)
        if not match:
            return None
        return int(match.group(1)), int(match.group(2))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return None


def _as_ref_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _resolution(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    return [int(value[0]), int(value[1])]


def _extract_top_level_shorts(data: dict[str, Any], scenes_by_id: dict[str, int]) -> list[ShortSpec]:
    result: list[ShortSpec] = []
    for position, item in enumerate(data.get("shorts") or [], start=1):
        if not isinstance(item, dict):
            raise ScriptFormatError(f"Cada entrada de shorts debe ser un objeto; recibido: {item!r}")
        title = str(item.get("title") or item.get("name") or f"Short {position}")
        slug_source = item.get("slug") or item.get("short_id") or item.get("id") or title
        slug = slugify(str(slug_source), fallback=f"short-{position}")
        order = int(item.get("order") or position)
        refs: list[Any] = []
        refs.extend(_as_ref_list(item.get("scenes")))
        refs.extend(_as_ref_list(item.get("scene_ids")))
        range_value = item.get("scene_range", item.get("range"))
        if range_value is None and item.get("start") is not None and item.get("end") is not None:
            range_value = [item["start"], item["end"]]
        parsed_range = _parse_range(range_value)
        if parsed_range:
            start, end = parsed_range
            step = 1 if end >= start else -1
            refs.extend(range(start, end + step, step))
        indices = [_scene_index(ref, scenes_by_id) for ref in refs]
        if not indices:
            raise ScriptFormatError(f"El short {slug!r} no contiene escenas")
        result.append(ShortSpec(
            title=title,
            slug=slug,
            scene_indices=indices,
            order=order,
            resolution=_resolution(item.get("resolution")),
            crop_strategy=item.get("crop_strategy") or item.get("framing_strategy"),
        ))
    return result


def _scene_mark_entries(scene: Scene) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for field_name in ("short", "shorts", "short_tags"):
        mark = scene.raw.get(field_name)
        if mark in (None, False, ""):
            continue
        marks = mark if isinstance(mark, list) else [mark]
        for item in marks:
            if item is True:
                entries.append({"slug": "short-automatico", "title": "Short automático"})
            elif isinstance(item, str):
                entries.append({"slug": item, "title": item.replace("-", " ").replace("_", " ").title()})
            elif isinstance(item, dict):
                if item.get("include", True):
                    entries.append(item)
            else:
                raise ScriptFormatError(f"Marca de short no válida en escena {scene.index}: {item!r}")
    return entries


def _merge_scene_short_marks(shorts: list[ShortSpec], scenes: list[Scene]) -> list[ShortSpec]:
    by_slug = {item.slug: item for item in shorts}
    next_order = max([item.order for item in shorts], default=0) + 1
    for scene in scenes:
        for entry in _scene_mark_entries(scene):
            slug = slugify(str(entry.get("slug") or entry.get("short_id") or entry.get("title") or "short-automatico"))
            title = str(entry.get("title") or slug.replace("-", " ").title())
            if slug not in by_slug:
                order = int(entry.get("order") or next_order)
                next_order = max(next_order, order + 1)
                by_slug[slug] = ShortSpec(title=title, slug=slug, scene_indices=[], order=order)
                shorts.append(by_slug[slug])
            if scene.index not in by_slug[slug].scene_indices:
                by_slug[slug].scene_indices.append(scene.index)
    for item in shorts:
        item.scene_indices = sorted(dict.fromkeys(item.scene_indices))
    return sorted(shorts, key=lambda item: (item.order, item.slug))


def _compose_instruct(base: str, audio: dict[str, Any]) -> str:
    instruct = str(base or "").strip()
    additions: list[str] = []
    lower = instruct.lower()
    tone = audio.get("tone")
    if tone and str(tone).replace("_", " ").lower() not in lower:
        additions.append(f"Tono {str(tone).replace('_', ' ')}")
    speed = audio.get("speed")
    if speed not in (None, "") and "velocidad" not in lower:
        additions.append(f"Velocidad aproximada {float(speed):.2f}x, manteniendo naturalidad")
    energy = audio.get("energy")
    if energy and str(energy).replace("_", " ").lower() not in lower:
        additions.append(f"Energía {str(energy).replace('_', ' ')}")
    emphasis = [str(item) for item in audio.get("emphasis_words") or []]
    missing = [item for item in emphasis if item.lower() not in lower]
    if missing:
        additions.append("Enfatiza especialmente: " + ", ".join(missing))
    if additions:
        instruct = (instruct + ". " if instruct else "") + ". ".join(additions) + "."
    return instruct


def _normalize_focus(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        focus = (float(value.get("x", 0.5)), float(value.get("y", 0.5)))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        focus = (float(value[0]), float(value[1]))
    else:
        focus = (0.5, 0.5)
    return (min(max(focus[0], 0.0), 1.0), min(max(focus[1], 0.0), 1.0))


def _normalize_sfx_events(data: dict[str, Any], defaults: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    sfx_defaults = defaults.get("sfx") or {}
    enabled = bool(sfx_defaults.get("enabled", True))
    raw_events = data.get("sfx") or []
    if isinstance(raw_events, dict):
        raw_events = [raw_events]
    if not isinstance(raw_events, list):
        raise ScriptFormatError("El campo sfx de una escena debe ser una lista u objeto")
    events: list[dict[str, Any]] = []
    for item in raw_events:
        if not isinstance(item, dict):
            raise ScriptFormatError(f"Cada evento sfx debe ser un objeto; recibido: {item!r}")
        event = copy.deepcopy(item)
        event.setdefault("volume", sfx_defaults.get("volume", 0.18))
        event.setdefault("license_filter", sfx_defaults.get("license_filter", "CC0_or_royalty_free"))
        event["enabled"] = bool(event.get("enabled", enabled))
        event["at_sec"] = float(event.get("at_sec", 0.0))
        event["volume"] = float(event.get("volume", 0.18))
        events.append(event)
    return enabled, events


def _append_style_prompt(prompt: str, style_prompt: str) -> str:
    prompt = str(prompt or "").strip()
    style_prompt = str(style_prompt or "").strip()
    if style_prompt and style_prompt.lower() not in prompt.lower():
        prompt = (prompt + ", " if prompt else "") + style_prompt
    return prompt


def _normalize_layered_visual(visual_data: dict[str, Any], style_prompt: str, scene_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    background = copy.deepcopy(visual_data.get("background") or {})
    if not isinstance(background, dict):
        raise ScriptFormatError(f"El fondo layered_25d de {scene_id} debe ser un objeto")
    background["prompt"] = _append_style_prompt(str(background.get("prompt") or ""), style_prompt)
    if not background["prompt"] and not (background.get("image_path") or background.get("path")):
        raise ScriptFormatError(f"El fondo layered_25d de {scene_id} necesita prompt o image_path")

    raw_overlays = visual_data.get("overlays") or []
    if isinstance(raw_overlays, dict):
        raw_overlays = [raw_overlays]
    if not isinstance(raw_overlays, list):
        raise ScriptFormatError(f"Los overlays layered_25d de {scene_id} deben ser una lista")
    overlays: list[dict[str, Any]] = []
    for position, item in enumerate(raw_overlays, start=1):
        if not isinstance(item, dict):
            raise ScriptFormatError(f"Cada overlay layered_25d de {scene_id} debe ser un objeto")
        overlay = copy.deepcopy(item)
        overlay["overlay_id"] = str(overlay.get("overlay_id") or overlay.get("id") or f"overlay_{position:02d}")
        overlay["prompt"] = _append_style_prompt(str(overlay.get("prompt") or ""), style_prompt)
        if not overlay["prompt"] and not (overlay.get("image_path") or overlay.get("path")):
            raise ScriptFormatError(f"El overlay {overlay['overlay_id']!r} de {scene_id} necesita prompt o image_path")
        overlay["remove_bg"] = bool(overlay.get("remove_bg", False))
        overlay["scale"] = float(overlay.get("scale", 0.65) or 0.65)
        overlay["enter_at_sec"] = float(overlay.get("enter_at_sec", 0.0) or 0.0)
        if overlay.get("exit_at_sec") is not None:
            overlay["exit_at_sec"] = float(overlay.get("exit_at_sec"))
        overlay["anim_duration_sec"] = float(overlay.get("anim_duration_sec", 0.55) or 0.55)
        overlays.append(overlay)
    return background, overlays


def _normalize_scene(data: dict[str, Any], index: int, defaults: dict[str, Any]) -> Scene:
    if not isinstance(data, dict):
        raise ScriptFormatError(f"La escena {index} debe ser un objeto")
    title_or_id = _first(data, ["id", "name", "title"], f"escena_{index:02d}")
    scene_id = slugify(str(title_or_id), fallback=f"escena-{index:02d}")

    raw_audio = data.get("audio")
    audio_data = raw_audio if isinstance(raw_audio, dict) else {}
    audio = _deep_merge(defaults.get("voice") or {}, audio_data)
    visual_data = data.get("visual") if isinstance(data.get("visual"), dict) else {}
    visual_style = _deep_merge(defaults.get("visual_style") or {}, data.get("visual_style") or {})
    camera = _deep_merge(defaults.get("camera") or {}, data.get("camera") or {})

    narration_value = _first(data, ["narration", "text", "voiceover"], "")
    if not narration_value and isinstance(raw_audio, str):
        narration_value = raw_audio
    if not narration_value:
        narration_value = audio.get("text", "")
    narration = str(narration_value).strip()
    if not narration:
        raise ScriptFormatError(f"La escena {index} no tiene narración")

    type_value = _first(data, ["type", "kind"], None) or visual_data.get("type")
    if not type_value:
        type_value = "map" if data.get("map") or visual_data.get("map_config") else "image"
    scene_type = str(type_value).lower()
    if scene_type not in {"image", "map", "layered_25d"}:
        raise ScriptFormatError(f"Tipo de escena no soportado en {scene_id}: {scene_type}")

    style_prompt = str(visual_style.get("style_prompt") or "").strip()
    layered_background = None
    layered_overlays: list[dict[str, Any]] = []
    visual_prompt = str(
        _first(data, ["visual_prompt", "prompt", "image_prompt"], visual_data.get("prompt", ""))
    ).strip()
    if scene_type == "layered_25d":
        layered_background, layered_overlays = _normalize_layered_visual(visual_data, style_prompt, scene_id)
        visual_prompt = str(layered_background.get("prompt") or visual_prompt)
        background_pan = layered_background.get("pan") if isinstance(layered_background.get("pan"), dict) else None
        if background_pan and not camera.get("pan"):
            camera["pan"] = copy.deepcopy(background_pan)
    else:
        visual_prompt = _append_style_prompt(visual_prompt, style_prompt)
    if scene_type == "image" and not visual_prompt:
        visual_prompt = (
            "Documentary cinematic realistic image, Spanish historical narration context: "
            + narration[:500]
        )
    negative_prompt = str(
        _first(data, ["negative_prompt"], visual_data.get("negative_prompt") or visual_style.get("negative_prompt") or "")
    ).strip()

    seed = data.get("seed", visual_data.get("seed"))
    duration_hint = data.get("duration_hint", data.get("duration"))
    focus_raw = data.get("focus") or data.get("framing") or camera.get("focus") or {}
    sfx_enabled, sfx_events = _normalize_sfx_events(data, defaults)
    pause_after = audio.get("pause_after_sec", data.get("pause_after_sec", 0.0)) or 0.0
    base_instruct = audio.get("instruct") or data.get("instruct") or data.get("voice_instruct") or ""

    return Scene(
        index=index,
        id=scene_id,
        type=scene_type,
        narration=narration,
        visual_prompt=visual_prompt,
        negative_prompt=negative_prompt,
        voice=audio.get("speaker") or data.get("voice") or data.get("speaker"),
        instruct=_compose_instruct(str(base_instruct), audio),
        language=audio.get("language") or data.get("language"),
        seed=int(seed) if seed is not None else None,
        duration_hint=float(duration_hint) if duration_hint is not None else None,
        pause_after_sec=max(0.0, float(pause_after)),
        map_spec=data.get("map") or visual_data.get("map_config"),
        image_path=data.get("image_path") or visual_data.get("image_path"),
        focus=_normalize_focus(focus_raw),
        camera=camera,
        visual_style=visual_style,
        sfx_enabled=sfx_enabled,
        sfx=sfx_events,
        layered_background=layered_background,
        layered_overlays=layered_overlays,
        raw=data,
    )


def load_script(path: str | Path) -> DocumentaryScript:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el guion: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ScriptFormatError("El guion debe ser un objeto JSON/YAML")

    title = str(data.get("title") or path.stem)
    slug = slugify(str(data.get("slug") or data.get("project_id") or title), fallback=path.stem)
    default_voice = (data.get("defaults") or {}).get("voice") or {}
    language = str(data.get("language") or default_voice.get("language") or "spanish").lower()
    defaults = data.get("defaults") if isinstance(data.get("defaults"), dict) else {}

    raw_scenes = data.get("scenes")
    if raw_scenes is None:
        narrative = data.get("narrative") or data.get("script")
        if not isinstance(narrative, str) or not narrative.strip():
            raise ScriptFormatError("El guion necesita 'scenes' o un texto narrativo en 'narrative'/'script'")
        raw_scenes = [
            {"id": f"escena_{i:02d}", "narration": chunk}
            for i, chunk in enumerate(_split_narrative(narrative), start=1)
        ]
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ScriptFormatError("'scenes' debe ser una lista no vacía")

    scenes = [_normalize_scene(item, index, defaults) for index, item in enumerate(raw_scenes, start=1)]
    scenes_by_id: dict[str, int] = {}
    for scene in scenes:
        scenes_by_id[scene.id] = scene.index
        raw_id = _first(scene.raw, ["id", "name", "title"], None)
        if raw_id is not None:
            scenes_by_id[str(raw_id)] = scene.index
            scenes_by_id[slugify(str(raw_id))] = scene.index
    shorts = _extract_top_level_shorts(data, scenes_by_id)
    shorts = _merge_scene_short_marks(shorts, scenes)

    valid_indices = {scene.index for scene in scenes}
    for short in shorts:
        invalid = [idx for idx in short.scene_indices if idx not in valid_indices]
        if invalid:
            raise ScriptFormatError(f"El short {short.slug!r} referencia escenas inexistentes: {invalid}")

    return DocumentaryScript(
        title=title,
        slug=slug,
        language=language,
        scenes=scenes,
        shorts=shorts,
        raw=data,
        resolution=_resolution(data.get("resolution")),
        fps=int(data["fps"]) if data.get("fps") is not None else None,
        defaults=defaults,
    )
