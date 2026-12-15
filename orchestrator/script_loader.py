from __future__ import annotations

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
    voice: str | None = None
    instruct: str | None = None
    language: str | None = None
    seed: int | None = None
    duration_hint: float | None = None
    map_spec: dict[str, Any] | None = None
    image_path: str | None = None
    focus: tuple[float, float] = (0.5, 0.5)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShortSpec:
    title: str
    slug: str
    scene_indices: list[int]
    order: int = 1


@dataclass
class DocumentaryScript:
    title: str
    slug: str
    language: str
    scenes: list[Scene]
    shorts: list[ShortSpec]
    raw: dict[str, Any]


def _first(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return default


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


def _extract_top_level_shorts(data: dict[str, Any], scenes_by_id: dict[str, int]) -> list[ShortSpec]:
    result: list[ShortSpec] = []
    for position, item in enumerate(data.get("shorts") or [], start=1):
        if not isinstance(item, dict):
            raise ScriptFormatError(f"Cada entrada de shorts debe ser un objeto; recibido: {item!r}")
        title = str(item.get("title") or item.get("name") or f"Short {position}")
        slug = slugify(str(item.get("slug") or title), fallback=f"short-{position}")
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
        result.append(ShortSpec(title=title, slug=slug, scene_indices=indices, order=order))
    return result


def _scene_mark_entries(scene: Scene) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for field_name in ("short", "shorts"):
        mark = scene.raw.get(field_name)
        if mark in (None, False, ""):
            continue
        marks = mark if isinstance(mark, list) else [mark]
        for item in marks:
            if item is True:
                entries.append({"slug": "short-automatico", "title": "Short automático"})
            elif isinstance(item, str):
                entries.append({"slug": item, "title": item.replace("-", " ").title()})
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
            slug = slugify(str(entry.get("slug") or entry.get("title") or "short-automatico"))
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


def _normalize_scene(data: dict[str, Any], index: int) -> Scene:
    if not isinstance(data, dict):
        raise ScriptFormatError(f"La escena {index} debe ser un objeto")
    title_or_id = _first(data, ["id", "name", "title"], f"escena_{index:02d}")
    scene_id = slugify(str(title_or_id), fallback=f"escena-{index:02d}")
    narration = str(_first(data, ["narration", "text", "voiceover", "audio"], "")).strip()
    if not narration:
        raise ScriptFormatError(f"La escena {index} no tiene narración")
    scene_type = str(_first(data, ["type", "kind"], "map" if data.get("map") else "image")).lower()
    if scene_type not in {"image", "map"}:
        raise ScriptFormatError(f"Tipo de escena no soportado en {scene_id}: {scene_type}")
    visual_prompt = str(_first(data, ["visual_prompt", "prompt", "image_prompt"], "")).strip()
    if scene_type == "image" and not visual_prompt:
        visual_prompt = (
            "Documentary cinematic realistic image, Spanish historical narration context: "
            + narration[:500]
        )
    seed = data.get("seed")
    duration_hint = data.get("duration_hint", data.get("duration"))
    focus_raw = data.get("focus") or data.get("framing") or {}
    if isinstance(focus_raw, dict):
        focus = (float(focus_raw.get("x", 0.5)), float(focus_raw.get("y", 0.5)))
    elif isinstance(focus_raw, (list, tuple)) and len(focus_raw) == 2:
        focus = (float(focus_raw[0]), float(focus_raw[1]))
    else:
        focus = (0.5, 0.5)
    return Scene(
        index=index,
        id=scene_id,
        type=scene_type,
        narration=narration,
        visual_prompt=visual_prompt,
        voice=data.get("voice") or data.get("speaker"),
        instruct=data.get("instruct") or data.get("voice_instruct"),
        language=data.get("language"),
        seed=int(seed) if seed is not None else None,
        duration_hint=float(duration_hint) if duration_hint is not None else None,
        map_spec=data.get("map"),
        image_path=data.get("image_path"),
        focus=(min(max(focus[0], 0.0), 1.0), min(max(focus[1], 0.0), 1.0)),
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
    slug = slugify(str(data.get("slug") or title), fallback=path.stem)
    language = str(data.get("language") or "spanish").lower()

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

    scenes = [_normalize_scene(item, index) for index, item in enumerate(raw_scenes, start=1)]
    scenes_by_id = {scene.id: scene.index for scene in scenes}
    shorts = _extract_top_level_shorts(data, scenes_by_id)
    shorts = _merge_scene_short_marks(shorts, scenes)

    valid_indices = {scene.index for scene in scenes}
    for short in shorts:
        invalid = [idx for idx in short.scene_indices if idx not in valid_indices]
        if invalid:
            raise ScriptFormatError(f"El short {short.slug!r} referencia escenas inexistentes: {invalid}")

    return DocumentaryScript(title=title, slug=slug, language=language, scenes=scenes, shorts=shorts, raw=data)
