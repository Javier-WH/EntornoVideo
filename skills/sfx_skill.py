from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


class SFXGenerationError(RuntimeError):
    pass


ROYALTY_FREE_NOTE = "Procedural audio generated locally for this project; original and royalty-free"


def _slugify(value: str, fallback: str = "sfx") -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return value or fallback


def _kind_for_event(cue: str, source: str) -> str:
    text = f"{cue} {source}".lower()
    if "river" in text or "breeze" in text:
        return "river"
    if "mountain_wind" in text or "wind" in text:
        return "wind"
    if "crowd" in text or "forum" in text or "murmur" in text:
        return "crowd"
    if "footstep" in text or "gravel" in text:
        return "footsteps"
    if "paper" in text or "map" in text or "slide" in text:
        return "paper_slide"
    if "wood" in text or "tap" in text or "pop" in text:
        return "wood_tap"
    if "bell" in text or "chime" in text:
        return "chime"
    if "whoosh" in text or "swell" in text or "transition" in text:
        return "whoosh"
    return "soft_accent"


def _default_duration(kind: str) -> float:
    if kind in {"river", "wind", "crowd"}:
        return 20.0
    if kind in {"footsteps", "paper_slide"}:
        return 3.0
    if kind == "chime":
        return 2.8
    return 1.8


def _rng_for(kind: str) -> np.random.Generator:
    seed = int(hashlib.sha256(kind.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


def _smooth_noise(noise: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(max(2, int(window)), dtype=np.float32)
    kernel /= kernel.sum()
    return np.convolve(noise, kernel, mode="same")


def _fade(signal: np.ndarray, sample_rate: int, fade_in: float = 0.05, fade_out: float = 0.12) -> np.ndarray:
    result = signal.copy()
    n_in = min(len(result), max(1, int(sample_rate * fade_in)))
    n_out = min(len(result), max(1, int(sample_rate * fade_out)))
    result[:n_in] *= np.linspace(0.0, 1.0, n_in)
    result[-n_out:] *= np.linspace(1.0, 0.0, n_out)
    return result


def _synthesize(kind: str, duration: float, sample_rate: int) -> np.ndarray:
    n = max(16, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    rng = _rng_for(kind)
    noise = rng.standard_normal(n).astype(np.float32)

    if kind == "river":
        low = _smooth_noise(noise, 55)
        modulation = 0.76 + 0.16 * np.sin(2 * math.pi * 0.17 * t) + 0.08 * np.sin(2 * math.pi * 0.43 * t)
        signal = low * 1.15 * modulation + 0.025 * np.sin(2 * math.pi * 92 * t)
    elif kind == "wind":
        low = _smooth_noise(noise, 90)
        gusts = 0.58 + 0.30 * np.sin(2 * math.pi * 0.11 * t + 0.4) + 0.12 * np.sin(2 * math.pi * 0.29 * t)
        signal = low * 1.6 * np.maximum(gusts, 0.15)
    elif kind == "crowd":
        low = _smooth_noise(noise, 35)
        high = noise - _smooth_noise(noise, 10)
        murmur = 0.05 * np.sin(2 * math.pi * 145 * t) + 0.035 * np.sin(2 * math.pi * 213 * t)
        modulation = 0.72 + 0.18 * np.sin(2 * math.pi * 0.7 * t)
        signal = low * 0.9 * modulation + high * 0.10 + murmur
    elif kind == "footsteps":
        signal = np.zeros(n, dtype=np.float32)
        interval = 0.46
        for step_index, start in enumerate(np.arange(0.12, max(0.2, duration - 0.25), interval)):
            center = int(start * sample_rate)
            length = int(0.16 * sample_rate)
            if center + length >= n:
                break
            burst_t = np.arange(length, dtype=np.float32) / sample_rate
            burst = rng.standard_normal(length).astype(np.float32)
            burst = _smooth_noise(burst, 7)
            envelope = np.exp(-burst_t * 24.0)
            signal[center:center + length] += burst * envelope * (0.85 if step_index % 2 == 0 else 0.65)
    elif kind == "paper_slide":
        high = noise - _smooth_noise(noise, 18)
        x = np.clip(t / max(duration, 0.01), 0.0, 1.0)
        envelope = np.sin(math.pi * x) ** 0.8
        signal = high * envelope * 0.7 + _smooth_noise(noise, 28) * envelope * 0.35
    elif kind == "wood_tap":
        envelope = np.exp(-t * 15.0)
        click = noise * np.exp(-t * 85.0) * 0.65
        body = np.sin(2 * math.pi * 176 * t) * envelope * 0.65
        signal = body + click
    elif kind == "chime":
        envelope = np.exp(-t * 2.6)
        signal = (
            np.sin(2 * math.pi * 660 * t) * 0.52
            + np.sin(2 * math.pi * 990 * t) * 0.25
            + np.sin(2 * math.pi * 1320 * t) * 0.12
        ) * envelope
    elif kind == "whoosh":
        x = np.clip(t / max(duration, 0.01), 0.0, 1.0)
        envelope = np.sin(math.pi * x) ** 1.7
        moving = _smooth_noise(noise, 18) * (0.75 + 0.25 * np.sin(2 * math.pi * 1.8 * x))
        signal = moving * envelope * 1.5
    else:
        x = np.clip(t / max(duration, 0.01), 0.0, 1.0)
        envelope = np.sin(math.pi * x) ** 1.2
        signal = _smooth_noise(noise, 24) * envelope

    signal = _fade(signal.astype(np.float32), sample_rate)
    peak = float(np.max(np.abs(signal))) if len(signal) else 0.0
    if peak > 0:
        signal = signal / peak * 0.72
    return signal.astype(np.float32)


def ensure_sfx(event: dict[str, Any], output_dir: str | Path, *, sample_rate: int = 44100) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cue = str(event.get("cue") or event.get("source") or "soft_accent")
    source = str(event.get("source") or "procedural")

    explicit_path = event.get("path") or event.get("file")
    if explicit_path:
        candidate = Path(str(explicit_path))
        if not candidate.exists():
            raise SFXGenerationError(f"El archivo sfx indicado no existe: {candidate}")
        with sf.SoundFile(str(candidate)) as audio:
            duration = len(audio) / float(audio.samplerate)
        result = dict(event)
        result.update({
            "path": str(candidate),
            "duration_sec": duration,
            "license": event.get("license") or "external file supplied by user; verify license before publication",
            "procedural": False,
        })
        return result

    kind = _kind_for_event(cue, source)
    duration = _default_duration(kind)
    filename = f"{_slugify(cue)}_{kind}_{sample_rate}hz.wav"
    output_path = output_dir / filename
    if not output_path.exists():
        samples = _synthesize(kind, duration, sample_rate)
        sf.write(str(output_path), samples, sample_rate, subtype="PCM_16")
    with sf.SoundFile(str(output_path)) as audio:
        actual_duration = len(audio) / float(audio.samplerate)
        actual_rate = int(audio.samplerate)

    result = dict(event)
    result.update({
        "path": str(output_path),
        "duration_sec": actual_duration,
        "sample_rate": actual_rate,
        "kind": kind,
        "license": ROYALTY_FREE_NOTE,
        "license_filter": event.get("license_filter", "CC0_or_royalty_free"),
        "procedural": True,
    })
    return result


def prepare_scene_sfx(scene: Any, output_dir: str | Path) -> list[dict[str, Any]]:
    events = []
    for event in getattr(scene, "sfx", []) or []:
        if not event.get("enabled", True):
            continue
        events.append(ensure_sfx(event, output_dir))
    return events
