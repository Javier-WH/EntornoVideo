from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


class AudioNormalizationError(RuntimeError):
    pass


def measure_wav_levels(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0:
        raise AudioNormalizationError(f"Audio vacío: {path}")
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data), dtype=np.float64)))
    peak_db = 20.0 * np.log10(max(peak, 1e-12))
    rms_db = 20.0 * np.log10(max(rms, 1e-12))
    return {
        "path": str(path),
        "duration_sec": len(data) / float(sample_rate),
        "sample_rate": int(sample_rate),
        "channels": int(data.shape[1]),
        "peak": peak,
        "rms": rms,
        "peak_db": float(peak_db),
        "rms_db": float(rms_db),
    }


def normalization_gain_db(
    *,
    peak_db: float,
    rms_db: float,
    target_rms_db: float,
    peak_ceiling_db: float,
    max_gain_db: float,
    max_attenuation_db: float,
) -> float:
    gain = float(target_rms_db) - float(rms_db)
    gain = min(gain, float(max_gain_db))
    gain = max(gain, -float(max_attenuation_db))
    if peak_db + gain > peak_ceiling_db:
        gain = float(peak_ceiling_db) - float(peak_db)
    return float(gain)


def normalize_wav(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_rms_db: float = -20.0,
    peak_ceiling_db: float = -1.5,
    max_gain_db: float = 14.0,
    max_attenuation_db: float = 12.0,
) -> dict[str, Any]:
    input_path = Path(input_path)
    output_path = Path(output_path)
    data, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    if data.size == 0:
        raise AudioNormalizationError(f"Audio vacío: {input_path}")
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data), dtype=np.float64)))
    peak_db = 20.0 * np.log10(max(peak, 1e-12))
    rms_db = 20.0 * np.log10(max(rms, 1e-12))
    gain_db = normalization_gain_db(
        peak_db=float(peak_db),
        rms_db=float(rms_db),
        target_rms_db=target_rms_db,
        peak_ceiling_db=peak_ceiling_db,
        max_gain_db=max_gain_db,
        max_attenuation_db=max_attenuation_db,
    )
    gain_linear = float(10.0 ** (gain_db / 20.0))
    normalized = np.clip(data * gain_linear, -1.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), normalized, int(sample_rate), subtype="PCM_16")
    result = measure_wav_levels(output_path)
    result.update({
        "input_path": str(input_path),
        "gain_db": gain_db,
        "input_peak_db": float(peak_db),
        "input_rms_db": float(rms_db),
        "target_rms_db": float(target_rms_db),
        "peak_ceiling_db": float(peak_ceiling_db),
    })
    return result
