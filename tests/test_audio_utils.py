import numpy as np
import soundfile as sf

from skills.audio_utils import measure_wav_levels, normalize_wav


def test_normalize_wav_raises_rms_without_crossing_peak_ceiling(tmp_path):
    sample_rate = 24000
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    data = 0.1 * np.sin(2 * np.pi * 220 * t)
    source = tmp_path / "raw.wav"
    target = tmp_path / "normalized.wav"
    sf.write(source, data, sample_rate, subtype="PCM_16")

    result = normalize_wav(source, target, target_rms_db=-20.0, peak_ceiling_db=-1.5, max_gain_db=14.0)
    measured = measure_wav_levels(target)

    assert result["gain_db"] > 0
    assert abs(measured["rms_db"] - (-20.0)) < 0.25
    assert measured["peak_db"] <= -1.4
    assert measured["sample_rate"] == sample_rate
