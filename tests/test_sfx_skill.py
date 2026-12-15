import soundfile as sf

from skills.sfx_skill import ensure_sfx


def test_procedural_sfx_is_generated_as_wav(tmp_path):
    result = ensure_sfx({"cue": "warm_ending_chime", "source": "cc0_gentle_bell_or_chime"}, tmp_path)
    assert result["procedural"] is True
    assert "royalty-free" in result["license"]
    with sf.SoundFile(result["path"]) as audio:
        assert audio.samplerate == 44100
        assert len(audio) > 44100
