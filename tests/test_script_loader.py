import json
from pathlib import Path

import pytest

from orchestrator.script_loader import ScriptFormatError, load_script


def test_load_sample_script_extracts_top_level_and_scene_shorts():
    script = load_script(Path("scripts/sample_guion.json"))
    assert script.slug == "roma-senado"
    assert len(script.scenes) == 3
    assert script.scenes[1].type == "map"
    shorts = {item.slug: item for item in script.shorts}
    assert shorts["senado-que-cambio-roma"].scene_indices == [1, 3]
    assert shorts["mediterraneo-romano"].scene_indices == [2]
    assert shorts["senado-que-cambio-roma"].order == 1
    assert shorts["mediterraneo-romano"].order == 2


def test_short_scene_range_and_ids(tmp_path):
    data = {
        "title": "Prueba",
        "scenes": [
            {"id": "a", "narration": "uno"},
            {"id": "b", "narration": "dos"},
            {"id": "c", "narration": "tres"},
        ],
        "shorts": [
            {"title": "Rango", "slug": "rango", "scene_range": [1, 2]},
            {"title": "IDs", "slug": "ids", "scene_ids": ["c"]},
        ],
    }
    path = tmp_path / "guion.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    script = load_script(path)
    shorts = {item.slug: item for item in script.shorts}
    assert shorts["rango"].scene_indices == [1, 2]
    assert shorts["ids"].scene_indices == [3]


def test_narrative_text_is_split_into_scenes(tmp_path):
    path = tmp_path / "guion.json"
    path.write_text(json.dumps({"title": "Narrativo", "narrative": "Primera parte.\n\nSegunda parte."}), encoding="utf-8")
    script = load_script(path)
    assert len(script.scenes) == 2
    assert script.scenes[0].type == "image"


def test_invalid_short_reference_fails(tmp_path):
    path = tmp_path / "guion.json"
    path.write_text(json.dumps({
        "title": "Error",
        "scenes": [{"narration": "uno"}],
        "shorts": [{"title": "bad", "scenes": [9]}],
    }), encoding="utf-8")
    with pytest.raises(ScriptFormatError):
        load_script(path)


def test_short_accepts_single_scene_scalar(tmp_path):
    path = tmp_path / "guion.json"
    path.write_text(json.dumps({
        "title": "Scalar",
        "scenes": [{"narration": "uno"}],
        "shorts": [{"title": "uno", "scenes": 1}],
    }), encoding="utf-8")
    script = load_script(path)
    assert script.shorts[0].scene_indices == [1]


def test_nested_guion_schema_defaults_visual_camera_sfx(tmp_path):
    data = {
        "project_id": "proyecto_test_01",
        "title": "Prueba anidada",
        "resolution": [1920, 1080],
        "fps": 30,
        "defaults": {
            "voice": {"speaker": "eric", "language": "spanish", "instruct": "base", "speed": 1.04},
            "visual_style": {"style_prompt": "friendly cartoon", "steps": 20, "cfg": 3.7},
            "camera": {"transition": "crossfade", "transition_duration_sec": 0.4, "pan": {"mode": "slow_zoom_in", "zoom_start": 1, "zoom_end": 1.1}},
            "sfx": {"enabled": True, "license_filter": "CC0_or_royalty_free", "volume": 0.18},
        },
        "scenes": [
            {
                "id": "sc_01",
                "text": "uno",
                "audio": {"instruct": "escena", "pause_after_sec": 0.25, "emphasis_words": ["uno"]},
                "visual": {"type": "image", "prompt": "prompt", "negative_prompt": "negative"},
                "sfx": [{"cue": "soft", "source": "procedural", "at_sec": 0.1}],
                "short_tags": ["short_uno"],
            },
            {"id": "sc_02", "text": "dos", "visual": {"type": "map", "map_config": {"region": "world"}}},
        ],
        "shorts": [{"short_id": "short_uno", "title": "Uno", "scenes": ["sc_01"], "resolution": [1080, 1920], "crop_strategy": "smart_center_pan"}],
    }
    path = tmp_path / "guion.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    script = load_script(path)
    assert script.slug == "proyecto-test-01"
    assert script.fps == 30
    assert script.resolution == [1920, 1080]
    first = script.scenes[0]
    assert first.type == "image"
    assert "friendly cartoon" in first.visual_prompt
    assert first.negative_prompt == "negative"
    assert first.pause_after_sec == 0.25
    assert first.camera["pan"]["mode"] == "slow_zoom_in"
    assert first.sfx[0]["license_filter"] == "CC0_or_royalty_free"
    assert script.scenes[1].type == "map"
    short = script.shorts[0]
    assert short.slug == "short-uno"
    assert short.scene_indices == [1]
    assert short.resolution == [1080, 1920]
    assert short.crop_strategy == "smart_center_pan"


def test_layered_25d_scene_preserves_background_overlays_and_pan(tmp_path):
    data = {
        "project_id": "layered_test",
        "defaults": {
            "visual_style": {"style_prompt": "comic style", "steps": 20, "cfg": 3.7},
            "camera": {"supersample_factor": 2.0, "resampling": "bicubic"},
        },
        "scenes": [{
            "id": "sc_01",
            "text": "narración",
            "visual": {
                "type": "layered_25d",
                "background": {
                    "prompt": "background prompt",
                    "pan": {"mode": "slow_pan_right", "zoom_start": 1.0, "zoom_end": 1.08, "ease": "ease_in_out"},
                },
                "overlays": [{
                    "overlay_id": "personaje",
                    "prompt": "character prompt",
                    "remove_bg": True,
                    "position": ["left", "bottom"],
                    "scale": 0.6,
                    "enter_at_sec": 0.4,
                    "animation": "slide_in_left",
                }],
            },
        }],
    }
    path = tmp_path / "guion.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    script = load_script(path)
    scene = script.scenes[0]
    assert scene.type == "layered_25d"
    assert scene.camera["pan"]["mode"] == "slow_pan_right"
    assert scene.camera["supersample_factor"] == 2.0
    assert "comic style" in scene.layered_background["prompt"]
    assert len(scene.layered_overlays) == 1
    assert scene.layered_overlays[0]["remove_bg"] is True
    assert scene.layered_overlays[0]["enter_at_sec"] == 0.4
