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
