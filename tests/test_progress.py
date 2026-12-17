import json

from orchestrator.progress import SceneProgressStore


def test_scene_progress_store_tracks_phases_atomically(tmp_path):
    path = tmp_path / "generation_state.json"
    store = SceneProgressStore(path, script_slug="demo", script_title="Demo", total_scenes=2)
    store.mark_started(1, "sc-01", "image", tmp_path / "image.png")
    store.mark_completed(1, "sc-01", "image", tmp_path / "image.png", reused=False)
    store.mark_scene_completed(1, "sc-01")
    store.finish("completed")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run"]["status"] == "completed"
    assert data["scenes"]["1"]["status"] == "completed"
    assert data["scenes"]["1"]["phases"]["image"]["status"] == "completed"
