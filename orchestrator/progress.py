from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_metadata(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    candidate = Path(path)
    if not candidate.exists():
        return {"path": str(candidate), "exists": False}
    stat = candidate.stat()
    return {
        "path": str(candidate),
        "exists": True,
        "size_bytes": stat.st_size,
        "mtime": stat.st_mtime,
    }


class SceneProgressStore:
    """Estado incremental por escena para reanudar guiones largos."""

    def __init__(self, path: str | Path, *, script_slug: str, script_title: str, total_scenes: int):
        self.path = Path(path)
        self.data: dict[str, Any] = {
            "version": 1,
            "script_slug": script_slug,
            "script_title": script_title,
            "total_scenes": total_scenes,
            "run": {"status": "running", "started_at": _utc_now(), "updated_at": _utc_now()},
            "scenes": {},
        }
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
                if existing.get("script_slug") == script_slug:
                    self.data["scenes"] = existing.get("scenes") or {}
            except (OSError, ValueError):
                pass
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["run"]["updated_at"] = _utc_now()
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, self.path)

    def _entry(self, scene_index: int, scene_id: str) -> dict[str, Any]:
        key = str(int(scene_index))
        scenes = self.data.setdefault("scenes", {})
        entry = scenes.setdefault(key, {"scene_id": scene_id, "status": "pending", "phases": {}})
        entry["scene_id"] = scene_id
        entry.setdefault("phases", {})
        return entry

    @staticmethod
    def _refresh_scene_status(entry: dict[str, Any]) -> None:
        statuses = [phase.get("status") for phase in (entry.get("phases") or {}).values()]
        if "failed" in statuses:
            entry["status"] = "failed"
        elif "in_progress" in statuses:
            entry["status"] = "in_progress"
        elif statuses and all(status == "completed" for status in statuses) and entry.get("status") != "completed":
            entry["status"] = "in_progress"
        elif not statuses:
            entry["status"] = "pending"

    def mark_started(self, scene_index: int, scene_id: str, phase: str, path: str | Path | None = None, **metadata: Any) -> None:
        entry = self._entry(scene_index, scene_id)
        if entry.get("status") == "completed":
            entry["status"] = "in_progress"
        entry["phases"][phase] = {
            "status": "in_progress",
            "started_at": _utc_now(),
            "updated_at": _utc_now(),
            **file_metadata(path),
            **metadata,
        }
        self._refresh_scene_status(entry)
        self.save()

    def mark_completed(self, scene_index: int, scene_id: str, phase: str, path: str | Path | None = None, **metadata: Any) -> None:
        entry = self._entry(scene_index, scene_id)
        phase_data = entry["phases"].get(phase) or {}
        entry["phases"][phase] = {
            **phase_data,
            "status": "completed",
            "updated_at": _utc_now(),
            "completed_at": _utc_now(),
            **file_metadata(path),
            **metadata,
        }
        self._refresh_scene_status(entry)
        self.save()

    def mark_failed(self, scene_index: int, scene_id: str, phase: str, error: BaseException | str, path: str | Path | None = None, **metadata: Any) -> None:
        entry = self._entry(scene_index, scene_id)
        phase_data = entry["phases"].get(phase) or {}
        entry["phases"][phase] = {
            **phase_data,
            "status": "failed",
            "updated_at": _utc_now(),
            "failed_at": _utc_now(),
            "error": str(error),
            **file_metadata(path),
            **metadata,
        }
        self._refresh_scene_status(entry)
        self.save()

    def mark_scene_completed(self, scene_index: int, scene_id: str) -> None:
        entry = self._entry(scene_index, scene_id)
        entry["status"] = "completed"
        entry["completed_at"] = _utc_now()
        self.save()

    def finish(self, status: str, error: str | None = None) -> None:
        self.data["run"]["status"] = status
        self.data["run"]["finished_at"] = _utc_now()
        if error:
            self.data["run"]["error"] = error
        self.save()
