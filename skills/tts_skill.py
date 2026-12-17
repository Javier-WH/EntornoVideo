from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import soundfile as sf


class TTSError(RuntimeError):
    pass


@dataclass
class TTSResult:
    path: Path
    duration_sec: float
    sample_rate: int
    voice: str


class QwenTTSClient:
    """Cliente síncrono y estrictamente secuencial para el servidor Qwen3-TTS."""

    def __init__(self, endpoint: str, synthesize_path: str = "/synthesize", timeout_sec: float = 600):
        self.endpoint = endpoint.rstrip("/")
        self.synthesize_path = synthesize_path if synthesize_path.startswith("/") else "/" + synthesize_path
        self.timeout_sec = timeout_sec

    def health(self) -> bool:
        try:
            response = requests.get(self.endpoint + "/health", timeout=5)
            if not response.ok:
                return False
            data = response.json()
            return bool(data.get("ok", True))
        except (requests.RequestException, ValueError):
            return False

    def voices(self) -> dict[str, Any]:
        response = requests.get(self.endpoint + "/voices", timeout=10)
        response.raise_for_status()
        return response.json()

    def free_memory(self) -> bool:
        try:
            response = requests.post(self.endpoint + "/free", timeout=15)
            return bool(response.ok)
        except requests.RequestException:
            return False

    def synthesize(
        self,
        *,
        text: str,
        output_path: str | Path,
        speaker: str,
        language: str = "spanish",
        instruct: str | None = None,
        overwrite: bool = False,
    ) -> TTSResult:
        output_path = Path(output_path)
        if output_path.exists() and not overwrite:
            try:
                duration, sample_rate = self._probe(output_path)
                return TTSResult(path=output_path, duration_sec=duration, sample_rate=sample_rate, voice=speaker)
            except (OSError, RuntimeError, sf.SoundFileError):
                pass

        payload = {
            "text": text,
            "speaker": speaker,
            "language": language,
            "instruct": instruct or "",
        }
        response = requests.post(
            self.endpoint + self.synthesize_path,
            json=payload,
            timeout=self.timeout_sec,
        )
        if not response.ok:
            detail = response.text[:1200]
            raise TTSError(f"Qwen3-TTS devolvió {response.status_code}: {detail}")
        content_type = response.headers.get("content-type", "")
        if "wav" not in content_type.lower() and "audio" not in content_type.lower():
            raise TTSError(f"Respuesta inesperada de Qwen3-TTS: content-type={content_type}; {response.text[:500]}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        duration, sample_rate = self._probe(output_path)
        return TTSResult(path=output_path, duration_sec=duration, sample_rate=sample_rate, voice=speaker)

    @staticmethod
    def _probe(path: Path) -> tuple[float, int]:
        with sf.SoundFile(str(path)) as audio:
            return len(audio) / float(audio.samplerate), int(audio.samplerate)
