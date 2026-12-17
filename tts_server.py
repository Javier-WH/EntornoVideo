from __future__ import annotations

import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

_broken_ca_bundle = os.environ.get("CURL_CA_BUNDLE")
if _broken_ca_bundle and not Path(_broken_ca_bundle).exists():
    os.environ.pop("CURL_CA_BUNDLE", None)

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from qwen_tts import Qwen3TTSModel

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
HOST = "127.0.0.1"
PORT = 8880

_model: Qwen3TTSModel | None = None
_generation_lock = threading.Lock()
_load_lock = threading.Lock()
_startup_error: str | None = None


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1)
    speaker: str = "eric"
    language: str = "spanish"
    instruct: str | None = ""


def _load_model() -> Qwen3TTSModel:
    global _model, _startup_error
    if _model is not None:
        return _model
    with _load_lock:
        if _model is not None:
            return _model
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA no está disponible para Qwen3-TTS")
            _model = Qwen3TTSModel.from_pretrained(
                MODEL_NAME,
                device_map="cuda:0",
                dtype=torch.bfloat16,
            )
            _startup_error = None
            return _model
        except Exception as exc:
            _startup_error = repr(exc)
            raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Qwen3-TTS local", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": torch.cuda.is_available() and _startup_error is None,
        "model": MODEL_NAME,
        "model_loaded": _model is not None,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda:0",
        "startup_error": _startup_error,
    }


@app.get("/voices")
def voices() -> dict[str, Any]:
    model = _load_model()
    return {
        "speakers": model.get_supported_speakers(),
        "languages": model.get_supported_languages(),
        "default_speaker": "eric",
        "default_language": "spanish",
    }


@app.post("/free")
def free() -> dict[str, Any]:
    global _model
    with _generation_lock:
        with _load_lock:
            loaded = _model is not None
            _model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
    return {"ok": True, "was_loaded": loaded, "model_loaded": _model is not None}


@app.post("/synthesize")
def synthesize(request: SynthesizeRequest) -> Response:
    started = time.monotonic()
    try:
        with _generation_lock:
            model = _load_model()
            wavs, sample_rate = model.generate_custom_voice(
                text=request.text,
                language=request.language,
                speaker=request.speaker.lower(),
                instruct=request.instruct or "",
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generando audio: {exc}") from exc

    waveform = wavs[0]
    buffer = io.BytesIO()
    sf.write(buffer, waveform, int(sample_rate), format="WAV", subtype="PCM_16")
    audio_bytes = buffer.getvalue()
    duration = len(waveform) / float(sample_rate)
    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration": f"{duration:.3f}",
            "X-Audio-Sample-Rate": str(int(sample_rate)),
            "X-Audio-Voice": request.speaker.lower(),
            "X-Generation-Time": f"{time.monotonic() - started:.3f}",
        },
    )


if __name__ == "__main__":
    uvicorn.run("tts_server:app", host=HOST, port=PORT, reload=False, workers=1)
