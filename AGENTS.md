# Notas operativas para agentes

## Verificación rápida

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --dry-run
.\.venv\Scripts\python.exe scripts\verify_environment.py --services
```

## Servicios locales

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_comfyui.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_tts_server.ps1
```

- ComfyUI: `http://127.0.0.1:8188`
- Qwen3-TTS: `http://127.0.0.1:8880`

## Reglas de GPU

No ejecutar generación concurrente de imágenes/audio. El pipeline usa `temp/gpu.lock` y además llama a `/free` de ComfyUI tras la fase de imágenes antes de la fase TTS (`comfyui.free_after_images: true`).

## Problema específico de este Windows

`CURL_CA_BUNDLE` puede apuntar a `C:\Program Files\PostgreSQL\17\ssl\certs\ca-bundle.crt`, que no existe. Rompe pip y Hugging Face. Los scripts lo eliminan temporalmente; si aparece en otro proceso:

```powershell
Remove-Item Env:CURL_CA_BUNDLE -ErrorAction SilentlyContinue
```

## Notas de estilo

- Mantener el pipeline secuencial; no introducir threading/async para generación de imágenes o TTS.
- No subir `outputs/`, `temp/`, modelos ni secretos.
- Los índices de `shorts` en guiones son 1-based.
- ffmpeg atenúa aproximadamente 3 dB al convertir WAV mono a la pista estéreo que usa moviepy; `audio.narration.mono_decode_compensation_db` compensa ese efecto.
- Para comprobar nivel de audio de un MP4: `ffmpeg -i video.mp4 -af volumedetect -f null -`.
- Para una verificación rápida de montaje sin servicios: `.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --assemble-only --skip-shorts`.
