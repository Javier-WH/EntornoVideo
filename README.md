# Entorno local de producción de videos documentales

Pipeline modular en Windows 11 para producir documentales en español con:

- **ComfyUI** local y `qwen_image_2.1_int8_convrot.safetensors` para imágenes.
- **Qwen3-TTS** local (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`) para narración.
- **matplotlib/cartopy** para mapas configurables.
- **moviepy + ffmpeg** para montaje horizontal y Shorts verticales.
- Orquestación estrictamente secuencial para una **RTX 4070 Ti SUPER de 16 GB**.

El objetivo es que el repositorio sea reutilizable: en proyectos futuros basta hacer `git pull`, preparar un guion JSON/YAML y ejecutar el pipeline.

## Estructura

```text
config/
  pipeline.yaml          # endpoints, resolución, FPS, ffmpeg, reglas y Shorts
  voices.yaml            # catálogo de voces e instrucciones de narración
  maps.yaml              # estilo, regiones y salida de mapas
orchestrator/
  gpu_lock.py            # lock exclusivo interproceso de GPU
  progress.py            # estado por escena para reanudar guiones largos
  script_loader.py       # parser JSON/YAML, escenas y marcas de Shorts
  run_pipeline.py        # orquestador secuencial completo
skills/
  audio_utils.py         # medición y normalización RMS/pico de narración
  maps_skill.py          # generación de mapas
  images_skill.py        # cliente síncrono de ComfyUI
  tts_skill.py           # cliente síncrono de Qwen3-TTS
  video_assembler.py     # montaje con moviepy/ffmpeg
workflows/
  qwen_image_api.json    # workflow ComfyUI en formato API
scripts/
  sample_guion.json      # guion de ejemplo con Shorts
  install_ffmpeg.ps1
  install_qwen3_tts.ps1
  start_comfyui.ps1
  start_tts_server.ps1
  verify_environment.py
tts_server.py            # FastAPI en 127.0.0.1:8880
requirements.txt         # dependencias del pipeline
requirements-tts.txt     # referencia fija del entorno Qwen3-TTS
```

`outputs/` y `temp/` están ignorados por git para no subir videos, audios, mapas ni cachés.

## Requisitos previos

1. Windows 11 actualizado.
2. GPU NVIDIA RTX 4070 Ti SUPER con drivers recientes.
3. Python 3.12 instalado y accesible como `py -3.12`.
4. Git.
5. winget.
6. ComfyUI local en `C:\AI\ComfyUI`.
7. Qwen3-TTS local en `C:\AI\Qwen3-TTS`.

Las rutas `C:\AI\...` son configurables en los scripts, pero se recomienda mantenerlas para reproducibilidad.

## Instalación desde cero

### 1. Clonar este repositorio

```powershell
git clone <URL-de-tu-repo> D:\JavierWorkSpace\EntornoVideo
cd D:\JavierWorkSpace\EntornoVideo
```

### 2. Instalar ffmpeg

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_ffmpeg.ps1
```

Verificación:

```powershell
ffmpeg -version
ffprobe -version
```

Si una consola ya abierta no reconoce `ffmpeg`, ciérrala y abre otra. El pipeline también localiza automáticamente la instalación de WinGet en `%LOCALAPPDATA%\Microsoft\WinGet\Packages`.

### 3. Crear el entorno Python del pipeline

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nota: en algunos Windows con PostgreSQL puede existir un `CURL_CA_BUNDLE` roto que haga fallar pip. Los scripts de instalación lo eliminan temporalmente de su proceso. Si instalas manualmente, ejecuta antes:

```powershell
Remove-Item Env:CURL_CA_BUNDLE -ErrorAction SilentlyContinue
```

### 4. Instalar o verificar ComfyUI

Instalación base recomendada:

```powershell
mkdir C:\AI -Force
cd C:\AI
git clone https://github.com/comfyanonymous/ComfyUI.git ComfyUI
cd ComfyUI
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Coloca estos archivos en las carpetas indicadas:

```text
C:\AI\ComfyUI\models\diffusion_models\qwen_image_2.1_int8_convrot.safetensors
C:\AI\ComfyUI\models\text_encoders\qwen3vl_8b_w4a8.safetensors
C:\AI\ComfyUI\models\vae\qwen_image_2.1_vae_bf16.safetensors
```

Puedes descargarlos desde el repositorio oficial de Hugging Face `Comfy-Org/Qwen-Image-2.1` o mediante tu flujo habitual de ComfyUI. No se incluyen en git por su tamaño.

`workflows/qwen_image_api.json` ya está incluido en este repositorio en formato API de ComfyUI. Está configurado para:

- `steps: 20`
- `BasicScheduler` (`scheduler` interno `simple`)
- `cfg: 3.8` (rango recomendado 3.5-4.0)
- `sampler: euler`
- resolución base de imagen `1344x768`

Si necesitas regenerar el workflow desde la interfaz de ComfyUI, exporta específicamente el **formato API**, no el JSON visual de la interfaz, y reemplaza `workflows/qwen_image_api.json`. Los nodos esperados son: `UNETLoader`, `CLIPLoader`, `VAELoader`, `TextEncodeQwenImage21`, `EmptyLatentImage`, `RandomNoise`, `KSamplerSelect`, `QwenImage21Cache`, `CFGGuider`, `BasicScheduler`, `SamplerCustomAdvanced`, `VAEDecode` y `SaveImage`.

### 5. Instalar o verificar Qwen3-TTS

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_qwen3_tts.ps1
```

El script es idempotente y realiza:

1. Creación de `C:\AI\Qwen3-TTS\venv` si no existe.
2. Instalación de `torch==2.6.0+cu124` y `torchaudio==2.6.0+cu124` desde el índice CUDA 12.4 de PyTorch.
3. Instalación de `qwen-tts==0.1.1`, FastAPI, Uvicorn, soundfile y dependencias.
4. Verificación explícita de CUDA y de la GPU.

El servidor usa `cuda:0` y el modelo:

```text
Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

### 6. Verificar todo el entorno

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py --services
```

Debe informar `errores=0`. Si los servicios están apagados verás avisos, no errores.

## Arranque de servicios

Abre dos terminales independientes.

Terminal 1, ComfyUI:

```powershell
cd D:\JavierWorkSpace\EntornoVideo
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_comfyui.ps1
```

Terminal 2, Qwen3-TTS:

```powershell
cd D:\JavierWorkSpace\EntornoVideo
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_tts_server.ps1
```

Comprobaciones:

```powershell
curl http://127.0.0.1:8188/system_stats
curl http://127.0.0.1:8880/health
curl http://127.0.0.1:8880/voices
```

Endpoint TTS principal:

```text
POST http://127.0.0.1:8880/synthesize
```

Ejemplo de payload:

```json
{
  "text": "En el corazón de la antigua Roma...",
  "speaker": "eric",
  "language": "spanish",
  "instruct": "Narración documental dinámica, clara y firme, con ritmo ágil."
}
```

## Ejecutar el pipeline

Validar el guion sin generar nada:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --dry-run
```

Generación completa:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json
```

Reutilizar assets ya generados y solo montar:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --assemble-only
```

Regenerar solo imágenes o audios:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --force-images
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --force-audio
```

Omitir Shorts:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --skip-shorts
```

## Orden obligatorio y protección de VRAM

El pipeline ejecuta las fases en este orden:

1. Mapas (CPU).
2. Imágenes, una a una, mediante ComfyUI.
3. Audios, uno a uno, mediante Qwen3-TTS.
4. Preparación local de SFX procedurales libres de derechos.
5. Ensamblaje del video principal.
6. Ensamblaje secuencial de Shorts.

`orchestrator/gpu_lock.py` crea un lock interproceso en `temp/gpu.lock`. El lock se mantiene durante todas las fases GPU de imágenes y TTS para impedir que otro proceso genere imágenes mientras este genera audio, o viceversa.

Cuando `comfyui.free_after_images` está en `true`, el orquestador llama al endpoint `/free` de ComfyUI al terminar las imágenes y antes de los audios. En la verificación local esto redujo la VRAM de aproximadamente 11,2 GB a 6,2 GB, manteniendo margen para Qwen3-TTS.

No uses ejecuciones paralelas del pipeline contra la misma GPU. El lock las serializa, pero el flujo recomendado es un solo proceso activo.

## Formato del guion

Ver `scripts/sample_guion.json`. Cada escena admite:

```json
{
  "id": "senado-en-sesion",
  "type": "image",
  "narration": "Texto narrado en español.",
  "visual_prompt": "Prompt visual en inglés para ComfyUI",
  "voice": "eric",
  "instruct": "Instrucción opcional específica de voz",
  "seed": 447606998,
  "focus": { "x": 0.5, "y": 0.45 }
}
```

Para mapas:

```json
{
  "id": "mapa-mediterraneo",
  "type": "map",
  "narration": "Texto narrado.",
  "map": {
    "region": "mediterranean",
    "title": "El Mediterráneo romano",
    "labels": [
      { "name": "Roma", "lat": 41.9028, "lon": 12.4964, "year": "509 a. C." }
    ],
    "routes": [
      { "name": "Ruta", "points": [[41.9028, 12.4964], [36.8528, 10.3233]] }
    ]
  }
}
```

También se admite un guion narrativo simple en `narrative` o `script`; se divide en escenas por párrafos o encabezados `Escena N`.

### Esquema extendido por `defaults` y escenas anidadas

El loader también admite guiones de producción con `project_id`, `resolution`, `fps`, `defaults` y campos anidados por escena:

```json
{
  "project_id": "mi_proyecto_01",
  "resolution": [1920, 1080],
  "fps": 30,
  "defaults": {
    "voice": {"speaker": "eric", "language": "spanish", "instruct": "..."},
    "visual_style": {"style_prompt": "...", "steps": 20, "cfg": 3.7},
    "camera": {"pan": {"mode": "slow_zoom_in", "zoom_start": 1.0, "zoom_end": 1.1}},
    "sfx": {"enabled": true, "license_filter": "CC0_or_royalty_free", "volume": 0.18}
  },
  "scenes": [
    {
      "id": "sc_01",
      "text": "Texto narrado.",
      "audio": {"speaker": "eric", "instruct": "...", "pause_after_sec": 0.25},
      "visual": {"type": "image", "prompt": "...", "negative_prompt": "..."},
      "camera": {"pan": {"mode": "slow_pan_right", "zoom_start": 1.0, "zoom_end": 1.12}},
      "sfx": [{"cue": "mountain_wind_light", "at_sec": 0.0, "volume": 0.15}]
    }
  ]
}
```

Notas de interpretación:

- `audio` tiene prioridad sobre `defaults.voice`; `visual` sobre `defaults.visual_style`; `camera` se fusiona con `defaults.camera`.
- `speed`, `energy`, `tone` y `emphasis_words` se incorporan al `instruct` porque la API local de Qwen3-TTS expresa esas variaciones por instrucción.
- `pause_after_sec` no altera el WAV: extiende la escena con silencio durante el montaje.
- `visual.type: "map"` usa `visual.map_config`; `visual.type: "image"` usa `visual.prompt` y `visual.negative_prompt`.
- Los `sfx` sin archivo local se sintetizan proceduralmente en `assets/sfx`. Son audio original generado localmente y libre de derechos; no se descargan automáticamente fuentes externas ambiguas.
- `camera.pan` admite `slow_pan_right`, `slow_pan_left`, `slow_zoom_in` y `slow_zoom_out`, con `zoom_start`, `zoom_end` y easing `linear`, `ease_in`, `ease_out` o `ease_in_out`.
- `camera.transition: "crossfade"` aplica transición visual con la duración de `transition_duration_sec`.

## Movimiento de cámara suave

El montaje usa transformaciones afines en coma flotante con remuestreo bicúbico. No recorta la imagen en coordenadas enteras por frame, evitando el temblor producido por redondeos de píxel y por cambios bruscos de tamaño de recorte. La trayectoria de paneo se calcula con el recorte más restrictivo de la escena para no chocar con los bordes a mitad del movimiento.

Configuración en `config/pipeline.yaml`:

```yaml
video:
  camera:
    backend: auto             # auto usa OpenCV si está instalado; pil fuerza el fallback
    render_scale: 1.25        # sobremuestreo; 1.0 máxima velocidad
    resampling: bicubic       # bicubic, bilinear, nearest o lanczos
    crop_margin: 0.04         # margen de seguridad dentro del área útil de recorte
    pan_travel: 0.65          # fracción máxima del recorrido horizontal disponible
    zoom_interpolation: exponential  # exponential o linear
```

`opencv-python-headless` está fijado en `requirements.txt` y acelera la transformación de cámara en una o dos órdenes de magnitud respecto al fallback de Pillow. Para documentales largos, `render_scale: 1.0` reduce el coste de CPU; valores entre `1.15` y `1.25` priorizan suavidad visual.

## Normalización de narración y SFX

La narración se normaliza de forma lineal sin compresión ni distorsión intencionada. Se conserva el WAV original en `assets/audio/` y se crea una copia normalizada en `assets/audio_normalized/` que es la que entra al montaje.

```yaml
audio:
  narration:
    enabled: true
    target_rms_db: -20.0
    peak_ceiling_db: -1.5
    max_gain_db: 14.0
    max_attenuation_db: 12.0
    mono_decode_compensation_db: 3.0103
  sfx_volume_scale: 0.8
```

`target_rms_db` da presencia a la voz; `peak_ceiling_db` limita el pico para evitar saturación. Si la ganancia necesaria haría superar ese techo, el pipeline usa una ganancia menor. `mono_decode_compensation_db` compensa la atenuación de aproximadamente 3 dB que ffmpeg aplica al convertir narración mono a la pista estéreo usada por moviepy. `sfx_volume_scale` mantiene los efectos en segundo plano respecto a la narración.

## Extracción automática de Shorts

Hay dos mecanismos, combinables.

### 1. Arreglo superior `shorts`

```json
"shorts": [
  {
    "short_id": "short_01_senado",
    "title": "El Senado que cambió Roma",
    "scenes": [1, 3],
    "order": 1,
    "resolution": [1080, 1920],
    "crop_strategy": "smart_center_pan"
  }
]
```

Los índices son **1-based**. También puedes usar:

```json
"scene_range": [1, 3]
```

o referencias por id:

```json
"scene_ids": ["senado-en-sesion", "legion-en-la-frontera"]
```

### 2. Marcas por escena

```json
"short": {
  "include": true,
  "slug": "mediterraneo-romano",
  "title": "El Mediterráneo en manos de Roma",
  "order": 2
}
```

Formas abreviadas válidas:

```json
"short": true
```

o

```json
"short": "slug-del-short"
```

También se admite `short_tags: ["short_01"]` por escena, útil cuando el arreglo superior `shorts` ya define título, resolución y estrategia.

Los Shorts se generan **después** del video principal, con resolución por defecto `1080x1920`. Reutilizan los `.wav`, imágenes, mapas y SFX ya creados; no vuelven a llamar a ComfyUI ni a Qwen3-TTS.

La estrategia vertical por defecto es `smart_center_crop`, implementada como recorte de cobertura centrado con soporte de `focus` por escena. `smart_center_pan` además aplica un paneo horizontal suave cuando la escena no define ya `camera.pan`. Alternativas en `config/pipeline.yaml`: `center_crop`, `cover`, `contain` y `blur_pad`.

## Guiones largos y reanudación

El orquestador escribe `assets/manifests/generation_state.json` y lo actualiza tras cada fase de cada escena: mapa, imagen, audio, audio normalizado y SFX. Sirve para saber qué escena estaba en curso, cuál falló y qué archivos ya son reutilizables en guiones con decenas de escenas.

Al relanzar el mismo guion:

- Los mapas, imágenes y WAV válidos ya existentes se reutilizan.
- Los archivos corruptos o truncados se vuelven a generar aunque no uses `--force-*`.
- ComfyUI solo se exige si realmente falta alguna imagen por generar.
- Qwen3-TTS solo se exige si realmente falta algún audio por generar.
- La ejecución sigue siendo estrictamente secuencial: todas las imágenes pendientes una a una, después todos los audios pendientes uno a uno, siempre dentro del lock exclusivo de GPU.

El ensamblado de crossfade evita la composición anidada de clips; cada frame se calcula a partir de una o dos escenas como máximo. Esto evita la desaceleración progresiva que aparecía al acumular muchas escenas y es importante para documentales de 20 minutos o más. Aun así, el render sigue siendo un proceso de CPU intensivo; para maximizar velocidad usa `video.camera.render_scale: 1.0`.

## Salidas

Para un guion dentro del repositorio con `slug: roma-senado`:

```text
outputs/roma-senado/
  video_final.mp4
  pipeline_manifest.json
  assets/
    images/
    maps/
    audio/
    audio_normalized/
    sfx/
    frames/
    frames_shorts/
    manifests/
      generation_state.json
outputs/shorts/
  roma-senado_senado-que-cambio-roma.mp4
```

Con `project.output_mode: auto`, si el guion está fuera del repositorio, las salidas se crean automáticamente junto al guion. Por ejemplo, para `D:\CanalYoutube\Roma_01\Guion.json`:

```text
D:\CanalYoutube\Roma_01\
  output\roma-historia-01\
    video_final.mp4
    pipeline_manifest.json
    assets\
  shorts\
    roma-historia-01_short-01-....mp4
```

Se puede forzar otra ubicación sin cambiar el guion:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline D:\CanalYoutube\Roma_01\Guion.json `
  --output-root D:\CanalYoutube\Roma_01\output `
  --shorts-output-dir D:\CanalYoutube\Roma_01\shorts
```

## Flujo recomendado con GitHub

Primera subida:

```powershell
git init
git add .
git commit -m "Entorno modular de producción documental"
git remote add origin <URL-de-tu-repo>
git push -u origin main
```

En futuros proyectos o máquinas:

```powershell
git pull
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

Después solo cambia o copia el guion:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline ruta\mi_nuevo_guion.json
```

## Pruebas y verificación

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m orchestrator.run_pipeline scripts\sample_guion.json --dry-run
.\.venv\Scripts\python.exe scripts\verify_environment.py --services
```

## Solución de problemas

- **`ffmpeg` no se reconoce**: abre una terminal nueva o ejecuta `scripts/install_ffmpeg.ps1`; el verificador muestra la ruta exacta encontrada.
- **pip falla con un CA de PostgreSQL**: elimina temporalmente `CURL_CA_BUNDLE` como se indica en la instalación.
- **ComfyUI no responde**: arranca `scripts/start_comfyui.ps1` y espera a que muestre el servidor en 8188.
- **Qwen3-TTS no responde**: arranca `scripts/start_tts_server.ps1`; el servidor usa carga perezosa para no ocupar VRAM durante la fase de imágenes, así que la primera síntesis puede tardar y puede descargar pesos de Hugging Face.
- **CUDA no disponible en Qwen3-TTS**: reejecuta `scripts/install_qwen3_tts.ps1` y revisa drivers NVIDIA.
- **Validación de workflow ComfyUI**: confirma que `workflows/qwen_image_api.json` es formato API y que los tres `.safetensors` están en sus carpetas exactas.
- **VRAM alta**: cierra procesos Python/ComfyUI duplicados y no ejecutes dos pipelines a la vez. El pipeline ya serializa imágenes y audios.
