param(
  [string]$InstallRoot = "C:\AI\Qwen3-TTS",
  [string]$PythonLauncher = "py"
)

$ErrorActionPreference = "Stop"
Remove-Item Env:CURL_CA_BUNDLE -ErrorAction SilentlyContinue

$venvPython = Join-Path $InstallRoot "venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
  Write-Host "Creando venv de Qwen3-TTS en $InstallRoot\venv ..."
  New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
  & $PythonLauncher -3.12 -m venv (Join-Path $InstallRoot "venv")
  if ($LASTEXITCODE -ne 0) { throw "No se pudo crear el venv" }
}

Write-Host "Instalando PyTorch CUDA 12.4 y dependencias de Qwen3-TTS..."
& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "No se pudo actualizar pip" }
& $venvPython -m pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw "No se pudo instalar PyTorch CUDA" }
& $venvPython -m pip install qwen-tts==0.1.1 transformers==4.57.3 accelerate==1.12.0 fastapi==0.168.1 uvicorn==0.57.0 soundfile==0.14.0 librosa==1.0.1
if ($LASTEXITCODE -ne 0) { throw "No se pudieron instalar dependencias de Qwen3-TTS" }

& $venvPython -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU')"
if ($LASTEXITCODE -ne 0) { throw "La verificación CUDA falló" }
Write-Host "Qwen3-TTS instalado/verificado en $venvPython"
