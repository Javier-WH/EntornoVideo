param(
  [string]$ComfyRoot = "C:\AI\ComfyUI",
  [int]$Port = 8188
)

$ErrorActionPreference = "Stop"
$python = Join-Path $ComfyRoot "venv\Scripts\python.exe"
$main = Join-Path $ComfyRoot "main.py"
if (-not (Test-Path $python)) { throw "No existe $python" }
if (-not (Test-Path $main)) { throw "No existe $main" }
Write-Host "Iniciando ComfyUI en http://127.0.0.1:$Port ..."
& $python $main --listen 127.0.0.1 --port $Port
