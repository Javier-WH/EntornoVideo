param(
  [string]$QwenRoot = "C:\AI\Qwen3-TTS"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$python = Join-Path $QwenRoot "venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "No existe $python. Ejecuta scripts/install_qwen3_tts.ps1" }
$env:PYTHONIOENCODING = "utf-8"
Remove-Item Env:CURL_CA_BUNDLE -ErrorAction SilentlyContinue
Set-Location $repoRoot
Write-Host "Iniciando Qwen3-TTS REST en http://127.0.0.1:8880 ..."
& $python (Join-Path $repoRoot "tts_server.py")
