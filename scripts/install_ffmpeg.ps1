param(
  [string]$PackageId = "Gyan.FFmpeg"
)

$ErrorActionPreference = "Stop"
Write-Host "Instalando ffmpeg con winget ($PackageId)..."
winget install --id $PackageId -e --silent --accept-package-agreements --accept-source-agreements --scope user

$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
  $candidate = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffmpeg-*full_build\bin\ffmpeg.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
  if ($candidate) { $ffmpeg = $candidate.FullName }
} else {
  $ffmpeg = $ffmpeg.Source
}

if (-not $ffmpeg) { throw "ffmpeg no quedó disponible tras la instalación" }
& $ffmpeg -version | Select-Object -First 1
Write-Host "ffmpeg verificado en: $ffmpeg"
Write-Host "Si el comando 'ffmpeg' no aparece en consolas ya abiertas, cierra y vuelve a abrir la terminal; el pipeline también localiza automáticamente la instalación de WinGet."
