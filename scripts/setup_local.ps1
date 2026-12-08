# One-time Zero-Docker Windows setup: creates .venv, installs lightweight local deps,
# downloads DeepFilterNet 3 Windows binary, and downloads portable ffmpeg.exe into .local/bin.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$BinDir = Join-Path $Root ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating Python virtual environment (.venv)..."
    python -m venv (Join-Path $Root ".venv")
}

Write-Host "Installing lightweight local Python dependencies..."
& $VenvPy -m pip install --quiet --upgrade pip
& $VenvPy -m pip install --quiet fastapi "uvicorn[standard]" numpy soundfile pydantic-settings

$DfExe = Join-Path $BinDir "deep-filter.exe"
if (-not (Test-Path $DfExe)) {
    Write-Host "Downloading DeepFilterNet 3 Windows binary (~25 MB)..."
    curl.exe -fsSL "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-pc-windows-msvc.exe" -o $DfExe
}

$FfmpegExe = Join-Path $BinDir "ffmpeg.exe"
if (-not (Test-Path $FfmpegExe)) {
    $sysFfmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($sysFfmpeg) {
        Write-Host "Using system FFmpeg at $($sysFfmpeg.Source)"
    } else {
        Write-Host "Downloading portable ffmpeg.exe for Windows (GitHub CDN)..."
        $zipPath = Join-Path $Root ".local\ffmpeg.zip"
        $extractDir = Join-Path $Root ".local\ffmpeg_tmp"
        curl.exe -fsSL "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip" -o $zipPath
        Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
        Get-ChildItem -Path $extractDir -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1 | Copy-Item -Destination $FfmpegExe
        Remove-Item -Recurse -Force $zipPath, $extractDir
    }
}

Write-Host "Setup complete! Start with: .\.venv\Scripts\python.exe -m apps.local_app"
