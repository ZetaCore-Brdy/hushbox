# One-time Zero-Dependency Windows setup:
# downloads DeepFilterNet 3 Windows binary (~25 MB) and portable ffmpeg.exe if not already on PATH.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $Root ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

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

Write-Host "Setup complete! Start with: .\start"
