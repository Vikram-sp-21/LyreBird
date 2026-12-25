# Build script for LyreBird multi-language acceleration engines (Java 17 + optional C/C++).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (Get-Command javac -ErrorAction SilentlyContinue) {
    Write-Host "[LyreBird] Compiling Java 17 JIT engine..." -ForegroundColor Cyan
    & javac -O "$here\LyreBirdEngine.java"
    Write-Host "[LyreBird] Built: $here\LyreBirdEngine.class" -ForegroundColor Green
} else {
    Write-Host "[LyreBird] javac not found; skipping Java engine." -ForegroundColor Yellow
}

if (Get-Command gcc -ErrorAction SilentlyContinue) {
    Write-Host "[LyreBird] Compiling C99 DSP kernel..." -ForegroundColor Cyan
    & gcc -O3 -shared -o "$here\lyrebird_dsp.dll" "$here\lyrebird_dsp.c" -lm
    Write-Host "[LyreBird] Built: $here\lyrebird_dsp.dll" -ForegroundColor Green
} elseif (Get-Command cl -ErrorAction SilentlyContinue) {
    Write-Host "[LyreBird] Compiling C99 DSP kernel with MSVC..." -ForegroundColor Cyan
    & cl /O2 /LD "$here\lyrebird_dsp.c" "/Fe:$here\lyrebird_dsp.dll"
} else {
    Write-Host "[LyreBird] No C compiler (gcc/cl) on PATH; Java 17 JIT + Python will run." -ForegroundColor DarkGray
}

if (Get-Command g++ -ErrorAction SilentlyContinue) {
    Write-Host "[LyreBird] Compiling C++17 vocoder kernel..." -ForegroundColor Cyan
    & g++ -O3 -std=c++17 -shared -o "$here\lyrebird_vocoder.dll" "$here\lyrebird_vocoder.cpp" -lm
    Write-Host "[LyreBird] Built: $here\lyrebird_vocoder.dll" -ForegroundColor Green
} elseif (Get-Command cl -ErrorAction SilentlyContinue) {
    Write-Host "[LyreBird] Compiling C++17 vocoder kernel with MSVC..." -ForegroundColor Cyan
    & cl /O2 /std:c++17 /LD "$here\lyrebird_vocoder.cpp" "/Fe:$here\lyrebird_vocoder.dll"
}
