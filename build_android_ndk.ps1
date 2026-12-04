$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $RootDir "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$SrcMain = Join-Path $RootDir "src\main.cpp"
$SrcCApi = Join-Path $RootDir "src\c_api.cpp"
$OutBin  = Join-Path $BuildDir "qtensor_ocr_arm64"
$OutSo   = Join-Path $BuildDir "libqtensor_ocr.so"
$NdkBase = Join-Path $env:LOCALAPPDATA "Android\Sdk\ndk"

if (-not (Test-Path $NdkBase)) {
    Write-Error "Android NDK directory not found at $NdkBase."
    exit 1
}

$ClangExe = Get-ChildItem -Path $NdkBase -Filter "clang++.exe" -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "toolchains\\llvm\\prebuilt\\windows-x86_64\\bin\\clang\+\+\.exe$" } |
    Sort-Object FullName -Descending |
    Select-Object -First 1

if (-not $ClangExe) {
    Write-Error "Could not find NDK clang++.exe under $NdkBase"
    exit 1
}

Write-Host "Using NDK compiler: $($ClangExe.FullName)"

$SrcFp16 = Join-Path $RootDir "src\ocr_text\qocr_fp16_arm64.cpp"
$ObjFp16 = Join-Path $BuildDir "qocr_fp16_arm64.o"

# 0. Dedicated ARMv8.2+FP16 kernel unit (invoked only when runtime CPU has FP16)
& $ClangExe.FullName `
    "--target=aarch64-linux-android26" `
    -O3 "-std=c++20" `
    "-march=armv8.2-a+fp16" `
    "-mtune=cortex-a76" `
    -fPIC -c `
    -I "$RootDir\src" `
    "$SrcFp16" `
    -o "$ObjFp16"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 1. Standalone ARM64 CLI (Universal ARMv8.0-A API 26 + Runtime FP16)
& $ClangExe.FullName `
    "--target=aarch64-linux-android26" `
    -O3 "-std=c++20" `
    "-march=armv8-a" `
    -DQTENSOR_HAS_RUNTIME_FP16 `
    -static-libstdc++ `
    -pthread -lm `
    -I "$RootDir\src" `
    -I "$RootDir\include" `
    "$SrcMain" `
    "$ObjFp16" `
    -o "$OutBin"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built ARM64 Android CLI: $OutBin"

# 2. Shared Library (.so) exposing include/qtensor_ocr.h
& $ClangExe.FullName `
    "--target=aarch64-linux-android26" `
    -O3 "-std=c++20" `
    "-march=armv8-a" `
    -DQTENSOR_HAS_RUNTIME_FP16 `
    -shared -fPIC -fvisibility=hidden `
    -static-libstdc++ `
    -pthread -lm `
    -I "$RootDir\src" `
    -I "$RootDir\include" `
    "$SrcCApi" `
    "$ObjFp16" `
    -o "$OutSo"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built ARM64 Android shared library: $OutSo"
