$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $AppDir
$BuildDir = Join-Path $AppDir "build"

$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk"
$BuildTools = Join-Path $SdkRoot "build-tools\36.0.0"
$PlatformJar = Join-Path $SdkRoot "platforms\android-34\android.jar"
$NdkClang = Join-Path $SdkRoot "ndk\27.3.13750724\toolchains\llvm\prebuilt\windows-x86_64\bin\clang++.exe"

$Aapt2 = Join-Path $BuildTools "aapt2.exe"
$D8 = Join-Path $BuildTools "d8.bat"
$ZipAlign = Join-Path $BuildTools "zipalign.exe"
$ApkSigner = Join-Path $BuildTools "apksigner.bat"

if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
$LibOutDir = "$BuildDir\apk_stage\lib\arm64-v8a"
New-Item -ItemType Directory -Path "$BuildDir\res_flat", "$BuildDir\gen", "$BuildDir\classes", "$BuildDir\dex", $LibOutDir | Out-Null

Write-Host "[1/6] Compiling ARM64 Native JNI Library (Universal ARMv8.0-A API 26 + Runtime FP16)..."
& $NdkClang `
    "--target=aarch64-linux-android26" `
    "-O3" "-std=c++20" `
    "-march=armv8.2-a+fp16" `
    "-mtune=cortex-a76" `
    "-fPIC" "-c" `
    "-I$RepoRoot\src" `
    "$RepoRoot\src\ocr_text\qocr_fp16_arm64.cpp" `
    "-o" "$BuildDir\qocr_fp16_arm64.o"
if ($LASTEXITCODE -ne 0) { throw "NDK FP16 kernel build failed" }

& $NdkClang `
    "--target=aarch64-linux-android26" `
    "-O3" "-std=c++20" `
    "-march=armv8-a" `
    "-DQTENSOR_HAS_RUNTIME_FP16" `
    "-shared" "-fPIC" `
    "-Wl,-z,max-page-size=16384" `
    "-static-libstdc++" `
    "-pthread" "-llog" "-lm" `
    "-I$RepoRoot\src" `
    "$AppDir\jni\qtensor_ocr_jni.cpp" `
    "$BuildDir\qocr_fp16_arm64.o" `
    "-o" "$LibOutDir\libqtensor_ocr_jni.so"
if ($LASTEXITCODE -ne 0) { throw "NDK JNI build failed" }

$SoKB = [math]::Round((Get-Item "$LibOutDir\libqtensor_ocr_jni.so").Length / 1024, 1)
Write-Host "     libqtensor_ocr_jni.so: $SoKB KB"

Write-Host "[2/6] Compiling Android Resources & Assets (aapt2)..."
& $Aapt2 compile --dir "$AppDir\res" -o "$BuildDir\res_flat\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

& $Aapt2 link `
    -I $PlatformJar `
    --manifest "$AppDir\AndroidManifest.xml" `
    --min-sdk-version 26 `
    --target-sdk-version 35 `
    -o "$BuildDir\base.apk" `
    --java "$BuildDir\gen" `
    "$BuildDir\res_flat\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "[3/6] Compiling Java Sources (javac)..."
$JavaFiles = Get-ChildItem -Recurse -Filter *.java "$AppDir\src", "$BuildDir\gen" | ForEach-Object { $_.FullName }
& javac -encoding UTF-8 --release 11 -cp $PlatformJar -d "$BuildDir\classes" @JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

Write-Host "[4/6] Converting Bytecode to DEX (d8)..."
& jar cf "$BuildDir\classes.jar" -C "$BuildDir\classes" .
if ($LASTEXITCODE -ne 0) { throw "jar classes failed" }
& $D8 --lib $PlatformJar --min-api 26 --output "$BuildDir\dex" "$BuildDir\classes.jar"
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "[5/6] Packaging DEX + Native Library + Assets into APK..."
Copy-Item "$BuildDir\base.apk" "$BuildDir\unsigned.apk"
Copy-Item "$BuildDir\dex\classes.dex" "$BuildDir\apk_stage\classes.dex"
if (Test-Path "$AppDir\assets") {
    Copy-Item -Recurse -Force "$AppDir\assets" "$BuildDir\apk_stage\assets"
}

Push-Location "$BuildDir\apk_stage"
if (Test-Path "$BuildDir\apk_stage\assets") {
    & jar uf "$BuildDir\unsigned.apk" "classes.dex" "lib/arm64-v8a/libqtensor_ocr_jni.so" "assets"
} else {
    & jar uf "$BuildDir\unsigned.apk" "classes.dex" "lib/arm64-v8a/libqtensor_ocr_jni.so"
}
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "jar package failed" }
Pop-Location

Write-Host "[6/6] Aligning & Signing QTensorOCR.apk..."
& $ZipAlign -f -P 16 4 "$BuildDir\unsigned.apk" "$BuildDir\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

$Keystore = Join-Path $AppDir "debug.keystore"
if (-not (Test-Path $Keystore)) {
    & keytool -genkeypair -v -keystore $Keystore -storepass android -alias qtensorocr -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=QTensorOCR, OU=Dev, O=QTensor, L=BKK, S=BKK, C=TH"
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

$OutApk = Join-Path $RepoRoot "QTensorOCR.apk"
& $ApkSigner sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $OutApk "$BuildDir\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

$SizeMB = [math]::Round((Get-Item $OutApk).Length / (1024 * 1024), 2)
Write-Host "Built & Signed APK successfully: $OutApk ($SizeMB MB)"
