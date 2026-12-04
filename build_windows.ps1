$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $RootDir "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$SrcMain = Join-Path $RootDir "src\main.cpp"
$OutExe  = Join-Path $BuildDir "qtensor_ocr.exe"

$SearchRoots = @(
    "C:\Program Files\Microsoft Visual Studio\2022",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022",
    "C:\Program Files\Microsoft Visual Studio\2019",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019"
)

$Vcvars = $null
foreach ($base in $SearchRoots) {
    if (Test-Path $base) {
        $found = Get-ChildItem -Path $base -Filter "vcvars64.bat" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            $Vcvars = $found.FullName
            break
        }
    }
}

if (-not $Vcvars) {
    Write-Error "Could not find vcvars64.bat in Visual Studio 2022/2019 directories."
    exit 1
}

Write-Host "Using MSVC environment: $Vcvars"
$cmd = "`"$Vcvars`" && cl.exe /nologo /O2 /arch:AVX2 /std:c++20 /EHsc /I `"$RootDir\src`" /I `"$RootDir\include`" /Fo`"$BuildDir\main.obj`" `"$SrcMain`" /Fe:`"$OutExe`""
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "Built Windows CLI: $OutExe"
