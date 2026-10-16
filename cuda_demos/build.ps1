# Build the five CUDA demos. Requires nvcc and the Visual Studio x64 tools.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    Write-Error "vcvars64.bat was not found. Install the MSVC x64 toolset or edit this script."
}
$out = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$demos = @(
    "particle_fountain",
    "reaction_diffusion",
    "traffic_ring",
    "ant_colony",
    "tower_defense"
)
foreach ($demo in $demos) {
    Write-Host "Building $demo"
    $src = Join-Path $root "$demo.cu"
    $exe = Join-Path $out "$demo.exe"
    cmd /c "`"$vcvars`" >nul && nvcc -O3 -std=c++17 -arch=native -I `"$root`" -o `"$exe`" `"$src`""
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
Write-Host "Binaries are in $out"
Write-Host "Example: .\build\reaction_diffusion.exe --steps 100"
