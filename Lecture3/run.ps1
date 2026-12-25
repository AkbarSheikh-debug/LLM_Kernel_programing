# Compile and run the lecture demos.
#   .\run.ps1 1       run demo 01
#   .\run.ps1 all     run every demo in order
param([Parameter(Position = 0)][string]$Demo)

$demos = Get-ChildItem $PSScriptRoot -Filter *.cu | Sort-Object Name

if (-not $Demo) {
    Write-Host "Usage: .\run.ps1 <number | all>`n"
    $demos | ForEach-Object { Write-Host "  $($_.Name)" }
    return
}

if ($Demo -ne 'all') {
    $prefix = '{0:D2}_' -f [int]$Demo
    $demos = $demos | Where-Object { $_.Name.StartsWith($prefix) }
    if (-not $demos) { Write-Error "No demo number $Demo"; exit 1 }
}

. "$PSScriptRoot\setup-env.ps1"

$buildDir = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force $buildDir | Out-Null
$failed = @()

Push-Location $PSScriptRoot
foreach ($file in $demos) {
    $exe = "build\$($file.BaseName).exe"
    Write-Host "`n=== $($file.Name) ===" -ForegroundColor Cyan
    Write-Host "nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 $($file.Name) -o $exe" -ForegroundColor DarkGray
    nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 $file.Name -o $exe
    if ($LASTEXITCODE -ne 0) { $failed += $file.Name; continue }
    & ".\$exe"
    if ($LASTEXITCODE -ne 0) { $failed += $file.Name }
}
Pop-Location

if ($failed) {
    Write-Host "`nFAILED: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
