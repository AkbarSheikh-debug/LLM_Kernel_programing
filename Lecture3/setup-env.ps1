# Loads the Visual Studio C++ compiler (cl.exe) into the current terminal so nvcc works.
# Usage (note the leading dot):  . .\setup-env.ps1

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $env:PATH += ";$(Split-Path $vswhere)"
    $vsPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        Write-Error "Visual Studio C++ build tools not found."
        return
    }
    & "$vsPath\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
}
