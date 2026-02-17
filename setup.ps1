param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH. Install Python 3.10+ and retry."
}

python -m venv .venv
$pythonExe = Join-Path ".venv\Scripts" "python.exe"

& $pythonExe -m pip install --upgrade pip

if ($CpuOnly) {
    & $pythonExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
} else {
    & $pythonExe -m pip install torch torchvision
}

& $pythonExe -m pip install -r requirements.txt

Write-Host "Setup complete."
Write-Host "Activate the venv with: .\.venv\Scripts\Activate.ps1"
