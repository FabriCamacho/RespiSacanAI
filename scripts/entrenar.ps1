# Inicia el entrenamiento de ConvNeXt
# Ejecutar: .\scripts\entrenar.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (Test-Path "venv\Scripts\Activate.ps1") {
    & ".\venv\Scripts\Activate.ps1"
}

Write-Host "Verificando entorno..." -ForegroundColor Cyan
python scripts/verificar_gpu.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nIniciando entrenamiento..." -ForegroundColor Green
Write-Host "Log en vivo: models\training_log.txt" -ForegroundColor Gray
Write-Host "Para ver el log mientras corre: Get-Content models\training_log.txt -Wait`n" -ForegroundColor Gray

python src/train.py
