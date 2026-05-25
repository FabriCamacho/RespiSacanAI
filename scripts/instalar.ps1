# Instala dependencias y PyTorch con soporte GPU (RTX 5060 / sm_120)
# Ejecutar desde PowerShell en la raíz del proyecto:
#   .\scripts\instalar.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " RespiScan AI - Instalacion" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Entorno virtual (recomendado)
if (-not (Test-Path "venv")) {
    Write-Host "`nCreando entorno virtual..." -ForegroundColor Yellow
    python -m venv venv
}

Write-Host "Activando venv..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

Write-Host "`nActualizando pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

Write-Host "`nInstalando PyTorch nightly + CUDA 12.8 (RTX 50xx)..." -ForegroundColor Yellow
pip install -U --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

Write-Host "`nInstalando dependencias del proyecto..." -ForegroundColor Yellow
pip install -r requirements.txt

Write-Host "`nVerificando GPU..." -ForegroundColor Yellow
python scripts/verificar_gpu.py

Write-Host "`nInstalacion completada." -ForegroundColor Green
