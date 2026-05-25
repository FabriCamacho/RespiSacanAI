# Prueba rápida de la API RespiScan AI
# Uso: .\scripts\probar_api.ps1
# Requiere API en ejecución: uvicorn api.main:app --host 127.0.0.1 --port 8000

$BaseUrl = "http://127.0.0.1:8000"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Write-Host "=== Health ===" -ForegroundColor Cyan
try {
    $health = Invoke-RestMethod -Uri "$BaseUrl/health"
    $health | ConvertTo-Json
} catch {
    Write-Host "ERROR: La API no está corriendo. Inicia con:" -ForegroundColor Red
    Write-Host "  uvicorn api.main:app --host 127.0.0.1 --port 8000"
    exit 1
}

$img = Get-ChildItem "$ProjectRoot\dataset\archive\test\normal\*.jpg" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $img) {
    Write-Host "No hay imagen de prueba en dataset/archive/test/normal/"
    exit 0
}

Write-Host "`n=== Predict ($($img.Name)) ===" -ForegroundColor Cyan
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if ($curl) {
    curl.exe -s -X POST "$BaseUrl/predict" -F "file=@$($img.FullName)"
    Write-Host ""
} else {
    & "$ProjectRoot\venv\Scripts\python.exe" -c @"
import requests
r = requests.post('$BaseUrl/predict', files={'file': open(r'$($img.FullName)', 'rb')})
print(r.json())
"@
}
