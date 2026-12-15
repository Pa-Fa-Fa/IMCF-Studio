param(
    [switch]$Native,
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here ".venv\Scripts\python.exe"
$app = Join-Path $here "app.py"

if (-not (Test-Path $py)) {
    Write-Error "No se encontro el entorno virtual en $py"
}

$argsList = @($app, "--port", $Port)
if ($Native) {
    $argsList += "--native"
}

& $py @argsList
