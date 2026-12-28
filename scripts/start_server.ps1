$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    & (Join-Path $RepoRoot ".venv-train\Scripts\python.exe") (Join-Path $RepoRoot "scripts\run_server.py") @args
} finally {
    Pop-Location
}
