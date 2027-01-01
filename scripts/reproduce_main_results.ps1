$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "experiments.py") main @args
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
