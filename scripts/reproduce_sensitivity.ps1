$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "experiments.py") sensitivity @args
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
