$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "experiments.py") ablation @args
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
