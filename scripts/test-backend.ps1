[CmdletBinding()]
param(
    [switch]$Media,
    [switch]$Cuda,
    [switch]$Model,
    [switch]$AnswerModel,
    [switch]$Scale,
    [switch]$ReviewScale
)

$ErrorActionPreference = 'Stop'
$testSettings = @{
    PEITHO_RUN_MEDIA_TESTS = [string][int]($Media -or $Cuda)
    PEITHO_RUN_CUDA_TESTS = [string][int]$Cuda.IsPresent
    PEITHO_RUN_MODEL_TESTS = [string][int]$Model.IsPresent
    PEITHO_RUN_ANSWER_MODEL_TESTS = [string][int]$AnswerModel.IsPresent
    PEITHO_RUN_VECTOR_SCALE = [string][int]$Scale.IsPresent
    PEITHO_RUN_REVIEW_SCALE = [string][int]($Scale -or $ReviewScale)
    HF_HUB_OFFLINE = '1'
}
$previousSettings = @{}
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($setting in $testSettings.GetEnumerator()) {
        $previousSettings[$setting.Key] = [Environment]::GetEnvironmentVariable($setting.Key, 'Process')
        [Environment]::SetEnvironmentVariable($setting.Key, $setting.Value, 'Process')
    }
    uv run --locked --no-sync python -m pytest -q -s
    if ($LASTEXITCODE -ne 0) { throw "Python backend tests failed with exit code $LASTEXITCODE." }
    node --test desktop/sidecar.test.cjs
    if ($LASTEXITCODE -ne 0) { throw "Electron sidecar tests failed with exit code $LASTEXITCODE." }
} finally {
    foreach ($setting in $previousSettings.GetEnumerator()) {
        [Environment]::SetEnvironmentVariable($setting.Key, $setting.Value, 'Process')
    }
    Pop-Location
}
