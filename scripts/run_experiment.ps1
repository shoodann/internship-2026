<# Run the CRUXEval-O comparison on one CUDA GPU. #>
param(
    [ValidateSet("Setup", "Smoke", "Full")][string]$Stage = "Smoke",
    [string]$Model = "Qwen/Qwen3-8B",
    [ValidateRange(1, 800)][int]$Samples = 800,
    [ValidateRange(1, 1000)][int]$LatentSteps = 20,
    [ValidateRange(1, 32768)][int]$MaxNewTokens = 4096,
    [int]$Seed = 67,
    [ValidateSet("baseline", "text_mas", "latent_mas", "latent_mas_direct")]
    [string[]]$Methods = @("baseline", "text_mas", "latent_mas", "latent_mas_direct"),
    [string]$OutputRoot = "",
    [string]$Python = ".\.venv-cuda\Scripts\python.exe",
    [switch]$LegacyWindows
)

$ErrorActionPreference = "Stop"
if (-not $LegacyWindows) {
    throw "OLD Windows/8B runner blocked. Current experiment runs inside WSL: bash scripts/mixed_wsl.sh check, then ready, then full. Read README.md. Use -LegacyWindows only to intentionally resume the archived Windows experiment."
}
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Checked {
    param([string]$Executable, [string[]]$CommandArgs)
    & $Executable @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($CommandArgs -join ' ')"
    }
}

Invoke-Checked -Executable "git" -CommandArgs @("lfs", "version")
Invoke-Checked -Executable "git" -CommandArgs @("lfs", "install", "--local")

if ($Stage -eq "Setup") {
    if (-not (Test-Path -LiteralPath $Python)) {
        if ($Python -ne ".\.venv-cuda\Scripts\python.exe") {
            throw "Custom Python not found: $Python"
        }
        Invoke-Checked -Executable "py" -CommandArgs @("-3.12", "-m", "venv", ".venv-cuda")
    }
    Invoke-Checked -Executable $Python -CommandArgs @("-m", "pip", "install", "-r", "requirements.txt")
    Invoke-Checked -Executable $Python -CommandArgs @("-m", "pip", "check")
    Invoke-Checked -Executable $Python -CommandArgs @("scripts/setup_official_latentmas.py")
    # verify_setup loads from the local cache, so download the selected model first.
    $env:HF_HUB_DISABLE_XET = "1"
    $Hf = Join-Path (Split-Path $Python -Parent) "hf.exe"
    Invoke-Checked -Executable $Hf -CommandArgs @("download", $Model, "--max-workers", "4")
    Invoke-Checked -Executable $Python -CommandArgs @("scripts/verify_setup.py", "--model", $Model)
    Write-Host "Setup complete. Next: .\scripts\run_experiment.ps1 -Stage Smoke"
    return
}

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found. Run -Stage Setup first." }
Invoke-Checked -Executable $Python -CommandArgs @("-m", "pip", "check")
Invoke-Checked -Executable $Python -CommandArgs @("scripts/verify_setup.py", "--skip-model-test")
if (-not (Test-Path "external/LatentMAS/models.py")) {
    throw "LatentMAS is missing. Run -Stage Setup first."
}

$Count = if ($Stage -eq "Smoke") { 1 } else { $Samples }
$SelectionSamples = 800
if (-not $OutputRoot) {
    $ModelTag = ($Model -split '/')[-1].ToLower() -replace '[^a-z0-9.-]', '-'
    $OutputRoot = "experiments/cruxeval-o-$ModelTag-mentor-$($Stage.ToLower())-n$Samples-s$LatentSteps-t$MaxNewTokens-seed$Seed-four-conditions"
}
if ($Stage -eq "Smoke") { $OutputRoot += "-check-v2" }
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
& $Python -m pip freeze | Out-File (Join-Path $OutputRoot "environment.txt") -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw "Could not record Python environment." }
Write-Host "$Model | $Count questions x $($Methods.Count) methods | $LatentSteps latent steps | output: $OutputRoot"

# Keep earlier GPU traces when resuming a run.
$GpuMonitor = $null
try {
    $GpuLog = Join-Path $OutputRoot ("gpu-" + (Get-Date -Format "yyyyMMdd-HHmmss-fff") + ".csv")
    $GpuMonitor = Start-Process -FilePath "nvidia-smi" -ArgumentList @(
        "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv", "-l", "2"
    ) -RedirectStandardOutput $GpuLog -WindowStyle Hidden -PassThru
    foreach ($Method in $Methods) {
        $RunnerMethod = if ($Method -eq "latent_mas_direct") { "latent_mas" } else { $Method }
        Write-Host "Starting condition: $Method"
        $RunArgs = @(
            "-u", "-m", "latentmas_official.run",
            "--benchmark", "cruxeval_o", "--method", $RunnerMethod,
            "--model", $Model, "--samples", $Count,
            "--selection-samples", $SelectionSamples, "--seed", $Seed,
            "--max-new-tokens", $MaxNewTokens, "--latent-steps", $LatentSteps,
            "--temperature", "0.6", "--top-p", "0.95",
            "--manual-scoring", "--capture-diagnostics",
            "--output", "$OutputRoot/$Method"
        )
        if ($RunnerMethod -eq "latent_mas") {
            $RunArgs += "--latent-space-realign"
            if ($Method -eq "latent_mas_direct") { $RunArgs += "--direct-latent-final" }
        }
        Invoke-Checked -Executable $Python -CommandArgs $RunArgs
    }
} finally {
    if ($GpuMonitor -and -not $GpuMonitor.HasExited) { Stop-Process -Id $GpuMonitor.Id }
}
$CheckArgs = @("scripts/check_experiment.py", "--input", $OutputRoot, "--samples", $Count, "--methods") + $Methods
Invoke-Checked -Executable $Python -CommandArgs $CheckArgs
if ($Stage -eq "Smoke") {
    Write-Host "SMOKE PASSED: environment, all selected conditions, saved results and diagnostics checked."
    Write-Host "You can start the full experiment with:"
    Write-Host ".\scripts\run_experiment.ps1 -Stage Full -Model '$Model' -Samples $Samples -LatentSteps $LatentSteps -MaxNewTokens $MaxNewTokens -Seed $Seed -Methods $($Methods -join ',') -Python '$Python'"
} else {
    Write-Host "FULL COMPLETED AND CHECKED. Results: $OutputRoot"
    Write-Host "Next: follow the README result push steps."
}
Write-Host "Results folder: $OutputRoot"
