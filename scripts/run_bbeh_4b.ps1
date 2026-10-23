<#
Runs the official BBEH comparison with Qwen3-4B and manual grading. Smoke evaluates the first three questions from the fixed balanced 25-question selection; Full evaluates all 25. Diagnostics and alignment plots are saved with each run.
#>
param(
    [ValidateSet("Smoke", "Full")][string]$Stage = "Smoke",
    [string]$Python = ".\.venv-cuda\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$samples = if ($Stage -eq "Smoke") { 3 } else { 25 }
$root = if ($Stage -eq "Smoke") { "experiments/bbeh-qwen3-4b-smoke-001" } else { "experiments/bbeh-qwen3-4b-full-001" }
$methods = @("baseline", "text_mas", "latent_mas")
Write-Host "BBEH $Stage : $samples questions x 3 methods, 4096 tokens per text generation"
Write-Host "Answers are saved for manual grading. Output: $root"

New-Item -ItemType Directory -Force -Path $root | Out-Null
$gpuMonitor = Start-Process -FilePath "nvidia-smi" -ArgumentList @("--query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw", "--format=csv", "-l", "2") -RedirectStandardOutput (Join-Path $root "gpu-utilization.csv") -WindowStyle Hidden -PassThru
try {
foreach ($method in $methods) {
    Write-Host "Starting $method"
    $arguments = @(
        "-u", "-m", "latentmas_official.run",
        "--benchmark", "bbeh", "--method", $method,
        "--model", "Qwen/Qwen3-4B", "--samples", $samples,
        "--selection-samples", "25", "--seed", "67",
        "--max-new-tokens", "4096", "--latent-steps", "10",
        "--manual-scoring", "--capture-diagnostics",
        "--output", "$root/$method"
    )
    if ($method -eq "latent_mas") {
        $arguments += "--latent-space-realign"
    }
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { throw "$method failed. Fix the error and rerun this command to resume." }
}
} finally {
    if ($gpuMonitor -and -not $gpuMonitor.HasExited) { Stop-Process -Id $gpuMonitor.Id }
}
Write-Host "Completed: $root"
Write-Host "Inspect results.jsonl, summary.csv and latent_mas/activations/alignment_distributions.png"
if ($Stage -eq "Smoke") {
    Write-Host "After reviewing all three methods, run: .\scripts\run_bbeh_4b.ps1 -Stage Full"
}
