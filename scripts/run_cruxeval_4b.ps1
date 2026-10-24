<#
Runs official methods on a fixed random CRUXEval-O subset with Qwen3-4B. Smoke uses the first three of the same 200 questions used by Full. Answers are graded manually; activation, TTFT, token, time and GPU diagnostics are saved.
#>
param(
    [ValidateSet("Smoke", "Full")][string]$Stage = "Smoke",
    [string]$Python = ".\.venv-cuda\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$samples = if ($Stage -eq "Smoke") { 3 } else { 200 }
$root = if ($Stage -eq "Smoke") { "experiments/cruxeval-o-qwen3-4b-smoke-002" } else { "experiments/cruxeval-o-qwen3-4b-full-002" }
$methods = @("baseline", "text_mas", "latent_mas")
Write-Host "CRUXEval-O $Stage : $samples questions x 3 methods, 4096 tokens per text generation"
Write-Host "Predicting return values without executing generated code. Manual grading. Output: $root"

New-Item -ItemType Directory -Force -Path $root | Out-Null
$gpuMonitor = Start-Process -FilePath "nvidia-smi" -ArgumentList @("--query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw", "--format=csv", "-l", "2") -RedirectStandardOutput (Join-Path $root "gpu-utilization.csv") -WindowStyle Hidden -PassThru
try {
    foreach ($method in $methods) {
        Write-Host "Starting $method"
        $arguments = @(
            "-u", "-m", "latentmas_official.run",
            "--benchmark", "cruxeval_o", "--method", $method,
            "--model", "Qwen/Qwen3-4B", "--samples", $samples,
            "--selection-samples", "200", "--seed", "67",
            "--max-new-tokens", "4096", "--latent-steps", "20",
            "--manual-scoring", "--capture-diagnostics",
            "--output", "$root/$method"
        )
        if ($method -eq "latent_mas") { $arguments += @("--latent-space-realign", "--direct-latent-final") }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) { throw "$method failed. Fix the error and rerun to resume." }
    }
} finally {
    if ($gpuMonitor -and -not $gpuMonitor.HasExited) { Stop-Process -Id $gpuMonitor.Id }
}
Write-Host "Completed: $root"
Write-Host "Inspect results.jsonl, summary.csv and latent_mas/activations/alignment_distributions.png"
if ($Stage -eq "Smoke") {
    Write-Host "After reviewing all methods: .\scripts\run_cruxeval_4b.ps1 -Stage Full"
}
