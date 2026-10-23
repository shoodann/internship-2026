<#
Runs the five-sample smoke suite for all four benchmarks and the three official methods. Each command writes resumable artifacts under experiments/official-smoke and stops immediately when a run fails.
#>

param(
    [string]$Python = ".\.venv-cuda\Scripts\python.exe",
    [string]$Model = "Qwen/Qwen3-8B"
)

$ErrorActionPreference = "Stop"
$benchmarks = @("math500", "bbeh", "musr", "cruxeval_o")
$methods = @("baseline", "text_mas", "latent_mas")
$total = $benchmarks.Count * $methods.Count
$current = 0

foreach ($benchmark in $benchmarks) {
    foreach ($method in $methods) {
        $current += 1
        $output = "experiments/official-smoke/$benchmark/$method"
        Write-Host "[$current/$total] $benchmark / $method"
        $arguments = @(
            "-m", "latentmas_official.run",
            "--benchmark", $benchmark,
            "--method", $method,
            "--model", $Model,
            "--samples", "5",
            "--smoke",
            "--max-new-tokens", "2048",
            "--output", $output
        )
        if ($method -eq "latent_mas") {
            $arguments += @("--latent-steps", "10", "--latent-space-realign")
        }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Smoke run failed: $benchmark / $method"
        }
        Write-Host "Saved: $output"
    }
}

Write-Host "All smoke runs completed. Results: experiments/official-smoke"
