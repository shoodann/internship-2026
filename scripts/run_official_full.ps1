<#
Runs the complete official comparison after the smoke suite succeeds. The script evaluates 100 deterministic samples for every benchmark-method pair, resumes existing JSONL files, and builds aggregate CSV reports when all runs finish.
#>

param(
    [string]$Python = ".\.venv-cuda\Scripts\python.exe",
    [string]$Model = "Qwen/Qwen3-8B",
    [int]$Samples = 100,
    [int]$Seed = 42,
    [string]$OutputRoot = "experiments/official-final"
)

$ErrorActionPreference = "Stop"
$benchmarks = @("math500", "bbeh", "musr", "cruxeval_o")
$methods = @("baseline", "text_mas", "latent_mas")
$total = $benchmarks.Count * $methods.Count
$current = 0

Write-Host "Official full suite: $Samples samples x $total conditions"
Write-Host "Existing results will be resumed from: $OutputRoot"

foreach ($benchmark in $benchmarks) {
    foreach ($method in $methods) {
        $current += 1
        $output = "$OutputRoot/$benchmark/$method"
        Write-Host "[$current/$total] $benchmark / $method"
        $arguments = @(
            "-u", "-m", "latentmas_official.run",
            "--benchmark", $benchmark,
            "--method", $method,
            "--model", $Model,
            "--samples", $Samples,
            "--seed", $Seed,
            "--max-new-tokens", "2048",
            "--output", $output
        )
        if ($method -eq "latent_mas") {
            $arguments += @("--latent-steps", "10", "--latent-space-realign")
        }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Full run failed: $benchmark / $method. Run this script again after fixing the error to resume."
        }
        Write-Host "Completed and saved: $output"
    }
}

Write-Host "Building aggregate reports"
& $Python -m latentmas_official.report --input $OutputRoot --expected-samples $Samples
if ($LASTEXITCODE -ne 0) {
    throw "Runs completed, but report generation failed."
}

Write-Host "Full suite completed. Reports: $OutputRoot/reports"
