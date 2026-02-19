# Start vLLM server for MRA Curiosity Engine (Windows/PowerShell)
#
# Usage:
#   .\scripts\start_vllm.ps1
#   .\scripts\start_vllm.ps1 -ExtraArgs "--tensor-parallel-size 2"
#
# Prerequisites:
#   pip install vllm

param(
    [string]$Model = $env:MRA_VLLM_MODEL,
    [int]$Port = 8000,
    [string]$ExtraArgs = ""
)

if (-not $Model) { $Model = "mistralai/Mistral-7B-Instruct-v0.3" }

Write-Host "Starting vLLM server..."
Write-Host "  Model: $Model"
Write-Host "  Port:  $Port"
Write-Host ""

$cmd = "vllm serve `"$Model`" --port $Port --dtype auto --max-model-len 4096 $ExtraArgs"
Invoke-Expression $cmd
