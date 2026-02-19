#!/usr/bin/env bash
# Start vLLM server for MRA Curiosity Engine
#
# Usage:
#   Local (single GPU):  ./scripts/start_vllm.sh
#   Lab box (dual 3090): ./scripts/start_vllm.sh --tensor-parallel-size 2
#   RunPod:              ./scripts/start_vllm.sh --gpu-memory-utilization 0.95
#
# Prerequisites:
#   pip install vllm

set -euo pipefail

MODEL="${MRA_VLLM_MODEL:-mistralai/Mistral-7B-Instruct-v0.3}"
PORT="${MRA_VLLM_PORT:-8000}"

echo "Starting vLLM server..."
echo "  Model: $MODEL"
echo "  Port:  $PORT"
echo ""

vllm serve "$MODEL" \
    --port "$PORT" \
    --dtype auto \
    --max-model-len 4096 \
    "$@"
