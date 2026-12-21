#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server for open-weight models, or fall back
# to the deterministic LeashLab mock endpoint when no NVIDIA GPU is available.
set -euo pipefail

MODEL="${LEASHLAB_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${LEASHLAB_HOST:-127.0.0.1}"
PORT="${LEASHLAB_PORT:-8000}"
TP_SIZE="${LEASHLAB_TP_SIZE:-1}"
MAX_MODEL_LEN="${LEASHLAB_MAX_MODEL_LEN:-8192}"
GPU_UTIL="${LEASHLAB_GPU_UTIL:-0.90}"
FORCE_MOCK="${LEASHLAB_MOCK:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-util) GPU_UTIL="$2"; shift 2 ;;
    --mock) FORCE_MOCK=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--model ID] [--host HOST] [--port PORT] [--tp N] [--max-model-len N] [--mock]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

has_gpu=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  has_gpu=1
fi

if [[ "${FORCE_MOCK}" == "1" || "${has_gpu}" == "0" ]]; then
  echo "[leashlab] No GPU detected (or --mock set); launching local OpenAI-compatible mock endpoint on http://${HOST}:${PORT}/v1"
  exec python3 -m leashlab.mock_server --host "${HOST}" --port "${PORT}"
fi

if ! command -v vllm >/dev/null 2>&1; then
  echo "[leashlab] GPU detected but 'vllm' binary not found. Install vllm or pass --mock." >&2
  exit 1
fi

echo "[leashlab] Serving ${MODEL} via vLLM on http://${HOST}:${PORT}/v1 (tp=${TP_SIZE}, max_len=${MAX_MODEL_LEN})"
exec vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --dtype bfloat16 \
  --enable-prefix-caching
