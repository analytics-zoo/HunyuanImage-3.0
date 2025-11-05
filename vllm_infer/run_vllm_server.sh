#!/bin/bash
set -e

model_path="$1"

# Check if model path is provided
if [ -z "$model_path" ]; then
    echo "Error: Please provide model path as the first argument"
    echo "Usage: $0 /path/to/model"
    exit 1
fi

export VLLM_ENABLE_HUNYUAN_IMAGE3_TASK="1"
export MULTI_MODA_SAVE_PATH="/tmp/hunyuan_image3/png/"

############################################
# 3. Start vLLM service
############################################
# Uncomment the next line for nsys profiling
# nsys launch --trace-fork-before-exec true --session test -t cuda,cublas,cudnn,nvtx --cuda-graph-trace=node \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve "$model_path" \
    --trust-remote-code \
    --served-model-name vllm_hunyuan_image3 \
    --max-model-len 1000 \
    --gpu-memory-utilization 0.9 \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --max-num-batched-tokens 1000 \
    --max-num-seqs 1 \
    --enforce-eager \
    --trust-request-chat-template \
    --block-size 64 \
    --dtype=float16 \
    --quantization fp8 \
    -tp 4