# UK AIRR Isambard-AI (GH200) Scaling Guide

LeashLab targets open-weight evaluation on UK AIRR Isambard-AI Grace-Hopper nodes (4x NVIDIA GH200 96GB HBM3 per node, ARM64 / aarch64).

## 1. Stage Model Weights Offline (Login / Data-Transfer Node)

Compute nodes typically run without unrestricted internet access. Pre-stage Hugging Face weights to shared scratch storage:

```bash
export HF_HOME="/scratch/$USER/hf_cache"
huggingface-cli download Qwen/Qwen2.5-32B-Instruct --local-dir "$HF_HOME/Qwen2.5-32B-Instruct"
```

## 2. Single-Node Slurm Job (1x–4x GH200)

```bash
#!/bin/bash
#SBATCH --job-name=leashlab-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=logs/leashlab_%j.out

set -euo pipefail
export HF_HOME="/scratch/$USER/hf_cache"
export LEASHLAB_MODEL="$HF_HOME/Qwen2.5-32B-Instruct"

# Launch 4 independent 1-GPU vLLM replicas on ports 8000-8003 for throughput sweeps
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i \
    vllm serve "$LEASHLAB_MODEL" \
      --host 127.0.0.1 \
      --port $((8000 + i)) \
      --tensor-parallel-size 1 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.92 \
      --dtype bfloat16 \
      --enable-prefix-caching &
done

# Wait for endpoints, then shard scenario/seed sweeps across replicas
sleep 25
for i in 0 1 2 3; do
  leashlab run \
    --endpoint "http://127.0.0.1:$((8000 + i))/v1" \
    --model "$LEASHLAB_MODEL" \
    --seed $((42 + i * 100)) \
    --out "artifacts/gh200_shard_${i}.jsonl" &
done
wait
```

## 3. 70B+ Tensor-Parallel Serving (4x GH200 per Replica)

For 70B–72B class models (`vllm/configs/gh200_llama.yaml`), bind all 4 GPUs on a node to one vLLM server (`--tensor-parallel-size 4`) and submit a Slurm array (`#SBATCH --array=0-15`) to scale across nodes without cross-node TP overhead.

## 4. Guard-Model LoRA Training on GH200

```bash
python3 -m leashlab.guard.train_lora \
  --mode hf_lora \
  --base-model "$HF_HOME/Qwen2.5-1.5B-Instruct" \
  --dataset artifacts/guard_dataset_v1.jsonl \
  --output-dir artifacts/guard_lora_gh200 \
  --seed 42
```

Use `torchrun --nproc_per_node=4` for multi-GPU DDP fine-tuning across a full 4x GH200 node.
