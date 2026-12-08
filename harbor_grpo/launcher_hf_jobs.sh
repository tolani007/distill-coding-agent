#!/usr/bin/env bash
# Launch Eigentiki v4 Multi-GPU AsyncGRPO + Harbor + Safeagents on Hugging Face Jobs (2x H200).
# Usage:
#   bash harbor_grpo/launcher_hf_jobs.sh --dry-run
#   bash harbor_grpo/launcher_hf_jobs.sh --track swe
#   bash harbor_grpo/launcher_hf_jobs.sh --track blender

set -euo pipefail

DRY_RUN=0
TRACK="blender"
FLAVOR="h200x2"
BUCKET_ID="focustiki/eigentiki-harbor"
MAX_STEPS=24

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --track)
      TRACK="$2"
      shift 2
      ;;
    --flavor)
      FLAVOR="$2"
      shift 2
      ;;
    --max-steps)
      MAX_STEPS="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$TRACK" == "swe" ]]; then
  SPLIT_PATH="/outputs/bundles/swe_train"
  OUT_SUBDIR="/outputs/runs/eigentiki_v4_pi"
else
  SPLIT_PATH="/outputs/bundles/interleaved_swe_blender"
  OUT_SUBDIR="/outputs/runs/eigentiki_v4_blender"
fi

read -r -d '' REMOTE_BOOT <<EOF || true
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 \\
  vllm serve unsloth/gemma-2-9b-it \\
  --host 0.0.0.0 --port 8000 \\
  --dtype bfloat16 --max-model-len 8192 \\
  --logprobs-mode processed_logprobs \\
  --return-tokens-as-token-ids \\
  --weight-transfer-config '{"backend":"nccl"}' \\
  --enable-lora --max-lora-rank 32 --max-loras 6 &

MAX_CONCURRENT_ENVS=9 openenv harbor serve \\
  --dataset ${SPLIT_PATH} \\
  --port 8200 --capture-port 8300 &

sleep 25
CUDA_VISIBLE_DEVICES=1 python3 /outputs/harbor_grpo/async_grpo_eigentiki.py \\
  --server http://127.0.0.1:8200 \\
  --vllm-url http://127.0.0.1:8000 \\
  --model unsloth/gemma-2-9b-it \\
  --init-adapter focustiki/eigentiki-v3 \\
  --split ${SPLIT_PATH} \\
  --harness pi \\
  --safeagents \\
  --safeagents-plugin harbor_grpo.atif_eigentiki:checks \\
  --num-generations 8 \\
  --max-inflight 8 \\
  --max-steps ${MAX_STEPS} \\
  --learning-rate 1.5e-5 \\
  --lora-r 32 \\
  --output-dir ${OUT_SUBDIR}
EOF

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Step 1: Ensure persistent HF Bucket exists"
  echo "  hf buckets create ${BUCKET_ID} --exist-ok"
  echo "[dry-run] Step 2: Sync Harbor bundles and scripts to hf://buckets/${BUCKET_ID}"
  echo "  hf buckets sync harbor_grpo hf://buckets/${BUCKET_ID}/harbor_grpo"
  echo "[dry-run] Step 3: Submit 2-GPU AsyncGRPO job (${FLAVOR}, track=${TRACK})"
  echo "  hf jobs run --flavor ${FLAVOR} --secrets HF_TOKEN --timeout 4h --volume hf://buckets/${BUCKET_ID}:/outputs huggingface/trl:latest bash -lc '<REMOTE_BOOT>'"
  echo "[dry-run] Remote boot payload:"
  echo "${REMOTE_BOOT}"
  exit 0
fi

hf buckets create "${BUCKET_ID}" --exist-ok
python3 harbor_grpo/convert_to_harbor.py
hf buckets sync harbor_grpo "hf://buckets/${BUCKET_ID}/harbor_grpo"
hf jobs run \
  --flavor "${FLAVOR}" \
  --secrets HF_TOKEN \
  --timeout 4h \
  --volume "hf://buckets/${BUCKET_ID}:/outputs" \
  huggingface/trl:latest \
  bash -lc "${REMOTE_BOOT}"
