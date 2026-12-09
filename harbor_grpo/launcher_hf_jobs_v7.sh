#!/usr/bin/env bash
# Launch Eigentiki Stage 7 (eigentiki-v7-atlas-blender) 2-GPU Atlas Spectrum AsyncGRPO on Hugging Face Jobs (2x H200).
# Usage:
#   bash harbor_grpo/launcher_hf_jobs_v7.sh --dry-run
#   bash harbor_grpo/launcher_hf_jobs_v7.sh --max-steps 12

set -euo pipefail

DRY_RUN=0
FLAVOR="h200x2"
BUCKET_ID="focustiki/eigentiki-harbor"
DATASET_ID="focustiki/eigentiki-blender-v7-atlas"
INIT_ADAPTER_ID="focustiki/eigentiki-v6-blender-vl"
TARGET_MODEL_ID="focustiki/eigentiki-v7-atlas-blender"
MAX_STEPS=12

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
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

read -r -d '' REMOTE_BOOT <<EOF || true
set -euo pipefail
apt-get update -qq && apt-get install -y -qq wget xz-utils libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libegl1
mkdir -p /opt/blender
wget -q https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/b42.tar.xz
tar -xJf /tmp/b42.tar.xz -C /opt/blender --strip-components=1
ln -sf /opt/blender/blender /usr/local/bin/blender
rm -f /tmp/b42.tar.xz
pip install -q "vllm>=0.7.3" "transformers>=4.49.0,<5.0.0" "peft>=0.13.0" "qwen-vl-utils" "trimesh>=4.0.0" "Pillow>=10.0.0"

PYTHONPATH=/outputs CUDA_VISIBLE_DEVICES=0 python3 /outputs/harbor_grpo/vllm_vlm_lora_worker.py \\
  --port 18086 \\
  --base-model Qwen/Qwen2.5-VL-7B-Instruct \\
  --max-model-len 8192 \\
  --max-lora-rank 64 &

PYTHONPATH=/outputs CUDA_VISIBLE_DEVICES=1 python3 /outputs/harbor_grpo/modal_stage7_atlas_grpo.py \\
  --local-2gpu \\
  --vllm-url http://127.0.0.1:18086 \\
  --init-adapter ${INIT_ADAPTER_ID} \\
  --dataset-id ${DATASET_ID} \\
  --push-repo ${TARGET_MODEL_ID} \\
  --max-steps ${MAX_STEPS}
EOF

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Step 1: Ensure persistent HF Pro Bucket exists"
  echo "  hf buckets create ${BUCKET_ID} --exist-ok"
  echo "[dry-run] Step 2: Sync Stage 7 Atlas VLM + Blender 4.2 scripts and benchmarks to hf://buckets/${BUCKET_ID}"
  echo "  hf buckets sync harbor_grpo hf://buckets/${BUCKET_ID}/harbor_grpo"
  echo "  hf buckets sync scripts hf://buckets/${BUCKET_ID}/scripts"
  echo "  hf buckets sync benchmarks hf://buckets/${BUCKET_ID}/benchmarks"
  echo "[dry-run] Step 3: Submit 2-GPU Stage 7 Atlas Qwen2.5-VL AsyncGRPO job (${FLAVOR})"
  echo "  hf jobs run --flavor ${FLAVOR} --secrets HF_TOKEN --timeout 4h --volume hf://buckets/${BUCKET_ID}:/outputs pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc '<REMOTE_BOOT>'"
  echo "[dry-run] Remote boot payload:"
  echo "${REMOTE_BOOT}"
  exit 0
fi

hf buckets create "${BUCKET_ID}" --exist-ok
hf buckets sync harbor_grpo "hf://buckets/${BUCKET_ID}/harbor_grpo"
hf buckets sync scripts "hf://buckets/${BUCKET_ID}/scripts"
hf buckets sync benchmarks "hf://buckets/${BUCKET_ID}/benchmarks"
hf jobs run \
  --flavor "${FLAVOR}" \
  --secrets HF_TOKEN \
  --timeout 4h \
  --volume "hf://buckets/${BUCKET_ID}:/outputs" \
  pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
  bash -lc "${REMOTE_BOOT}"
