#!/usr/bin/env bash
set -euo pipefail

# Paper-aligned Qwen2.5-VL example. Override these variables for local paths.
MODEL_FAMILY="${MODEL_FAMILY:-qwen2_5_vl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATA_DIR="${DATA_DIR:-data}"
ARTIFACT_DIR="${ARTIFACT_DIR:-artifacts/qwen2_5_vl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen2_5_vl}"

mkdir -p "${ARTIFACT_DIR}" "${OUTPUT_DIR}"

python scripts/discover_heads.py \
  --model-family "${MODEL_FAMILY}" --model "${MODEL_PATH}" \
  --pairs "${DATA_DIR}/mmmc_object_prototypes.jsonl" --limit 256 \
  --raw-output "${ARTIFACT_DIR}/per_sample.jsonl" \
  --output "${ARTIFACT_DIR}/head_scores.json"

python scripts/collect_probe_features.py \
  --model-family "${MODEL_FAMILY}" --model "${MODEL_PATH}" \
  --pairs "${DATA_DIR}/mmmc_object_train.jsonl" \
  --head-scores "${ARTIFACT_DIR}/head_scores.json" --k-resisting 40 \
  --output "${ARTIFACT_DIR}/train.npz"

python scripts/collect_probe_features.py \
  --model-family "${MODEL_FAMILY}" --model "${MODEL_PATH}" \
  --pairs "${DATA_DIR}/mmmc_object_val.jsonl" \
  --head-scores "${ARTIFACT_DIR}/head_scores.json" --k-resisting 40 \
  --output "${ARTIFACT_DIR}/val.npz"

maci train-probe \
  --train "${ARTIFACT_DIR}/train.npz" --val "${ARTIFACT_DIR}/val.npz" \
  --head-names "${ARTIFACT_DIR}/train.heads.json" \
  --output "${ARTIFACT_DIR}/probe.pkl"

python scripts/run_maci.py \
  --model-family "${MODEL_FAMILY}" --model "${MODEL_PATH}" \
  --pairs "${DATA_DIR}/mmmc_object_test.jsonl" \
  --head-scores "${ARTIFACT_DIR}/head_scores.json" \
  --probe "${ARTIFACT_DIR}/probe.pkl" --k-driving 30 --k-resisting 40 \
  --output "${OUTPUT_DIR}/maci.jsonl"
