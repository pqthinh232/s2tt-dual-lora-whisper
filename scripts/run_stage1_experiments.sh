#!/usr/bin/env bash
# Crash-resilient, idempotent Stage-1 Experiment Runner for Marimo Molab:
#   Usage:
#     bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_stage1_experiments.sh --batch 1
#     bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_stage1_experiments.sh --batch 1 --include_r16_r64
#     bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_stage1_experiments.sh --batch 2
#     bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_stage1_experiments.sh --batch 3
#
# For each config in the selected batch:
#   1. Skips cleanly if both eval_metrics.json and dynamics_<run_id>.json already exist (local or Drive).
#   2. Auto-resumes interrupted training from `latest` checkpoint on Drive if present.
#   3. Runs train.py -> evaluate.py (--merge_lora on VIVOS-test Full+Unseen & FLEURS) -> analyze_dynamics.py
#   4. Syncs artifacts to gdrive:S2TT_Runs/stage1/ and refreshes STAGE1_RESULTS_SUMMARY.md.

set -euo pipefail

BATCH=""
INCLUDE_R16_R64="false"
SKIP_SMOKE="false"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch)
            BATCH="${2:-}"
            shift 2
            ;;
        --include_r16_r64)
            INCLUDE_R16_R64="true"
            shift 1
            ;;
        --skip_smoke)
            SKIP_SMOKE="true"
            shift 1
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 --batch {1|2|3} [--include_r16_r64] [--skip_smoke]" >&2
            exit 1
            ;;
    esac
done

if [[ "${BATCH}" != "1" && "${BATCH}" != "2" && "${BATCH}" != "3" ]]; then
    echo "Error: --batch must be 1, 2, or 3 (got '${BATCH}')" >&2
    exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if [ -f "$HOME/env_rclone.sh" ]; then
    # shellcheck disable=SC1090
    source "$HOME/env_rclone.sh"
fi
export PYTHONUNBUFFERED=1

REPO_DIR="/home/marimo/s2tt-dual-lora-whisper"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
STAGE1_OUT="${REPO_DIR}/outputs/stage1"
DYNAMICS_DIR="${STAGE1_OUT}/dynamics"
DRIVE_STAGE1="gdrive:S2TT_Runs/stage1"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${STAGE1_OUT}" "${DYNAMICS_DIR}"

update_summary() {
    # Pull any other completed Stage-1 eval/dynamics JSONs from Drive so summary shows all batches
    rclone copy "${DRIVE_STAGE1}" "${STAGE1_OUT}" --include "eval_*/eval_metrics.json" --include "dynamics/dynamics_*.json" --transfers=4 2>/dev/null || true
    "${PY_BIN}" "${REPO_DIR}/scripts/summarize_stage1.py" \
        --stage1_root "${STAGE1_OUT}" \
        --output_prefix "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY" || true
    rclone copy "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.md" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.json" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
}

echo "=== [STAGE1 INIT] Batch=${BATCH} | PY_BIN=${PY_BIN} ==="

# 1. Ensure Hybrid 22.3h data & local WAVs exist on fresh Molab sessions
if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/hybrid_train.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/train" ] || [ ! -d "${REPO_DIR}/data/vivos_raw/vivos/train" ]; then
    echo "[DATA] Preparing & auditing Hybrid (FLEURS Gold + VIVOS Silver) dataset ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
    rclone copy "${REPO_DIR}/outputs/hybrid_clean" gdrive:S2TT_Data/hybrid_clean --transfers=8
fi

# 2. Mandatory GPU smoke test on fresh Molab sessions (forward/backward + generate + SacreBLEU + save/load)
if [ "${SKIP_SMOKE}" != "true" ] && [ ! -f "${REPO_DIR}/checkpoints/stage1_smoke/READY.json" ]; then
    echo "[SMOKE] Running GPU smoke test with 4-zone Selective LoRA + SpecAugment..."
    "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/configs/exp_selective_v2_low_self_specaug.yaml" \
        --output_dir "${REPO_DIR}/checkpoints/stage1_smoke" \
        --override experiment.run_id=stage1_smoke \
        --override data.max_train_samples=32 \
        --override data.max_val_samples=16 \
        --override data.num_workers=2 \
        --override training.epochs=1 \
        --override training.max_steps=2 \
        --override training.per_device_train_batch_size=8 \
        --override training.gradient_accumulation_steps=2 \
        --override training.per_device_eval_batch_size=8 \
        --override training.log_every_steps=1 \
        --override backup.sync_after_eval=false \
        --override backup.rclone_dest= \
        --verify_resume_smoke
fi

# 3. Select configs for the requested batch
declare -a BATCH_CONFIGS=()
if [ "${BATCH}" = "1" ]; then
    BATCH_CONFIGS=(
        "clean_uniform_r16.yaml:clean_uniform_r16"
        "clean_uniform_r48.yaml:clean_uniform_r48"
        "clean_reverse_r64_r16.yaml:clean_reverse_r64_r16"
        "clean_asym_r32_r8.yaml:clean_asym_r32_r8"
    )
    if [ "${INCLUDE_R16_R64}" = "true" ]; then
        BATCH_CONFIGS+=("clean_asym_r16_r64.yaml:clean_asym_r16_r64")
    fi
elif [ "${BATCH}" = "2" ]; then
    BATCH_CONFIGS=(
        "exp_selective_v1_freeze_self_specaug.yaml:exp_selective_v1_freeze_self_specaug"
        "exp_selective_v2_low_self_specaug.yaml:exp_selective_v2_low_self_specaug"
        "exp_selective_v3_enc_low4_self4_specaug.yaml:exp_selective_v3_enc_low4_self4_specaug"
        "abl_selective_v2_no_specaug.yaml:abl_selective_v2_no_specaug"
    )
elif [ "${BATCH}" = "3" ]; then
    BATCH_CONFIGS=(
        "exp_selective_v2_dora.yaml:exp_selective_v2_dora"
        "exp_selective_v2_difflr.yaml:exp_selective_v2_difflr"
    )
fi

for ITEM in "${BATCH_CONFIGS[@]}"; do
    CFG_FILE="${ITEM%%:*}"
    RUN_ID="${ITEM##*:}"
    CKPT_DIR="${REPO_DIR}/checkpoints/stage1_${RUN_ID}"
    EVAL_DIR="${STAGE1_OUT}/eval_${RUN_ID}"
    DYN_JSON="${DYNAMICS_DIR}/dynamics_${RUN_ID}.json"

    # Pull existing results from Drive for idempotent skip check
    rclone copy "${DRIVE_STAGE1}/eval_${RUN_ID}" "${EVAL_DIR}" --transfers=4 2>/dev/null || true
    rclone copy "${DRIVE_STAGE1}/dynamics/dynamics_${RUN_ID}.json" "${DYNAMICS_DIR}/" --transfers=2 2>/dev/null || true

    if [ -f "${EVAL_DIR}/eval_metrics.json" ] && [ -f "${DYN_JSON}" ]; then
        echo "[SKIP] ${RUN_ID} already has eval_metrics.json and dynamics JSON."
        update_summary
        continue
    fi

    # Restore interrupted checkpoint from Drive if missing locally
    if [ ! -f "${CKPT_DIR}/latest/trainer_state.pt" ] && [ ! -d "${CKPT_DIR}/best_val_unseen" ]; then
        rclone copy "${DRIVE_STAGE1}/${RUN_ID}" "${CKPT_DIR}" --transfers=4 2>/dev/null || true
    fi

    # Train (or exact-resume) if final epoch (ep=3 for 4 epochs) not yet completed
    TARGET_LAST_EP="$("${PY_BIN}" -c "import sys; sys.path.insert(0, '${REPO_DIR}/src'); from pathlib import Path; from s2tt.config import load_config; print(int(load_config(Path('${REPO_DIR}/configs/${CFG_FILE}'))['training']['epochs']) - 1)")"
    DONE_EP="-1"
    if [ -f "${CKPT_DIR}/READY.json" ]; then
        DONE_EP="$("${PY_BIN}" -c "import json; print(int(json.load(open('${CKPT_DIR}/READY.json')).get('last_epoch', -1)))")"
    fi

    if [ "${DONE_EP}" -lt "${TARGET_LAST_EP}" ]; then
        RESUME_ARGS=()
        if [ -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
            LAST_EP="$("${PY_BIN}" -c "import json; print(int(json.load(open('${CKPT_DIR}/latest/trainer_state.json'))['epoch']))")"
            echo "[TRAIN] Resuming ${RUN_ID} from epoch $((LAST_EP + 1))/${TARGET_LAST_EP} ..."
            RESUME_ARGS=(--resume_from_checkpoint "${CKPT_DIR}/latest")
        else
            echo "[TRAIN] Starting ${RUN_ID} (${CFG_FILE}) ..."
        fi
        "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
            --config "${REPO_DIR}/configs/${CFG_FILE}" \
            --output_dir "${CKPT_DIR}" \
            "${RESUME_ARGS[@]}"
    else
        echo "[TRAIN] ${RUN_ID} already finished epoch ${DONE_EP}/${TARGET_LAST_EP}."
    fi

    # Evaluate on VIVOS-test (Full + Unseen) and FLEURS-test with clean --merge_lora export
    if [ ! -f "${EVAL_DIR}/eval_metrics.json" ]; then
        echo "[EVAL] Evaluating ${RUN_ID} (--merge_lora) on vivos_test & fleurs_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/evaluate.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${EVAL_DIR}" \
            --eval_sets vivos_test fleurs_test \
            --batch_size 16 \
            --merge_lora
        rclone copy "${EVAL_DIR}" "${DRIVE_STAGE1}/eval_${RUN_ID}" --transfers=4
    fi

    # Information Dynamics (Encoder Drift L2 & Cross-Modal CKA + 300-DPI t-SNE)
    if [ ! -f "${DYN_JSON}" ]; then
        echo "[DYNAMICS] Computing Encoder Drift L2 & Cross-Modal CKA for ${RUN_ID} ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/analyze_dynamics.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${DYNAMICS_DIR}" \
            --max_samples 256 \
            --batch_size 16
        rclone copy "${DYNAMICS_DIR}" "${DRIVE_STAGE1}/dynamics" --transfers=4
    fi

    update_summary
done

echo "=== STAGE1_BATCH_${BATCH}_COMPLETE ==="
