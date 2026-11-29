#!/usr/bin/env bash
# Crash-resilient, Rclone-synced runner for:
#   Phase 1: Remaining External Baselines (SeamlessM4T-v2-large, Cascaded PhoWhisper-large + NLLB-200)
#   Phase 2: Dev-calibrated WiSE-FT LoRA Scaling Analysis on Main Dual-LoRA
#   Phase 3: All 7 Ceteris-Paribus Ablations (train + evaluate on VIVOS-test & FLEURS-test)
#   Phase 4: Information Dynamics Analysis (CKA, Modality Gap, Encoder Drift, 300-DPI t-SNE)
#
# Re-running this script after a session disconnect automatically skips completed tasks
# (checked on Google Drive + local disk) and exact-resumes any interrupted ablation from `latest`.

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
if [ -f "$HOME/env_rclone.sh" ]; then
    # shellcheck disable=SC1090
    source "$HOME/env_rclone.sh"
fi
export PYTHONUNBUFFERED=1

REPO_DIR="/home/marimo/s2tt-dual-lora-whisper"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${REPO_DIR}/outputs/eval_baselines" "${REPO_DIR}/outputs/dynamics"

echo "=== [INIT] Ensuring sentencepiece & protobuf are present (without touching PyTorch) ==="
"${PY_BIN}" -m pip install -q sentencepiece protobuf

if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/hybrid_train.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/train" ]; then
    echo "=== [INIT] Materializing & Auditing Hybrid FLEURS+VIVOS Data ==="
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
    rclone copy "${REPO_DIR}/outputs/hybrid_clean" gdrive:S2TT_Data/hybrid_clean --transfers=8
fi

# Pull any already-completed baseline/eval outputs from Drive so skip checks work across fresh sessions
rclone copy gdrive:S2TT_Runs/eval_baselines "${REPO_DIR}/outputs/eval_baselines" --transfers=4 2>/dev/null || true

echo "=== [PHASE 1/4] External S2TT Baselines (SeamlessM4T-v2 & Cascaded) ==="
for BL in seamless_m4t cascaded; do
    if [ ! -f "${REPO_DIR}/outputs/eval_baselines/${BL}_vivos_test_metrics.json" ]; then
        echo "[BASELINE] Running ${BL} on vivos_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark vivos_test \
            --vivos_manifest "${REPO_DIR}/outputs/vivos_mt_clean/test.jsonl" \
            --vivos_audio_root "${REPO_DIR}/data/vivos_raw/vivos" \
            --output_dir "${REPO_DIR}/outputs/eval_baselines" \
            --batch_size 16
        rclone copy "${REPO_DIR}/outputs/eval_baselines" gdrive:S2TT_Runs/eval_baselines --transfers=4
    else
        echo "[SKIP] Baseline ${BL} vivos_test already done."
    fi

    if [ ! -f "${REPO_DIR}/outputs/eval_baselines/${BL}_fleurs_test_metrics.json" ]; then
        echo "[BASELINE] Running ${BL} on fleurs_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark fleurs_test \
            --output_dir "${REPO_DIR}/outputs/eval_baselines" \
            --batch_size 16
        rclone copy "${REPO_DIR}/outputs/eval_baselines" gdrive:S2TT_Runs/eval_baselines --transfers=4
    else
        echo "[SKIP] Baseline ${BL} fleurs_test already done."
    fi
done

echo "=== [PHASE 2/4] Dev-Calibrated WiSE-FT Analysis on Main Dual-LoRA ==="
MAIN_CKPT="${REPO_DIR}/checkpoints/exp_dual_lora_r16_r64_dp01_ctc03"
WISE_OUT="${REPO_DIR}/outputs/wise_ft_main_v2"
rclone copy gdrive:S2TT_Runs/wise_ft_main_v2 "${WISE_OUT}" --transfers=4 2>/dev/null || true
if [ ! -f "${WISE_OUT}/wise_ft_results.json" ]; then
    if [ ! -d "${MAIN_CKPT}/best_val_unseen" ]; then
        rclone copy gdrive:S2TT_Runs/exp_dual_lora_r16_r64_dp01_ctc03 "${MAIN_CKPT}" --transfers=4
    fi
    "${PY_BIN}" "${REPO_DIR}/scripts/eval_wise_ft.py" \
        --config "${MAIN_CKPT}/effective_config.yaml" \
        --checkpoint_dir "${MAIN_CKPT}/best_val_unseen" \
        --output_dir "${WISE_OUT}" \
        --batch_size 16
    rclone copy "${WISE_OUT}" gdrive:S2TT_Runs/wise_ft_main_v2 --transfers=4
else
    echo "[SKIP] WiSE-FT analysis already completed."
fi

echo "=== [PHASE 3/4] Running 7 Ceteris-Paribus Ablations ==="
declare -a ABL_CONFIGS=(
    "abl_uniform_r48_matched.yaml:abl_uniform_r48_matched_dp01_ctc03"
    "abl_uniform_r16.yaml:abl_uniform_r16_dp01_ctc03"
    "abl_uniform_r64.yaml:abl_uniform_r64_dp01_ctc03"
    "abl_reverse_r64_r16.yaml:abl_reverse_r64_r16_dp01_ctc03"
    "abl_freeze_enc_r64.yaml:abl_freeze_enc_r0_r64_dp01_ctc03"
    "abl_no_droppath.yaml:abl_no_droppath_r16_r64_ctc03"
    "abl_no_ctc.yaml:abl_no_ctc_r16_r64_dp01"
)

for ITEM in "${ABL_CONFIGS[@]}"; do
    CFG_FILE="${ITEM%%:*}"
    RUN_ID="${ITEM##*:}"
    CKPT_DIR="${REPO_DIR}/checkpoints/${RUN_ID}"
    EVAL_DIR="${REPO_DIR}/outputs/eval_${RUN_ID}"

    rclone copy "gdrive:S2TT_Runs/eval_${RUN_ID}" "${EVAL_DIR}" --transfers=4 2>/dev/null || true
    if [ -f "${EVAL_DIR}/eval_metrics.json" ]; then
        echo "[SKIP] Ablation ${RUN_ID} already trained and evaluated."
        continue
    fi

    # Check if an interrupted checkpoint exists on Drive to resume from
    if [ ! -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
        rclone copy "gdrive:S2TT_Runs/${RUN_ID}" "${CKPT_DIR}" --transfers=4 2>/dev/null || true
    fi

    RESUME_ARGS=()
    if [ -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
        LAST_EP="$("${PY_BIN}" -c "import json; print(json.load(open('${CKPT_DIR}/latest/trainer_state.json'))['epoch'])")"
        if [ "${LAST_EP}" -lt 3 ]; then
            echo "[ABLATION] Resuming ${RUN_ID} from epoch $((LAST_EP + 1)) ..."
            RESUME_ARGS=(--resume_from_checkpoint "${CKPT_DIR}/latest")
        else
            echo "[ABLATION] Training already reached final epoch for ${RUN_ID}, proceeding to eval ..."
        fi
    fi

    if [ ! -f "${CKPT_DIR}/READY.json" ] || [ "$( "${PY_BIN}" -c "import json; print(json.load(open('${CKPT_DIR}/READY.json')).get('last_epoch', -1))" )" -lt 3 ]; then
        echo "[ABLATION] Training ${RUN_ID} (${CFG_FILE}) ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
            --config "${REPO_DIR}/configs/${CFG_FILE}" \
            --output_dir "${CKPT_DIR}" \
            "${RESUME_ARGS[@]}"
    fi

    echo "[ABLATION] Evaluating ${RUN_ID} best_val_unseen on vivos_test & fleurs_test ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/evaluate.py" \
        --config "${CKPT_DIR}/effective_config.yaml" \
        --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
        --output_dir "${EVAL_DIR}" \
        --eval_sets vivos_test fleurs_test \
        --batch_size 16 \
        --merge_before_eval
    rclone copy "${EVAL_DIR}" "gdrive:S2TT_Runs/eval_${RUN_ID}" --transfers=4
done

echo "=== [PHASE 4/4] Information Dynamics Analysis (CKA, Modality Gap, Encoder Drift, t-SNE) ==="
rclone copy gdrive:S2TT_Runs/dynamics "${REPO_DIR}/outputs/dynamics" --transfers=4 2>/dev/null || true
for RUN_ID in \
    exp_dual_lora_r16_r64_dp01_ctc03 \
    abl_uniform_r48_matched_dp01_ctc03 \
    abl_uniform_r16_dp01_ctc03 \
    abl_uniform_r64_dp01_ctc03 \
    abl_reverse_r64_r16_dp01_ctc03 \
    abl_freeze_enc_r0_r64_dp01_ctc03; do

    if [ ! -f "${REPO_DIR}/outputs/dynamics/dynamics_${RUN_ID}.json" ]; then
        CKPT_DIR="${REPO_DIR}/checkpoints/${RUN_ID}"
        if [ ! -d "${CKPT_DIR}/best_val_unseen" ]; then
            rclone copy "gdrive:S2TT_Runs/${RUN_ID}" "${CKPT_DIR}" --transfers=4
        fi
        "${PY_BIN}" "${REPO_DIR}/scripts/analyze_dynamics.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${REPO_DIR}/outputs/dynamics" \
            --max_samples 256 \
            --batch_size 16
        rclone copy "${REPO_DIR}/outputs/dynamics" gdrive:S2TT_Runs/dynamics --transfers=4
    else
        echo "[SKIP] Dynamics for ${RUN_ID} already computed."
    fi
done

echo "=== ALL_EXPERIMENTS_COMPLETE ==="
