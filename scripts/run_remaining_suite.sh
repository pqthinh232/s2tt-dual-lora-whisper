#!/usr/bin/env bash
# Master Crash-Resilient Runner for Huong 1 (Hybrid 22.3h Low-Resource Vi->En S2TT):
#   Phase 0: Environment, Data Materialization & Zero-Leakage Audit + GPU Smoke Test
#   Phase 1: Main Proposed Dual-LoRA (16/64) + All 7 Ceteris-Paribus Ablations
#            (Runs Main 16/64 #1 and Param-Matched Uniform 48/48 #2 first for immediate comparison!)
#   Phase 2: All 3 External Baselines (Zero-Shot Whisper-large-v3, SeamlessM4T-v2-large, Cascaded PhoWhisper+NLLB)
#   Phase 3: Information Dynamics Analysis (CKA, Modality Gap L2, Encoder Retention/Drift, 300-DPI t-SNE)
#   Live Markdown & JSON summary updated after EVERY model -> outputs/hybrid_v3/PAPER_RESULTS_SUMMARY.md
#
# Re-running this script after any Molab session disconnect automatically skips completed tasks
# (synced from Google Drive `gdrive:S2TT_Runs/hybrid_v3/`) and exact-resumes any mid-epoch run from `latest`.

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
if [ -f "$HOME/env_rclone.sh" ]; then
    # shellcheck disable=SC1090
    source "$HOME/env_rclone.sh"
fi
export PYTHONUNBUFFERED=1

REPO_DIR="/home/marimo/s2tt-dual-lora-whisper"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
SUITE_OUT="${REPO_DIR}/outputs/hybrid_v3"
BASELINES_DIR="${SUITE_OUT}/eval_baselines"
DYNAMICS_DIR="${SUITE_OUT}/dynamics"
DRIVE_SUITE="gdrive:S2TT_Runs/hybrid_v3"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${SUITE_OUT}" "${BASELINES_DIR}" "${DYNAMICS_DIR}"

update_summary() {
    "${PY_BIN}" "${REPO_DIR}/scripts/summarize_results.py" \
        --eval_root "${SUITE_OUT}" \
        --baselines_dir "${BASELINES_DIR}" \
        --dynamics_dir "${DYNAMICS_DIR}" \
        --output_prefix "${SUITE_OUT}/PAPER_RESULTS_SUMMARY" || true
    rclone copy "${SUITE_OUT}/PAPER_RESULTS_SUMMARY.md" "${DRIVE_SUITE}/" --transfers=2 2>/dev/null || true
    rclone copy "${SUITE_OUT}/PAPER_RESULTS_SUMMARY.json" "${DRIVE_SUITE}/" --transfers=2 2>/dev/null || true
}

echo "=== [PHASE 0/3] Dependencies, Hybrid Data Audit & Mandatory GPU Smoke Test ==="
"${PY_BIN}" -m pip install -q sentencepiece protobuf

if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/hybrid_train.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/train" ] || [ ! -d "${REPO_DIR}/data/vivos_raw/vivos/train" ]; then
    echo "[DATA] Preparing & Auditing Hybrid (FLEURS Gold + VIVOS Silver) dataset ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
    rclone copy "${REPO_DIR}/outputs/hybrid_clean" gdrive:S2TT_Data/hybrid_clean --transfers=8
fi

if [ ! -f "${REPO_DIR}/checkpoints/smoke_v3/READY.json" ]; then
    echo "[SMOKE] Running mandatory GPU forward/backward + generate + SacreBLEU + checkpoint roundtrip smoke test ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/configs/smoke.yaml" \
        --output_dir "${REPO_DIR}/checkpoints/smoke_v3" \
        --verify_resume_smoke
fi

echo "=== [PHASE 1/3] Training & Evaluating Main Dual-LoRA + 7 Ceteris-Paribus Ablations ==="
declare -a LORA_SUITE=(
    "exp_dual_lora_main.yaml:exp_dual_lora_r16_r64_dp01_ctc01"
    "abl_uniform_r48_matched.yaml:abl_uniform_r48_matched_dp01_ctc01"
    "abl_uniform_r16.yaml:abl_uniform_r16_dp01_ctc01"
    "abl_uniform_r64.yaml:abl_uniform_r64_dp01_ctc01"
    "abl_reverse_r64_r16.yaml:abl_reverse_r64_r16_dp01_ctc01"
    "abl_freeze_enc_r64.yaml:abl_freeze_enc_r0_r64_dp01_ctc01"
    "abl_no_droppath.yaml:abl_no_droppath_r16_r64_ctc01"
    "abl_no_ctc.yaml:abl_no_ctc_r16_r64_dp01"
)

for ITEM in "${LORA_SUITE[@]}"; do
    CFG_FILE="${ITEM%%:*}"
    RUN_ID="${ITEM##*:}"
    CKPT_DIR="${REPO_DIR}/checkpoints/${RUN_ID}"
    EVAL_DIR="${SUITE_OUT}/eval_${RUN_ID}"

    rclone copy "${DRIVE_SUITE}/eval_${RUN_ID}" "${EVAL_DIR}" --transfers=4 2>/dev/null || true
    if [ -f "${EVAL_DIR}/eval_metrics.json" ]; then
        echo "[SKIP] ${RUN_ID} already trained and evaluated."
        update_summary
        continue
    fi

    if [ ! -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
        rclone copy "${DRIVE_SUITE}/${RUN_ID}" "${CKPT_DIR}" --transfers=4 2>/dev/null || true
    fi

    RESUME_ARGS=()
    if [ -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
        LAST_EP="$("${PY_BIN}" -c "import json; print(json.load(open('${CKPT_DIR}/latest/trainer_state.json'))['epoch'])")"
        if [ "${LAST_EP}" -lt 3 ]; then
            echo "[RUN] Resuming ${RUN_ID} from epoch $((LAST_EP + 1)) ..."
            RESUME_ARGS=(--resume_from_checkpoint "${CKPT_DIR}/latest")
        else
            echo "[RUN] Training already reached final epoch for ${RUN_ID}, proceeding to eval ..."
        fi
    fi

    if [ ! -f "${CKPT_DIR}/READY.json" ] || [ "$( "${PY_BIN}" -c "import json; print(json.load(open('${CKPT_DIR}/READY.json')).get('last_epoch', -1))" )" -lt 3 ]; then
        echo "[RUN] Training ${RUN_ID} (${CFG_FILE}) ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
            --config "${REPO_DIR}/configs/${CFG_FILE}" \
            --output_dir "${CKPT_DIR}" \
            "${RESUME_ARGS[@]}"
    fi

    echo "[EVAL] Evaluating ${RUN_ID} best_val_unseen on vivos_test & fleurs_test ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/evaluate.py" \
        --config "${CKPT_DIR}/effective_config.yaml" \
        --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
        --output_dir "${EVAL_DIR}" \
        --eval_sets vivos_test fleurs_test \
        --batch_size 16 \
        --merge_before_eval
    rclone copy "${EVAL_DIR}" "${DRIVE_SUITE}/eval_${RUN_ID}" --transfers=4
    update_summary
done

echo "=== [PHASE 2/3] External S2TT Baselines (Zero-Shot Whisper, SeamlessM4T-v2, Cascaded) ==="
rclone copy "${DRIVE_SUITE}/eval_baselines" "${BASELINES_DIR}" --transfers=4 2>/dev/null || true
for BL in zero_shot_whisper seamless_m4t cascaded; do
    if [ ! -f "${BASELINES_DIR}/${BL}_vivos_test_metrics.json" ]; then
        echo "[BASELINE] Running ${BL} on vivos_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark vivos_test \
            --vivos_manifest "${REPO_DIR}/outputs/vivos_mt_clean/test.jsonl" \
            --vivos_audio_root "${REPO_DIR}/data/vivos_raw/vivos" \
            --output_dir "${BASELINES_DIR}" \
            --batch_size 16
        rclone copy "${BASELINES_DIR}" "${DRIVE_SUITE}/eval_baselines" --transfers=4
        update_summary
    else
        echo "[SKIP] Baseline ${BL} vivos_test already done."
    fi

    if [ ! -f "${BASELINES_DIR}/${BL}_fleurs_test_metrics.json" ]; then
        echo "[BASELINE] Running ${BL} on fleurs_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark fleurs_test \
            --output_dir "${BASELINES_DIR}" \
            --batch_size 16
        rclone copy "${BASELINES_DIR}" "${DRIVE_SUITE}/eval_baselines" --transfers=4
        update_summary
    else
        echo "[SKIP] Baseline ${BL} fleurs_test already done."
    fi
done

echo "=== [PHASE 3/3] Information Dynamics Analysis (CKA, Modality Gap, Encoder Drift, t-SNE) ==="
rclone copy "${DRIVE_SUITE}/dynamics" "${DYNAMICS_DIR}" --transfers=4 2>/dev/null || true
for RUN_ID in \
    exp_dual_lora_r16_r64_dp01_ctc01 \
    abl_uniform_r48_matched_dp01_ctc01 \
    abl_uniform_r16_dp01_ctc01 \
    abl_uniform_r64_dp01_ctc01 \
    abl_reverse_r64_r16_dp01_ctc01 \
    abl_freeze_enc_r0_r64_dp01_ctc01; do

    if [ ! -f "${DYNAMICS_DIR}/dynamics_${RUN_ID}.json" ]; then
        CKPT_DIR="${REPO_DIR}/checkpoints/${RUN_ID}"
        if [ ! -d "${CKPT_DIR}/best_val_unseen" ]; then
            rclone copy "${DRIVE_SUITE}/${RUN_ID}" "${CKPT_DIR}" --transfers=4
        fi
        "${PY_BIN}" "${REPO_DIR}/scripts/analyze_dynamics.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${DYNAMICS_DIR}" \
            --max_samples 256 \
            --batch_size 16
        rclone copy "${DYNAMICS_DIR}" "${DRIVE_SUITE}/dynamics" --transfers=4
        update_summary
    else
        echo "[SKIP] Dynamics for ${RUN_ID} already computed."
    fi
done

update_summary
echo "=== ALL_EXPERIMENTS_COMPLETE ==="
