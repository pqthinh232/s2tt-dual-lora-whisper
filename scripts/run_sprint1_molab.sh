#!/usr/bin/env bash
# Crash-Resilient Phase 2 Sprint 1 Orchestrator for Marimo Molab (RTX PRO 6000 96 GiB).
#
# Supports controlled step-by-step or full execution:
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step bench
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step teacher_b
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step prep
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step teachers [--teacher_stage a|b1|b2|all]
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step manifests [--qe_backend metricx24_qe|cometkiwi]
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint1_molab.sh --step all

set -euo pipefail

STEP=""
TEACHER_STAGE="all"
QE_BACKEND="metricx24_qe"
SECONDARY_SOURCE="doof-ferb/LSVSC"
PRIMARY_HOURS="40.0"
SECONDARY_HOURS="20.0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step)
            STEP="${2:-}"
            shift 2
            ;;
        --teacher_stage)
            TEACHER_STAGE="${2:-all}"
            shift 2
            ;;
        --qe_backend)
            QE_BACKEND="${2:-metricx24_qe}"
            shift 2
            ;;
        --secondary_source)
            SECONDARY_SOURCE="${2:-doof-ferb/LSVSC}"
            shift 2
            ;;
        --primary_hours)
            PRIMARY_HOURS="${2:-40.0}"
            shift 2
            ;;
        --secondary_hours)
            SECONDARY_HOURS="${2:-20.0}"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 --step {bench|teacher_b|prep|teachers|manifests|all} [--teacher_stage a|b1|b2|all] [--qe_backend metricx24_qe|cometkiwi] [--secondary_source <hf_repo>]" >&2
            exit 1
            ;;
    esac
done

if [[ "${STEP}" != "bench" && "${STEP}" != "teacher_b" && "${STEP}" != "prep" && "${STEP}" != "teachers" && "${STEP}" != "manifests" && "${STEP}" != "all" ]]; then
    echo "Error: --step must be one of {bench, teacher_b, prep, teachers, manifests, all} (got '${STEP}')" >&2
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
BENCH_DIR="${REPO_DIR}/outputs/benchmarks"
TEACHER_B_EVAL_DIR="${REPO_DIR}/outputs/teacher_b_eval"
OPEN_AUDIO_DIR="${REPO_DIR}/data/open_vi_60h"
TEACHERS_OUT_DIR="${REPO_DIR}/outputs/open_vi_60h_teachers"
KD_MANIFESTS_DIR="${REPO_DIR}/outputs/kd_manifests"

DRIVE_STAGE1="gdrive:S2TT_Runs/stage1"
DRIVE_SPRINT1="gdrive:S2TT_Runs/phase2_sprint1"
DRIVE_OPEN_AUDIO="gdrive:S2TT_Data/open_vi_60h"
DRIVE_TEACHERS="gdrive:S2TT_Data/open_vi_60h_teachers"
DRIVE_KD_MANIFESTS="gdrive:S2TT_Data/kd_manifests"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${STAGE1_OUT}" "${BENCH_DIR}" \
         "${TEACHER_B_EVAL_DIR}" "${OPEN_AUDIO_DIR}" "${TEACHERS_OUT_DIR}" "${KD_MANIFESTS_DIR}"

echo "=== [SPRINT1 INIT] step=${STEP} | PY_BIN=${PY_BIN} ==="
TORCH_VER="$("${PY_BIN}" -c 'import importlib.metadata, torch; assert torch.cuda.is_available(), "CUDA GPU required!"; print(importlib.metadata.version("torch"))')"
NUMPY_VER="$("${PY_BIN}" -c 'import importlib.metadata; print(importlib.metadata.version("numpy"))')"
printf "torch==%s\nnumpy==%s\n" "${TORCH_VER}" "${NUMPY_VER}" > /tmp/pip_native_constraints.txt

"${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt sentencepiece protobuf
if ! "${PY_BIN}" -c "import comet" >/dev/null 2>&1; then
    "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt \
        "pytorch-lightning>=2.2.0" "torchmetrics>=0.10.0" "jsonargparse[signatures]>=3.13.1" "entmax>=1.3" "scipy>=1.11.0"
    "${PY_BIN}" -m pip install -q --no-deps unbabel-comet
fi
"${PY_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA lost!"; print("[ENV_OK] GPU=", torch.cuda.get_device_name(0))'

ensure_benchmark_test_sets() {
    if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" ] || [ ! -f "${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl" ]; then
        rclone copy gdrive:S2TT_Data/hybrid_clean "${REPO_DIR}/outputs/hybrid_clean" --transfers=8 2>/dev/null || true
    fi
    if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/test" ] || [ ! -d "${REPO_DIR}/data/vivos_raw/vivos/test" ]; then
        echo "[DATA] Materializing FLEURS & VIVOS test audio/manifests ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
    fi
}

run_step_bench() {
    echo "=== [STEP: bench] Subprocess-Isolated Latency, Peak VRAM (~3.88 GiB), Cascaded & FP32->BF16 DoRA Merge ==="
    ensure_benchmark_test_sets

    PROPOSED_CKPT_ROOT="${REPO_DIR}/checkpoints/stage1_exp_selective_v2_dora"
    if [ ! -d "${PROPOSED_CKPT_ROOT}/best_val_unseen/lora_adapter" ]; then
        echo "[SYNC] Pulling exp_selective_v2_dora checkpoint from Drive ..."
        mkdir -p "${PROPOSED_CKPT_ROOT}"
        rclone copy "${DRIVE_STAGE1}/exp_selective_v2_dora/best_val_unseen" "${PROPOSED_CKPT_ROOT}/best_val_unseen" --transfers=4
        rclone copy "${DRIVE_STAGE1}/exp_selective_v2_dora/effective_config.yaml" "${PROPOSED_CKPT_ROOT}/" --transfers=2 2>/dev/null || true
    fi
    PROPOSED_CFG="${PROPOSED_CKPT_ROOT}/effective_config.yaml"
    [ -f "${PROPOSED_CFG}" ] || PROPOSED_CFG="${REPO_DIR}/configs/exp_selective_v2_dora.yaml"

    "${PY_BIN}" "${REPO_DIR}/scripts/benchmark_latency.py" \
        --proposed_config "${PROPOSED_CFG}" \
        --proposed_checkpoint_dir "${PROPOSED_CKPT_ROOT}/best_val_unseen" \
        --fleurs_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --fleurs_audio_root "${REPO_DIR}/data/fleurs_raw" \
        --num_samples 100 \
        --warmup_samples 5 \
        --batch_sizes 1 16 \
        --num_beams 4 \
        --output_dir "${BENCH_DIR}"

    rclone copy "${BENCH_DIR}/latency_vram.json" "${DRIVE_STAGE1}/benchmarks/" --transfers=2
    rclone copy "${BENCH_DIR}/latency_vram.md" "${DRIVE_STAGE1}/benchmarks/" --transfers=2
    rclone copy "${BENCH_DIR}/latency_vram.json" "${DRIVE_SPRINT1}/benchmarks/" --transfers=2
    rclone copy "${BENCH_DIR}/latency_vram.md" "${DRIVE_SPRINT1}/benchmarks/" --transfers=2

    # Refresh Stage-1 Master Report with patched Latency table & "Human Gold Multi-Domain Benchmark" heading
    rclone copy "${DRIVE_STAGE1}" "${STAGE1_OUT}" \
        --include "eval_*/eval_metrics.json" \
        --include "dynamics/dynamics_*.json" \
        --include "comet_sigtest/*" \
        --transfers=8 2>/dev/null || true
    "${PY_BIN}" "${REPO_DIR}/scripts/summarize_stage1.py" \
        --stage1_root "${STAGE1_OUT}" \
        --latency_json "${BENCH_DIR}/latency_vram.json" \
        --output_prefix "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY" || true
    cp -f "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.md" "${STAGE1_OUT}/STAGE1_FAIR_CLOSURE_MASTER_REPORT.md" 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.md" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_FAIR_CLOSURE_MASTER_REPORT.md" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
    echo "=== [STEP: bench] COMPLETE ==="
}

run_step_teacher_b() {
    echo "=== [STEP: teacher_b] Evaluating Teacher B (PhoWhisper-large -> Hy-MT3-30B-A3B) Ceiling ==="
    ensure_benchmark_test_sets

    "${PY_BIN}" "${REPO_DIR}/scripts/eval_teacher_b_fleurs.py" \
        --fleurs_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --fleurs_audio_root "${REPO_DIR}/data/fleurs_raw" \
        --vivos_manifest "${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl" \
        --vivos_audio_root "${REPO_DIR}/data/vivos_raw/vivos" \
        --asr_batch_size 32 \
        --mt_batch_size 32 \
        --num_beams 4 \
        --output_dir "${TEACHER_B_EVAL_DIR}"

    rclone copy "${TEACHER_B_EVAL_DIR}" "${DRIVE_SPRINT1}/teacher_b_eval" --transfers=4
    echo "=== [STEP: teacher_b] COMPLETE ==="
}

pack_open_audio_to_drive() {
    echo "[SYNC] Packing open_vi_60h audio shard directories into tar archives for fast Drive backup ..."
    TAR_DIR="${OPEN_AUDIO_DIR}/_drive_tars"
    mkdir -p "${TAR_DIR}"
    if [ -d "${OPEN_AUDIO_DIR}/audio" ]; then
        for SRC_SUB in "${OPEN_AUDIO_DIR}/audio"/*; do
            [ -d "${SRC_SUB}" ] || continue
            SRC_NAME="$(basename "${SRC_SUB}")"
            for SHARD_SUB in "${SRC_SUB}"/shard_*; do
                [ -d "${SHARD_SUB}" ] || continue
                SHARD_NAME="$(basename "${SHARD_SUB}")"
                TAR_FILE="${TAR_DIR}/${SRC_NAME}__${SHARD_NAME}.tar"
                tar -cf "${TAR_FILE}" -C "${OPEN_AUDIO_DIR}" "audio/${SRC_NAME}/${SHARD_NAME}"
            done
        done
    fi
    rclone copy "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" "${DRIVE_OPEN_AUDIO}/" --transfers=2
    rclone copy "${OPEN_AUDIO_DIR}/leakage_audit.json" "${DRIVE_OPEN_AUDIO}/" --transfers=2
    rclone copy "${TAR_DIR}" "${DRIVE_OPEN_AUDIO}/tars" --transfers=6
    rm -rf "${TAR_DIR}"
    echo "[SYNC] Open 60h audio & manifests backed up -> ${DRIVE_OPEN_AUDIO}"
}

restore_open_audio_from_drive_if_needed() {
    if [ ! -f "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" ]; then
        echo "[SYNC] Pulling audio_manifest.jsonl from ${DRIVE_OPEN_AUDIO} ..."
        rclone copy "${DRIVE_OPEN_AUDIO}/audio_manifest.jsonl" "${OPEN_AUDIO_DIR}/" --transfers=2 2>/dev/null || true
        rclone copy "${DRIVE_OPEN_AUDIO}/leakage_audit.json" "${OPEN_AUDIO_DIR}/" --transfers=2 2>/dev/null || true
    fi
    if [ -f "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" ] && [ ! -d "${OPEN_AUDIO_DIR}/audio" ]; then
        echo "[SYNC] Restoring packed audio shard tars from ${DRIVE_OPEN_AUDIO}/tars ..."
        TAR_DIR="${OPEN_AUDIO_DIR}/_drive_tars"
        mkdir -p "${TAR_DIR}"
        rclone copy "${DRIVE_OPEN_AUDIO}/tars" "${TAR_DIR}" --transfers=6
        for TF in "${TAR_DIR}"/*.tar; do
            [ -f "${TF}" ] || continue
            tar -xf "${TF}" -C "${OPEN_AUDIO_DIR}"
        done
        rm -rf "${TAR_DIR}"
    fi
}

run_step_prep() {
    echo "=== [STEP: prep] Curating 60h Multi-Dialect Audio (40h ViMD + 20h ${SECONDARY_SOURCE}) + Anti-Leakage ==="
    ensure_benchmark_test_sets
    restore_open_audio_from_drive_if_needed

    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_open_vi_audio.py" \
        --primary_source "nguyendv02/ViMD_Dataset" \
        --primary_hours "${PRIMARY_HOURS}" \
        --secondary_source "${SECONDARY_SOURCE}" \
        --secondary_hours "${SECONDARY_HOURS}" \
        --fleurs_test_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --vivos_test_manifest "${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl" \
        --fleurs_audio_root "${REPO_DIR}/data/fleurs_raw" \
        --vivos_audio_root "${REPO_DIR}/data/vivos_raw/vivos" \
        --output_dir "${OPEN_AUDIO_DIR}" \
        --rclone_dest "${DRIVE_OPEN_AUDIO}"

    pack_open_audio_to_drive
    echo "=== [STEP: prep] COMPLETE ==="
}

run_step_teachers() {
    echo "=== [STEP: teachers] Generating Dual-Teacher Pseudo-Labels (stage=${TEACHER_STAGE}) ==="
    ensure_benchmark_test_sets
    restore_open_audio_from_drive_if_needed

    # Hydrate any previously completed / partial teacher JSONLs from Drive for exact resume
    rclone copy "${DRIVE_TEACHERS}" "${TEACHERS_OUT_DIR}" --transfers=4 2>/dev/null || true

    "${PY_BIN}" "${REPO_DIR}/scripts/generate_dual_teachers.py" \
        --stage "${TEACHER_STAGE}" \
        --audio_manifest "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" \
        --audio_root "${OPEN_AUDIO_DIR}" \
        --output_dir "${TEACHERS_OUT_DIR}" \
        --batch_size_a 24 \
        --batch_size_b1 32 \
        --batch_size_b2 48 \
        --num_beams 4 \
        --sync_every 2000 \
        --fleurs_test_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --vivos_test_manifest "${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl" \
        --rclone_dest "${DRIVE_TEACHERS}"

    rclone copy "${TEACHERS_OUT_DIR}" "${DRIVE_TEACHERS}" --transfers=4
    echo "=== [STEP: teachers] COMPLETE ==="
}

run_step_manifests() {
    echo "=== [STEP: manifests] Building Faithfulness-Aware CP-QWD & CP-CPO Manifests (QE=${QE_BACKEND}) ==="
    rclone copy "${DRIVE_OPEN_AUDIO}/audio_manifest.jsonl" "${OPEN_AUDIO_DIR}/" --transfers=2 2>/dev/null || true
    rclone copy "${DRIVE_TEACHERS}" "${TEACHERS_OUT_DIR}" --transfers=4 2>/dev/null || true
    rclone copy "${DRIVE_KD_MANIFESTS}" "${KD_MANIFESTS_DIR}" --include "qe_cache_*.jsonl" --transfers=2 2>/dev/null || true

    "${PY_BIN}" "${REPO_DIR}/scripts/build_cpqwd_cpcpo_manifests.py" \
        --qe_backend "${QE_BACKEND}" \
        --audio_manifest "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" \
        --teachers_dir "${TEACHERS_OUT_DIR}" \
        --output_dir "${KD_MANIFESTS_DIR}" \
        --tau 0.45 \
        --cpo_min_margin 0.06 \
        --cpo_min_winner_score 0.65 \
        --max_cpo_pairs 20000 \
        --qe_batch_size 64 \
        --rclone_dest "${DRIVE_KD_MANIFESTS}"

    rclone copy "${KD_MANIFESTS_DIR}" "${DRIVE_KD_MANIFESTS}" --transfers=4
    rclone copy "${KD_MANIFESTS_DIR}/manifest_stats.md" "${DRIVE_SPRINT1}/" --transfers=2
    rclone copy "${KD_MANIFESTS_DIR}/qualitative_20_samples.md" "${DRIVE_SPRINT1}/" --transfers=2
    echo "=== [STEP: manifests] COMPLETE ==="
}

case "${STEP}" in
    bench)
        run_step_bench
        ;;
    teacher_b)
        run_step_teacher_b
        ;;
    prep)
        run_step_prep
        ;;
    teachers)
        run_step_teachers
        ;;
    manifests)
        run_step_manifests
        ;;
    all)
        run_step_bench
        run_step_teacher_b
        run_step_prep
        run_step_teachers
        run_step_manifests
        ;;
esac

echo "=== SPRINT1_STEP_${STEP}_ALL_DONE ==="
