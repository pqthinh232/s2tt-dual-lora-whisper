#!/usr/bin/env bash
# Crash-Resilient, Idempotent Fair-Closure & Paper-Grade Evaluation Runner for Marimo Molab.
#
# Executes sequentially:
#   Phase 0: Verify native GPU PyTorch, install `unbabel-comet` safely (torch-pinned), prepare/audit Hybrid data,
#            sync all existing Stage-1 & External Baseline predictions from Drive, and run mandatory GPU smoke test.
#   Phase 1: Train -> Evaluate (--merge_lora) -> Analyze Dynamics -> Rclone Sync for the 4 new configs:
#              1) configs/fair_uniform_r16_specaug_dora.yaml
#              2) configs/fair_uniform_r48_specaug_dora.yaml
#              3) configs/fair_reverse_r64_r16_specaug_dora.yaml
#              4) configs/ood_selective_v2_dora_vivos_only.yaml
#            (Automatically skips completed runs and exact-resumes any mid-epoch interrupted run from `latest`.)
#   Phase 2: Run `scripts/score_comet_and_sigtest.py` (`Unbabel/wmt22-comet-da` + 1,000-resample Paired Bootstrap).
#   Phase 3: Run `scripts/benchmark_latency.py` (100-utt FLEURS-test RTF, Avg Latency, Peak VRAM & 0%-overhead DoRA merge check).
#   Phase 4: Compile & print comprehensive Markdown report + sync all artifacts to `gdrive:S2TT_Runs/stage1/`.

set -euo pipefail

SKIP_SMOKE="false"
FORCE_COMET="false"
FORCE_LATENCY="false"
SKIP_CASCADED="false"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip_smoke)
            SKIP_SMOKE="true"
            shift 1
            ;;
        --force_comet)
            FORCE_COMET="true"
            shift 1
            ;;
        --force_latency)
            FORCE_LATENCY="true"
            shift 1
            ;;
        --skip_cascaded)
            SKIP_CASCADED="true"
            shift 1
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--skip_smoke] [--force_comet] [--force_latency] [--skip_cascaded]" >&2
            exit 1
            ;;
    esac
done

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
COMET_DIR="${STAGE1_OUT}/comet_sigtest"
BENCH_DIR="${REPO_DIR}/outputs/benchmarks"
ROUND1_OUT="${REPO_DIR}/outputs/hybrid_v3"
BASELINES_DIR="${ROUND1_OUT}/eval_baselines"

DRIVE_STAGE1="gdrive:S2TT_Runs/stage1"
DRIVE_ROUND1="gdrive:S2TT_Runs/hybrid_v3"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${STAGE1_OUT}" "${DYNAMICS_DIR}" "${COMET_DIR}" "${BENCH_DIR}" "${BASELINES_DIR}"

echo "=== [PHASE 0/4] Native GPU PyTorch Verification, Dependencies & Data Hydration ==="
TORCH_VER_BEFORE="$("${PY_BIN}" -c 'import importlib.metadata, torch; assert torch.cuda.is_available(), "CUDA GPU required!"; print(importlib.metadata.version("torch"))')"
NUMPY_VER_BEFORE="$("${PY_BIN}" -c 'import importlib.metadata; print(importlib.metadata.version("numpy"))')"
echo "[ENV] PY_BIN=${PY_BIN} | Native PyTorch=${TORCH_VER_BEFORE} | Native NumPy=${NUMPY_VER_BEFORE}"
printf "torch==%s\nnumpy==%s\n" "${TORCH_VER_BEFORE}" "${NUMPY_VER_BEFORE}" > /tmp/pip_native_constraints.txt

"${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt sentencepiece protobuf

if ! "${PY_BIN}" -c "import comet" >/dev/null 2>&1; then
    echo "[DEPS] Installing unbabel-comet (--no-deps, preserving native PyTorch ${TORCH_VER_BEFORE} & NumPy ${NUMPY_VER_BEFORE}) ..."
    "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt \
        "pytorch-lightning>=2.2.0" "torchmetrics>=0.10.0" "jsonargparse[signatures]>=3.13.1" "entmax>=1.3" "scipy>=1.11.0"
    "${PY_BIN}" -m pip install -q --no-deps unbabel-comet
fi
"${PY_BIN}" -c 'import importlib.metadata, torch, numpy, comet; assert torch.cuda.is_available(), "CUDA lost after pip!"; print("[DEPS_OK] torch=", importlib.metadata.version("torch"), "| numpy=", importlib.metadata.version("numpy"), "| CUDA=True | unbabel-comet=OK")'

# Ensure Hybrid 22.3h manifests & local WAVs exist on fresh Molab sessions
if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/hybrid_train.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/train" ] || [ ! -d "${REPO_DIR}/data/vivos_raw/vivos/train" ]; then
    echo "[DATA] Preparing & auditing Hybrid (FLEURS Gold + VIVOS Silver) dataset ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
    rclone copy "${REPO_DIR}/outputs/hybrid_clean" gdrive:S2TT_Data/hybrid_clean --transfers=8
fi

# Pull all previously saved Stage-1 & Round-1 evaluation JSONLs + metrics + dynamics from Drive
echo "[SYNC] Hydrating existing Stage-1 & External Baseline predictions from Google Drive ..."
rclone copy "${DRIVE_STAGE1}" "${STAGE1_OUT}" \
    --include "eval_*/*.jsonl" \
    --include "eval_*/eval_metrics.json" \
    --include "dynamics/dynamics_*.json" \
    --transfers=8 2>/dev/null || true
rclone copy "${DRIVE_ROUND1}/eval_baselines" "${BASELINES_DIR}" --transfers=4 2>/dev/null || true
rclone copy "${DRIVE_ROUND1}" "${ROUND1_OUT}" \
    --include "eval_abl_no_ctc_r16_r64_dp01/*.jsonl" \
    --include "eval_abl_no_ctc_r16_r64_dp01/eval_metrics.json" \
    --transfers=4 2>/dev/null || true

# Ensure all 3 External Baselines have prediction JSONLs on both vivos_test and fleurs_test
VIVOS_TEST_MANIFEST="${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl"
if [ ! -f "${VIVOS_TEST_MANIFEST}" ]; then
    VIVOS_TEST_MANIFEST="${REPO_DIR}/outputs/vivos_mt_clean/test.jsonl"
fi
for BL in zero_shot_whisper seamless_m4t cascaded; do
    if [ ! -f "${BASELINES_DIR}/${BL}_vivos_test_preds.jsonl" ]; then
        echo "[BASELINE] Generating missing ${BL} predictions on vivos_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark vivos_test \
            --vivos_manifest "${VIVOS_TEST_MANIFEST}" \
            --vivos_audio_root "${REPO_DIR}/data/vivos_raw/vivos" \
            --output_dir "${BASELINES_DIR}" \
            --batch_size 16
        rclone copy "${BASELINES_DIR}" "${DRIVE_ROUND1}/eval_baselines" --transfers=4
    fi
    if [ ! -f "${BASELINES_DIR}/${BL}_fleurs_test_preds.jsonl" ]; then
        echo "[BASELINE] Generating missing ${BL} predictions on fleurs_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/eval_baselines.py" \
            --baseline "${BL}" \
            --benchmark fleurs_test \
            --output_dir "${BASELINES_DIR}" \
            --batch_size 16
        rclone copy "${BASELINES_DIR}" "${DRIVE_ROUND1}/eval_baselines" --transfers=4
    fi
done

update_master_summary() {
    "${PY_BIN}" "${REPO_DIR}/scripts/summarize_stage1.py" \
        --stage1_root "${STAGE1_OUT}" \
        --comet_sigtest_json "${COMET_DIR}/comet_and_sigtest.json" \
        --latency_json "${BENCH_DIR}/latency_vram.json" \
        --output_prefix "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY" || true
    cp -f "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.md" "${STAGE1_OUT}/STAGE1_FAIR_CLOSURE_MASTER_REPORT.md" 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.md" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_RESULTS_SUMMARY.json" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
    rclone copy "${STAGE1_OUT}/STAGE1_FAIR_CLOSURE_MASTER_REPORT.md" "${DRIVE_STAGE1}/" --transfers=2 2>/dev/null || true
}

# Mandatory GPU Smoke Test (forward/backward + DoRA + SpecAugment + generate + SacreBLEU + save/reload)
if [ "${SKIP_SMOKE}" != "true" ] && [ ! -f "${REPO_DIR}/checkpoints/fair_closure_smoke/READY.json" ]; then
    echo "[SMOKE] Running mandatory GPU smoke test (DoRA + SpecAugment + checkpoint roundtrip) ..."
    "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/configs/fair_uniform_r16_specaug_dora.yaml" \
        --output_dir "${REPO_DIR}/checkpoints/fair_closure_smoke" \
        --override experiment.run_id=fair_closure_smoke \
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

echo "=== [PHASE 1/4] Training & Evaluating 4 Fair-Closure & True-OOD Configurations ==="
declare -a CLOSURE_CONFIGS=(
    "fair_uniform_r16_specaug_dora.yaml:fair_uniform_r16_specaug_dora"
    "fair_uniform_r48_specaug_dora.yaml:fair_uniform_r48_specaug_dora"
    "fair_reverse_r64_r16_specaug_dora.yaml:fair_reverse_r64_r16_specaug_dora"
    "ood_selective_v2_dora_vivos_only.yaml:ood_selective_v2_dora_vivos_only"
)

for ITEM in "${CLOSURE_CONFIGS[@]}"; do
    CFG_FILE="${ITEM%%:*}"
    RUN_ID="${ITEM##*:}"
    CKPT_DIR="${REPO_DIR}/checkpoints/stage1_${RUN_ID}"
    EVAL_DIR="${STAGE1_OUT}/eval_${RUN_ID}"
    DYN_JSON="${DYNAMICS_DIR}/dynamics_${RUN_ID}.json"

    rclone copy "${DRIVE_STAGE1}/eval_${RUN_ID}" "${EVAL_DIR}" --transfers=4 2>/dev/null || true
    rclone copy "${DRIVE_STAGE1}/dynamics/dynamics_${RUN_ID}.json" "${DYNAMICS_DIR}/" --transfers=2 2>/dev/null || true

    if [ -f "${EVAL_DIR}/eval_metrics.json" ] && [ -f "${EVAL_DIR}/fleurs_test_preds.jsonl" ] && [ -f "${EVAL_DIR}/vivos_test_preds.jsonl" ] && [ -f "${DYN_JSON}" ]; then
        echo "[SKIP] ${RUN_ID} already has complete eval_metrics, prediction JSONLs, and dynamics JSON."
        update_master_summary
        continue
    fi

    # Restore interrupted checkpoint from Drive if missing locally
    if [ ! -f "${CKPT_DIR}/latest/trainer_state.pt" ] && [ ! -d "${CKPT_DIR}/best_val_unseen" ]; then
        rclone copy "${DRIVE_STAGE1}/${RUN_ID}" "${CKPT_DIR}" --transfers=4 2>/dev/null || true
    fi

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
    if [ ! -f "${EVAL_DIR}/eval_metrics.json" ] || [ ! -f "${EVAL_DIR}/fleurs_test_preds.jsonl" ] || [ ! -f "${EVAL_DIR}/vivos_test_preds.jsonl" ]; then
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

    update_master_summary
done

echo "=== [PHASE 2/4] Scoring COMET (Unbabel/wmt22-comet-da) & Paired Bootstrap Resampling (n=1,000) ==="
rclone copy "${DRIVE_STAGE1}/comet_sigtest" "${COMET_DIR}" --transfers=4 2>/dev/null || true
if [ "${FORCE_COMET}" = "true" ] || [ ! -f "${COMET_DIR}/comet_and_sigtest.json" ] || ! grep -q "fair_uniform_r16_specaug_dora" "${COMET_DIR}/comet_and_sigtest.json" 2>/dev/null || ! grep -q "ood_selective_v2_dora_vivos_only" "${COMET_DIR}/comet_and_sigtest.json" 2>/dev/null; then
    "${PY_BIN}" "${REPO_DIR}/scripts/score_comet_and_sigtest.py" \
        --stage1_root "${STAGE1_OUT}" \
        --baselines_dirs "${BASELINES_DIR}" \
        --extra_eval_roots "${ROUND1_OUT}" \
        --fleurs_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --vivos_manifest "${VIVOS_TEST_MANIFEST}" \
        --anchor_run_id "exp_selective_v2_dora" \
        --n_bootstrap 1000 \
        --output_json "${COMET_DIR}/comet_and_sigtest.json" \
        --output_md "${COMET_DIR}/COMET_AND_SIGTEST_SUMMARY.md"
    rclone copy "${COMET_DIR}" "${DRIVE_STAGE1}/comet_sigtest" --transfers=4
else
    echo "[SKIP] COMET & Paired Bootstrap JSON already up-to-date."
fi

echo "=== [PHASE 3/4] Benchmarking RTF, Avg Latency, Peak VRAM & 0%-Overhead DoRA Merge ==="
rclone copy "${DRIVE_STAGE1}/benchmarks" "${BENCH_DIR}" --transfers=4 2>/dev/null || true
if [ "${FORCE_LATENCY}" = "true" ] || [ ! -f "${BENCH_DIR}/latency_vram.json" ]; then
    PROPOSED_CKPT_ROOT="${REPO_DIR}/checkpoints/stage1_exp_selective_v2_dora"
    if [ ! -d "${PROPOSED_CKPT_ROOT}/best_val_unseen/lora_adapter" ]; then
        echo "[SYNC] Restoring exp_selective_v2_dora best_val_unseen checkpoint from Drive for latency benchmark ..."
        mkdir -p "${PROPOSED_CKPT_ROOT}"
        rclone copy "${DRIVE_STAGE1}/exp_selective_v2_dora/best_val_unseen" "${PROPOSED_CKPT_ROOT}/best_val_unseen" --transfers=4
        rclone copy "${DRIVE_STAGE1}/exp_selective_v2_dora/effective_config.yaml" "${PROPOSED_CKPT_ROOT}/" --transfers=2 2>/dev/null || true
    fi
    PROPOSED_CFG="${PROPOSED_CKPT_ROOT}/effective_config.yaml"
    if [ ! -f "${PROPOSED_CFG}" ]; then
        PROPOSED_CFG="${REPO_DIR}/configs/exp_selective_v2_dora.yaml"
    fi

    BENCH_EXTRA_ARGS=()
    if [ "${SKIP_CASCADED}" = "true" ]; then
        BENCH_EXTRA_ARGS=(--skip_cascaded)
    fi

    "${PY_BIN}" "${REPO_DIR}/scripts/benchmark_latency.py" \
        --proposed_config "${PROPOSED_CFG}" \
        --proposed_checkpoint_dir "${PROPOSED_CKPT_ROOT}/best_val_unseen" \
        --fleurs_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --fleurs_audio_root "${REPO_DIR}/data/fleurs_raw" \
        --num_samples 100 \
        --warmup_samples 5 \
        --batch_sizes 1 16 \
        --num_beams 4 \
        --output_dir "${BENCH_DIR}" \
        "${BENCH_EXTRA_ARGS[@]}"
    rclone copy "${BENCH_DIR}" "${DRIVE_STAGE1}/benchmarks" --transfers=4
else
    echo "[SKIP] Latency & VRAM benchmark already exists at ${BENCH_DIR}/latency_vram.json."
fi

echo "=== [PHASE 4/4] Compiling Comprehensive Master Markdown Summary ==="
update_master_summary
echo "=== STAGE1_FAIR_CLOSURE_ALL_COMPLETE ==="
