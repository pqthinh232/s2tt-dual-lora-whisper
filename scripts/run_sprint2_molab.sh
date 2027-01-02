#!/usr/bin/env bash
# Crash-Resilient, Idempotent Phase 2 Sprint 2 Orchestrator for Marimo Molab (RTX PRO 6000 96 GiB).
#
# Supports running the mandatory GPU smoke test, specific config subsets, or the full 7-config matrix:
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint2_molab.sh --smoke_only
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint2_molab.sh --configs s2_constrained_selective_dora_cka.yaml s2_kd5_cpqwd_cafe_cka.yaml
#   bash /home/marimo/s2tt-dual-lora-whisper/scripts/run_sprint2_molab.sh --all

set -euo pipefail

SMOKE_ONLY="false"
SKIP_SMOKE="false"
FORCE_COMET="false"
RUN_ALL="false"
declare -a SELECTED_CONFIGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            RUN_ALL="true"
            shift 1
            ;;
        --smoke_only)
            SMOKE_ONLY="true"
            shift 1
            ;;
        --skip_smoke)
            SKIP_SMOKE="true"
            shift 1
            ;;
        --force_comet)
            FORCE_COMET="true"
            shift 1
            ;;
        --configs)
            shift 1
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                IFS=',' read -r -a SPLIT_CFGS <<< "$1"
                for C in "${SPLIT_CFGS[@]}"; do
                    if [[ -n "${C}" ]]; then
                        [[ "${C}" == *.yaml ]] || C="${C}.yaml"
                        SELECTED_CONFIGS+=("${C##*/}")
                    fi
                done
                shift 1
            done
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--all] [--smoke_only] [--configs <cfg1.yaml> ...] [--skip_smoke] [--force_comet]" >&2
            exit 1
            ;;
    esac
done

declare -a ALL_SPRINT2_CONFIGS=(
    "s2_constrained_selective_dora_cka.yaml"
    "s2_kd5_cpqwd_cafe_cka.yaml"
    "s2_kd4_cpqwd.yaml"
    "s2_kd3_cp_select_unweighted.yaml"
    "s2_kd2_cascaded_naive.yaml"
    "s2_kd1_e2e_naive.yaml"
    "s2_kd5_true_ood_no_fleurs.yaml"
)

if [[ "${SMOKE_ONLY}" != "true" ]]; then
    if [[ ${#SELECTED_CONFIGS[@]} -eq 0 ]]; then
        SELECTED_CONFIGS=("${ALL_SPRINT2_CONFIGS[@]}")
    fi
fi

export PATH="$HOME/.local/bin:$PATH"
if [ -f "$HOME/env_rclone.sh" ]; then
    # shellcheck disable=SC1090
    source "$HOME/env_rclone.sh"
fi
export PYTHONUNBUFFERED=1

REPO_DIR="/home/marimo/s2tt-dual-lora-whisper"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"

SPRINT2_OUT="${REPO_DIR}/outputs/sprint2"
DYNAMICS_DIR="${SPRINT2_OUT}/dynamics"
COMET_DIR="${SPRINT2_OUT}/comet_sigtest"
STAGE1_OUT="${REPO_DIR}/outputs/stage1"
ROUND1_OUT="${REPO_DIR}/outputs/hybrid_v3"
BASELINES_DIR="${ROUND1_OUT}/eval_baselines"
OPEN_AUDIO_DIR="${REPO_DIR}/data/open_vi_60h"
KD_MANIFESTS_DIR="${REPO_DIR}/outputs/kd_manifests"

DRIVE_SPRINT2="gdrive:S2TT_Runs/sprint2"
DRIVE_STAGE1="gdrive:S2TT_Runs/stage1"
DRIVE_ROUND1="gdrive:S2TT_Runs/hybrid_v3"
DRIVE_OPEN_AUDIO="gdrive:S2TT_Data/open_vi_60h"
DRIVE_KD_MANIFESTS="gdrive:S2TT_Data/kd_manifests"

cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${SPRINT2_OUT}" "${DYNAMICS_DIR}" \
         "${COMET_DIR}" "${STAGE1_OUT}" "${BASELINES_DIR}" "${OPEN_AUDIO_DIR}" "${KD_MANIFESTS_DIR}"

echo "=== [SPRINT2 PHASE 0] Native GPU PyTorch Verification, Dependencies & Data Hydration ==="
TORCH_VER="$("${PY_BIN}" -c 'import importlib.metadata, torch; assert torch.cuda.is_available(), "CUDA GPU required!"; print(importlib.metadata.version("torch"))')"
NUMPY_VER="$("${PY_BIN}" -c 'import importlib.metadata; print(importlib.metadata.version("numpy"))')"
echo "[ENV] PY_BIN=${PY_BIN} | Native PyTorch=${TORCH_VER} | Native NumPy=${NUMPY_VER}"
printf "torch==%s\nnumpy==%s\n" "${TORCH_VER}" "${NUMPY_VER}" > /tmp/pip_native_constraints.txt

"${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt sentencepiece protobuf
if ! "${PY_BIN}" -c "import comet" >/dev/null 2>&1; then
    echo "[DEPS] Installing unbabel-comet (--no-deps, preserving native PyTorch & NumPy) ..."
    "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt \
        "pytorch-lightning>=2.2.0" "torchmetrics>=0.10.0" "jsonargparse[signatures]>=3.13.1" "entmax>=1.3" "scipy>=1.11.0"
    "${PY_BIN}" -m pip install -q --no-deps unbabel-comet
fi
"${PY_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA lost after pip!"; print("[ENV_OK] GPU=", torch.cuda.get_device_name(0))'

# 1. Ensure Hybrid 22.3h (FLEURS + VIVOS) manifests & local WAVs exist
if [ ! -f "${REPO_DIR}/outputs/hybrid_clean/hybrid_train.jsonl" ] || [ ! -d "${REPO_DIR}/data/fleurs_raw/waves/train" ] || [ ! -d "${REPO_DIR}/data/vivos_raw/vivos/train" ]; then
    echo "[DATA] Preparing Hybrid 22.3h (FLEURS Gold + VIVOS Silver) local WAVs & manifests ..."
    rclone copy gdrive:S2TT_Data/hybrid_clean "${REPO_DIR}/outputs/hybrid_clean" --transfers=8 2>/dev/null || true
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_hybrid_data.py"
fi

# 2. Check if any target config (or smoke test) needs the 60h Open Vi audio & CP-QWD manifest
NEEDS_OPEN_60H="false"
if [[ "${SMOKE_ONLY}" == "true" ]]; then
    NEEDS_OPEN_60H="true"
else
    for CFG_FILE in "${SELECTED_CONFIGS[@]}"; do
        if [[ "${CFG_FILE}" != "s2_constrained_selective_dora_cka.yaml" ]]; then
            NEEDS_OPEN_60H="true"
            break
        fi
    done
fi

if [[ "${NEEDS_OPEN_60H}" == "true" ]]; then
    if [ ! -f "${KD_MANIFESTS_DIR}/cpqwd_60h.jsonl" ]; then
        echo "[SYNC] Restoring Sprint 1 clean KD manifests (cpqwd_60h.jsonl) from ${DRIVE_KD_MANIFESTS} ..."
        rclone copy "${DRIVE_KD_MANIFESTS}" "${KD_MANIFESTS_DIR}" --transfers=8
    fi
    if [ ! -f "${OPEN_AUDIO_DIR}/audio_manifest.jsonl" ]; then
        rclone copy "${DRIVE_OPEN_AUDIO}/audio_manifest.jsonl" "${OPEN_AUDIO_DIR}/" --transfers=2 2>/dev/null || true
    fi

    check_open_audio_complete() {
        "${PY_BIN}" - <<'PY'
import json, os
from pathlib import Path
m = Path("/home/marimo/s2tt-dual-lora-whisper/outputs/kd_manifests/cpqwd_60h.jsonl")
if not m.exists():
    print("MISSING_MANIFEST")
else:
    missing = 0
    total = 0
    with m.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            r = json.loads(line)
            if not os.path.exists(r["audio_path"]):
                missing += 1
    print("OK" if (total > 0 and missing == 0) else f"MISSING:{missing}/{total}")
PY
    }

    OPEN_AUDIO_STATUS="$(check_open_audio_complete)"
    if [[ "${OPEN_AUDIO_STATUS}" != "OK" ]]; then
        echo "[SYNC] Open 60h audio status=${OPEN_AUDIO_STATUS}; unpacking/restoring shard tar archives ..."
        # Reuse local tars/ if already downloaded, otherwise pull from Drive `tars/`
        if compgen -G "${OPEN_AUDIO_DIR}/tars/*.tar" > /dev/null; then
            TAR_SRC_DIR="${OPEN_AUDIO_DIR}/tars"
        else
            TAR_SRC_DIR="${OPEN_AUDIO_DIR}/_drive_tars"
            mkdir -p "${TAR_SRC_DIR}"
            rclone copy "${DRIVE_OPEN_AUDIO}/tars" "${TAR_SRC_DIR}" --transfers=6
        fi

        for TF in "${TAR_SRC_DIR}"/*.tar; do
            [ -f "${TF}" ] || continue
            tar -xf "${TF}" -C "${OPEN_AUDIO_DIR}"
        done
        rm -rf "${OPEN_AUDIO_DIR}/_drive_tars" "${OPEN_AUDIO_DIR}/tars"

        OPEN_AUDIO_STATUS_AFTER="$(check_open_audio_complete)"
        echo "[SYNC] Post-unpack Open 60h audio verification: ${OPEN_AUDIO_STATUS_AFTER}"
        if [[ "${OPEN_AUDIO_STATUS_AFTER}" != "OK" ]]; then
            echo "[ERROR] Open 60h audio still incomplete after tar extraction (${OPEN_AUDIO_STATUS_AFTER})!" >&2
            exit 1
        fi
    else
        echo "[DATA] Verified all 60h Open Vi FLAC files referenced in cpqwd_60h.jsonl exist on local disk."
    fi
fi

# 3. Hydrate Stage-1 Anchors, External Baselines, and existing Sprint 2 outputs for COMET & Paired Bootstrap
echo "[SYNC] Hydrating Stage-1 anchors, External Baselines, and existing Sprint 2 evaluations from Drive ..."
rclone copy "${DRIVE_ROUND1}/eval_baselines" "${BASELINES_DIR}" --transfers=4 2>/dev/null || true
rclone copy "${DRIVE_STAGE1}" "${STAGE1_OUT}" \
    --include "eval_exp_selective_v2_dora/*" \
    --include "eval_ood_selective_v2_dora_vivos_only/*" \
    --include "dynamics/dynamics_exp_selective_v2_dora.json" \
    --include "dynamics/dynamics_ood_selective_v2_dora_vivos_only.json" \
    --transfers=8 2>/dev/null || true
rclone copy "${DRIVE_SPRINT2}" "${SPRINT2_OUT}" \
    --include "eval_*/*.jsonl" \
    --include "eval_*/eval_metrics.json" \
    --include "dynamics/dynamics_*.json" \
    --transfers=8 2>/dev/null || true

update_sprint2_summary() {
    "${PY_BIN}" "${REPO_DIR}/scripts/summarize_sprint2.py" \
        --sprint2_root "${SPRINT2_OUT}" \
        --stage1_root "${STAGE1_OUT}" \
        --comet_sigtest_json "${COMET_DIR}/comet_and_sigtest.json" \
        --output_prefix "${SPRINT2_OUT}/SPRINT2_RESULTS_SUMMARY" || true
    rclone copy "${SPRINT2_OUT}/SPRINT2_RESULTS_SUMMARY.md" "${DRIVE_SPRINT2}/" --transfers=2 2>/dev/null || true
    rclone copy "${SPRINT2_OUT}/SPRINT2_RESULTS_SUMMARY.json" "${DRIVE_SPRINT2}/" --transfers=2 2>/dev/null || true
}

# 4. Mandatory GPU Smoke Test (CP-QWD soft weights + 50 Hz w2v-BERT 2.0 CAFE-CKA + DoRA + SpecAugment + generate + checkpoint roundtrip)
SMOKE_CFG="s2_kd5_cpqwd_cafe_cka.yaml"
if [[ "${NEEDS_OPEN_60H}" != "true" ]]; then
    SMOKE_CFG="s2_constrained_selective_dora_cka.yaml"
fi

if [[ "${SMOKE_ONLY}" == "true" ]] || ( [[ "${SKIP_SMOKE}" != "true" ]] && [ ! -f "${REPO_DIR}/checkpoints/sprint2_smoke_cpqwd_cka/READY.json" ] ); then
    echo "=== [SMOKE TEST] Verifying GPU CP-QWD + 50Hz w2v-BERT 2.0 CAFE-CKA + DoRA + Generate + Checkpoint Resume (${SMOKE_CFG}) ==="
    rm -rf "${REPO_DIR}/checkpoints/sprint2_smoke_cpqwd_cka"
    "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/configs/${SMOKE_CFG}" \
        --output_dir "${REPO_DIR}/checkpoints/sprint2_smoke_cpqwd_cka" \
        --override experiment.run_id=sprint2_smoke_cpqwd_cka \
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
    echo "=== SPRINT2_GPU_SMOKE_TEST_PASSED ==="
    if [[ "${SMOKE_ONLY}" == "true" ]]; then
        exit 0
    fi
fi

echo "=== [SPRINT2 PHASE 1] Training, Merging, Evaluating & Analyzing ${#SELECTED_CONFIGS[@]} Configuration(s) ==="
for CFG_FILE in "${SELECTED_CONFIGS[@]}"; do
    CFG_PATH="${REPO_DIR}/configs/${CFG_FILE}"
    if [ ! -f "${CFG_PATH}" ]; then
        echo "[ERROR] Missing config file: ${CFG_PATH}" >&2
        exit 1
    fi

    RUN_ID="$("${PY_BIN}" -c "import sys; sys.path.insert(0, '${REPO_DIR}/src'); from pathlib import Path; from s2tt.config import load_config; print(load_config(Path('${CFG_PATH}'))['experiment']['run_id'])")"
    CKPT_DIR="${REPO_DIR}/checkpoints/sprint2_${RUN_ID}"
    EVAL_DIR="${SPRINT2_OUT}/eval_${RUN_ID}"
    DYN_JSON="${DYNAMICS_DIR}/dynamics_${RUN_ID}.json"

    rclone copy "${DRIVE_SPRINT2}/eval_${RUN_ID}" "${EVAL_DIR}" --transfers=4 2>/dev/null || true
    rclone copy "${DRIVE_SPRINT2}/dynamics/dynamics_${RUN_ID}.json" "${DYNAMICS_DIR}/" --transfers=2 2>/dev/null || true

    if [ -f "${EVAL_DIR}/eval_metrics.json" ] && [ -f "${EVAL_DIR}/fleurs_test_preds.jsonl" ] && [ -f "${EVAL_DIR}/vivos_test_preds.jsonl" ] && [ -f "${DYN_JSON}" ]; then
        echo "[SKIP] ${RUN_ID} already has complete eval_metrics, prediction JSONLs, and dynamics JSON."
        update_sprint2_summary
        continue
    fi

    if [ ! -f "${CKPT_DIR}/latest/trainer_state.pt" ] && [ ! -d "${CKPT_DIR}/best_val_unseen" ]; then
        rclone copy "${DRIVE_SPRINT2}/${RUN_ID}" "${CKPT_DIR}" --transfers=4 2>/dev/null || true
    fi

    TARGET_LAST_EP="$("${PY_BIN}" -c "import sys; sys.path.insert(0, '${REPO_DIR}/src'); from pathlib import Path; from s2tt.config import load_config; print(int(load_config(Path('${CFG_PATH}'))['training']['epochs']) - 1)")"
    DONE_EP="-1"
    if [ -f "${CKPT_DIR}/READY.json" ]; then
        DONE_EP="$("${PY_BIN}" -c "import json; print(int(json.load(open('${CKPT_DIR}/READY.json')).get('last_epoch', -1)))")"
    fi

    if [ "${DONE_EP}" -lt "${TARGET_LAST_EP}" ]; then
        RESUME_ARGS=()
        if [ -f "${CKPT_DIR}/latest/trainer_state.pt" ]; then
            LAST_EP="$("${PY_BIN}" -c "import json; print(int(json.load(open('${CKPT_DIR}/latest/trainer_state.json'))['epoch']))")"
            echo "[TRAIN] Exact-resuming ${RUN_ID} from epoch $((LAST_EP + 1))/${TARGET_LAST_EP} ..."
            RESUME_ARGS=(--resume_from_checkpoint "${CKPT_DIR}/latest")
        else
            echo "[TRAIN] Starting ${RUN_ID} (${CFG_FILE}) ..."
        fi
        "${PY_BIN}" "${REPO_DIR}/scripts/train.py" \
            --config "${CFG_PATH}" \
            --output_dir "${CKPT_DIR}" \
            "${RESUME_ARGS[@]}"
    else
        echo "[TRAIN] ${RUN_ID} already completed epoch ${DONE_EP}/${TARGET_LAST_EP}."
    fi

    # Evaluate on VIVOS-test (Full + Unseen) and FLEURS-test with clean FP32->BF16 --merge_lora export
    if [ ! -f "${EVAL_DIR}/eval_metrics.json" ] || [ ! -f "${EVAL_DIR}/fleurs_test_preds.jsonl" ] || [ ! -f "${EVAL_DIR}/vivos_test_preds.jsonl" ]; then
        echo "[EVAL] Evaluating ${RUN_ID} (FP32->BF16 --merge_lora) on vivos_test & fleurs_test ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/evaluate.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${EVAL_DIR}" \
            --eval_sets vivos_test fleurs_test \
            --batch_size 16 \
            --merge_lora
        rclone copy "${EVAL_DIR}" "${DRIVE_SPRINT2}/eval_${RUN_ID}" --transfers=4
    fi

    # Information Dynamics (Encoder Drift L2 & Cross-Modal CKA + t-SNE)
    if [ ! -f "${DYN_JSON}" ]; then
        echo "[DYNAMICS] Computing Encoder Drift L2 & Cross-Modal CKA for ${RUN_ID} ..."
        "${PY_BIN}" "${REPO_DIR}/scripts/analyze_dynamics.py" \
            --config "${CKPT_DIR}/effective_config.yaml" \
            --checkpoint_dir "${CKPT_DIR}/best_val_unseen" \
            --output_dir "${DYNAMICS_DIR}" \
            --max_samples 256 \
            --batch_size 16
        rclone copy "${DYNAMICS_DIR}" "${DRIVE_SPRINT2}/dynamics" --transfers=4
    fi

    update_sprint2_summary
done

echo "=== [SPRINT2 PHASE 2] Scoring WMT22-COMET-DA & 1,000-Resample Paired Bootstrap ==="
ANCHOR_RUN="s2_kd5_cpqwd_cafe_cka"
if [ ! -f "${SPRINT2_OUT}/eval_${ANCHOR_RUN}/fleurs_test_preds.jsonl" ]; then
    # Fall back to whichever Sprint 2 run was just evaluated if KD-5 hasn't run yet
    for CFG_FILE in "${SELECTED_CONFIGS[@]}"; do
        CAND_ID="${CFG_FILE%.yaml}"
        if [ -f "${SPRINT2_OUT}/eval_${CAND_ID}/fleurs_test_preds.jsonl" ]; then
            ANCHOR_RUN="${CAND_ID}"
            break
        fi
    done
fi

if [ -f "${SPRINT2_OUT}/eval_${ANCHOR_RUN}/fleurs_test_preds.jsonl" ]; then
    "${PY_BIN}" "${REPO_DIR}/scripts/score_comet_and_sigtest.py" \
        --stage1_root "${SPRINT2_OUT}" \
        --baselines_dirs "${BASELINES_DIR}" \
        --extra_eval_roots "${STAGE1_OUT}" \
        --fleurs_manifest "${REPO_DIR}/outputs/hybrid_clean/fleurs_test.jsonl" \
        --vivos_manifest "${REPO_DIR}/outputs/hybrid_clean/vivos_test.jsonl" \
        --anchor_run_id "${ANCHOR_RUN}" \
        --n_bootstrap 1000 \
        --output_json "${COMET_DIR}/comet_and_sigtest.json" \
        --output_md "${COMET_DIR}/COMET_AND_SIGTEST_SUMMARY.md"
    rclone copy "${COMET_DIR}" "${DRIVE_SPRINT2}/comet_sigtest" --transfers=4
fi

echo "=== [SPRINT2 PHASE 3] Compiling Final 3-Regime Master Markdown Report ==="
update_sprint2_summary
cat "${SPRINT2_OUT}/SPRINT2_RESULTS_SUMMARY.md"
echo "=== SPRINT2_EXECUTION_ALL_COMPLETE ==="
