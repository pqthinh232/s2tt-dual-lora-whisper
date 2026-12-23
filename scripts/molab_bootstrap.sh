#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="s2tt-dual-lora-whisper"
REPO_URL="https://github.com/pqthinh232/${REPO_NAME}.git"
BRANCH="${1:-main}"
REPO_DIR="/home/marimo/${REPO_NAME}"

echo "=== [1/5] Checking GPU & Native Python ==="
nvidia-smi
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
echo "PYTHON_BIN=${PY_BIN}"
"${PY_BIN}" -c 'import sys, torch; print("exe:", sys.executable, "| torch:", torch.__version__, "| cuda:", torch.version.cuda, "| avail:", torch.cuda.is_available()); print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_GPU")'

echo "=== [2/5] Syncing Git Repo (${BRANCH}) ==="
if [ ! -d "${REPO_DIR}/.git" ]; then
  git clone -b "${BRANCH}" "${REPO_URL}" "${REPO_DIR}"
fi
cd "${REPO_DIR}"
git fetch origin
git checkout "${BRANCH}"
git pull origin "${BRANCH}"
git log --oneline -1

if [ -L "/marimo/${REPO_NAME}" ] || [ -z "$(ls -A "/marimo/${REPO_NAME}" 2>/dev/null)" ]; then
  rm -rf "/marimo/${REPO_NAME}" 2>/dev/null || true
  ln -s "${REPO_DIR}" "/marimo/${REPO_NAME}" 2>/dev/null || true
fi

echo "=== [3/5] Verifying LF Line Endings for *.sh ==="
"${PY_BIN}" - <<'PY'
from pathlib import Path
root = Path("/home/marimo/s2tt-dual-lora-whisper")
bad = [str(p) for p in root.rglob("*.sh") if b"\r\n" in p.read_bytes()]
assert not bad, f"CRLF detected in shell scripts: {bad}"
print("ALL_SH_LF_OK")
PY

echo "=== [4/5] Installing S2TT Dependencies (Preserving Native GPU PyTorch & NumPy) ==="
mkdir -p "${REPO_DIR}/data" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${REPO_DIR}/outputs"
TORCH_VER_BEFORE="$("${PY_BIN}" -c 'import importlib.metadata; print(importlib.metadata.version("torch"))')"
NUMPY_VER_BEFORE="$("${PY_BIN}" -c 'import importlib.metadata; print(importlib.metadata.version("numpy"))')"
printf "torch==%s\nnumpy==%s\n" "${TORCH_VER_BEFORE}" "${NUMPY_VER_BEFORE}" > /tmp/pip_native_constraints.txt

"${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt \
  "transformers>=5.6.0" peft "datasets<4.0.0" accelerate sacrebleu soundfile librosa evaluate pyyaml scikit-learn matplotlib pytest sentencepiece protobuf

if ! "${PY_BIN}" -c "import comet" >/dev/null 2>&1; then
  echo "[DEPS] Installing unbabel-comet (--no-deps, preserving native PyTorch ${TORCH_VER_BEFORE} & NumPy ${NUMPY_VER_BEFORE}) ..."
  "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c /tmp/pip_native_constraints.txt \
    "pytorch-lightning>=2.2.0" "torchmetrics>=0.10.0" "jsonargparse[signatures]>=3.13.1" "entmax>=1.3" "scipy>=1.11.0"
  "${PY_BIN}" -m pip install -q --no-deps unbabel-comet
fi

"${PY_BIN}" -c 'import importlib.metadata, torch, numpy, transformers, peft, datasets, sacrebleu, comet; assert torch.cuda.is_available(), "CUDA lost!"; print("DEPS_OK | CUDA:", torch.cuda.is_available(), "| torch:", importlib.metadata.version("torch"), "| numpy:", importlib.metadata.version("numpy"), "| transformers:", transformers.__version__, "| peft:", peft.__version__, "| comet: OK")'

echo "=== [5/5] Ensuring Rclone Is Installed ==="
if ! command -v rclone >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    curl -fsSL https://rclone.org/install.sh | sudo bash
  else
    mkdir -p "$HOME/.local/bin"
    curl -fsSL -o /tmp/rclone.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip
    unzip -qo /tmp/rclone.zip -d /tmp/rclone_extract
    cp /tmp/rclone_extract/rclone-*-linux-amd64/rclone "$HOME/.local/bin/rclone"
    chmod +x "$HOME/.local/bin/rclone"
    rm -rf /tmp/rclone.zip /tmp/rclone_extract
  fi
fi
export PATH="$HOME/.local/bin:$PATH"
rclone version | head -n 2

echo "=== BOOTSTRAP_COMPLETE ==="
echo "Next: create/source \$HOME/env_rclone.sh and verify with: rclone lsd gdrive:"
