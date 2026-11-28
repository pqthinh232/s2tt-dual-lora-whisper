---
name: molab-s2tt-runner
description: >-
  Run, monitor, back up, and resume Low-Resource Vietnamese-English S2TT experiments
  (Asymmetric Dual-LoRA on Whisper-large-v3) on Marimo Molab GPU using Git, Rclone
  Google Drive sync, and nohup background jobs. Use when setting up a Molab GPU
  session, verifying native PyTorch/CUDA, configuring Rclone via environment variables
  or local uncommitted config, running smoke tests, launching background training,
  or restoring checkpoints after a session disconnect.
---

# Molab S2TT Runner (Asymmetric Dual-LoRA trên Whisper-large-v3)

Runbook chuẩn cho quy trình code trên Windows (Antigravity) → đẩy Git → chạy thực nghiệm GPU trên **Marimo Molab** → đồng bộ dataset & checkpoint qua **Rclone (Google Drive)** → chạy nền bằng `nohup` → backup & resume an toàn khi đứt phiên.

## 1. Nguyên tắc cốt lõi & Môi trường Molab

- **Ưu tiên Terminal Bash trên Molab**: Mọi thao tác setup, smoke test, train, monitor và sync đều chạy qua Terminal Molab; không dồn training loop vào cell notebook.
- **Không cài đè PyTorch GPU native**: Luôn kiểm tra Python interpreter và PyTorch/CUDA có sẵn trên Molab trước (`/tmp/uv-venv/bin/python` hoặc `which python`). Không tạo `.venv` mới trên Drive, không chạy `pip install torch` trừ khi môi trường thực sự thiếu CUDA Torch.
- **Mọi lệnh phải độc lập (self-contained)**: Dùng đường dẫn đầy đủ (ví dụ `/home/marimo/<REPO_NAME>`), không giả định biến môi trường `$PY`, `$WORK`, `$RUN` còn tồn tại ở terminal mới.
- **Line endings cho shell script (`*.sh`)**: Vì code trên Windows, mọi file `.sh` bắt buộc dùng **LF** (không dùng CRLF — CRLF sẽ gây lỗi `set: pipefail: invalid option name` trên Linux). Luôn kiểm tra bytes trước khi chạy.
- **Bảo mật tuyệt đối**: Không bao giờ ghi cứng OAuth `client_id`, `client_secret`, `refresh_token`, `rclone.conf`, hay GitHub PAT vào repo, script, hay tài liệu Skill. Chỉ nạp qua **biến môi trường** hoặc file local nằm trong `.gitignore` (ví dụ `~/.config/rclone/rclone.conf` hoặc `~/env_rclone.sh`).
- **Tách biệt code và artifact**: Code đi qua Git; dataset, checkpoint, logs, predictions và metrics đi qua Google Drive (Rclone). Không giải nén/clone đè lên thư mục đang chứa checkpoint chưa backup.

---

## 2. Kiểm tra môi trường GPU & Interpreter trên Molab

Mở **Terminal** trong phiên Molab đã bật GPU + Internet, chạy lệnh sau để kiểm tra GPU, interpreter native và PyTorch/CUDA:

```bash
nvidia-smi
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
echo "PYTHON_BIN=$PY_BIN"
"$PY_BIN" -c 'import sys, torch; print("exe:", sys.executable); print("torch:", torch.__version__, "cuda:", torch.version.cuda, "avail:", torch.cuda.is_available()); print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_GPU")'
```

**Tiêu chí đạt**:
- `nvidia-smi` hiển thị GPU hợp lệ và VRAM trống.
- `torch.cuda.is_available()` trả về `True`.

---

## 3. Clone / Pull Git Repo & Symlink vào cây thư mục Molab

Thay `<GITHUB_REPO_URL>`, `<REPO_NAME>`, và `<BRANCH>` bằng thông tin repo thực tế (với repo private, nạp `GITHUB_TOKEN` qua env var, không lưu vào shell history/file commit):

```bash
REPO_NAME="<REPO_NAME>"
REPO_DIR="/home/marimo/${REPO_NAME}"
BRANCH="<BRANCH>"

if [ ! -d "${REPO_DIR}/.git" ]; then
  git clone -b "${BRANCH}" "<GITHUB_REPO_URL>" "${REPO_DIR}"
fi

cd "${REPO_DIR}"
git fetch origin
git checkout "${BRANCH}"
git pull origin "${BRANCH}"
git log --oneline -1

# Symlink vào /marimo/<REPO_NAME> để xem trực tiếp trên cây thư mục bên trái của Molab
# Chỉ tạo symlink nếu đích là symlink cũ hoặc thư mục rỗng (tránh ghi đè dữ liệu)
if [ -L "/marimo/${REPO_NAME}" ] || [ -z "$(ls -A "/marimo/${REPO_NAME}" 2>/dev/null)" ]; then
  rm -rf "/marimo/${REPO_NAME}" 2>/dev/null || true
  ln -s "${REPO_DIR}" "/marimo/${REPO_NAME}" 2>/dev/null || true
fi
```

### Kiểm tra LF cho toàn bộ `*.sh` và cài dependencies (không đè PyTorch)

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"

# 1. Kiểm tra CRLF trong mọi file .sh
"$PY_BIN" - <<'PY'
from pathlib import Path
root = Path("/home/marimo/<REPO_NAME>")
bad = [str(p) for p in root.rglob("*.sh") if b"\r\n" in p.read_bytes()]
assert not bad, f"CRLF detected in shell scripts: {bad}"
print("ALL_SH_LF_OK")
PY

# 2. Cài thư viện S2TT cần thiết (không cài đè torch)
"$PY_BIN" -m pip install -q --no-deps --upgrade-strategy only-if-needed 2>/dev/null || true
"$PY_BIN" -m pip install -q transformers peft "datasets<4.0.0" accelerate sacrebleu soundfile librosa evaluate
```

> Lưu ý: Nếu môi trường dùng `uv`, có thể thay `"$PY_BIN" -m pip install` bằng `uv pip install --python "$PY_BIN" ...`. Sau khi cài xong, chạy lại lệnh kiểm tra `torch.cuda.is_available()` ở Mục 2 để chắc chắn PyTorch GPU không bị thay đổi.

---

## 4. Cài đặt & Cấu hình Rclone (Google Drive) không lộ Secret

### 4.1. Cài đặt Rclone (hỗ trợ cả có và không có `sudo`)

```bash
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
rclone version
```

### 4.2. Nạp cấu hình Google Drive an toàn (chọn 1 trong 2 cách)

**Cách A — Qua Biến môi trường (Khuyến nghị nếu Molab có Secrets hoặc dán thủ công vào terminal):**
```bash
export RCLONE_CONFIG_GDRIVE_TYPE="drive"
export RCLONE_CONFIG_GDRIVE_SCOPE="drive"
export RCLONE_CONFIG_GDRIVE_CLIENT_ID="<YOUR_GOOGLE_OAUTH_CLIENT_ID>"
export RCLONE_CONFIG_GDRIVE_CLIENT_SECRET="<YOUR_GOOGLE_OAUTH_CLIENT_SECRET>"
export RCLONE_CONFIG_GDRIVE_TOKEN='{"access_token":"...","token_type":"Bearer","refresh_token":"...","expiry":"..."}'
```

**Cách B — Qua file local không commit (`~/env_rclone.sh` hoặc `~/.config/rclone/rclone.conf`):**
Tạo file `~/env_rclone.sh` bên ngoài thư mục Git (hoặc nằm trong `.gitignore`), `chmod 600 ~/env_rclone.sh`, rồi nạp:
```bash
source "$HOME/env_rclone.sh"
```

### 4.3. Kiểm tra kết nối & Làm mới Token khi hết hạn (`invalid_grant`)

```bash
export PATH="$HOME/.local/bin:$PATH"
rclone lsd gdrive:
```

Nếu Google OAuth app ở chế độ *Testing* (token hết hạn sau ~7 ngày và báo `invalid_grant`):
1. Trên **máy Windows cá nhân** (có trình duyệt), chạy:
   ```powershell
   rclone authorize "drive" "<YOUR_GOOGLE_OAUTH_CLIENT_ID>" "<YOUR_GOOGLE_OAUTH_CLIENT_SECRET>"
   ```
2. Đăng nhập Gmail (đã thêm vào *Test users* trong Google Cloud Console) → bấm Allow → copy đoạn JSON token nằm giữa `--->` và `<---End paste`.
3. Cập nhật `RCLONE_CONFIG_GDRIVE_TOKEN` (hoặc `~/.config/rclone/rclone.conf`) trên Molab rồi chạy lại `rclone lsd gdrive:`.

---

## 5. Stage Data & Smoke Test bắt buộc (Trước khi train full)

### 5.1. Đồng bộ dataset từ Google Drive về local Molab

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
mkdir -p "${REPO_DIR}/data" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints" "${REPO_DIR}/outputs"
rclone copy "gdrive:<DRIVE_DATA_DIR>" "${REPO_DIR}/data" -P --transfers=8
```

### 5.2. Smoke Test toàn trình (Không chỉ import-only)

Trước mỗi lần chạy chính thức, **bắt buộc** chạy một phiên smoke test ngắn (ví dụ 10–20 mẫu, 1–2 bước cập nhật) và xác nhận đủ 5 bước:
1. Nạp `openai/whisper-large-v3` lên GPU + gắn Asymmetric Dual-LoRA (encoder rank/target riêng và decoder rank/target riêng) thành công, in rõ số lượng và tỉ lệ trainable parameters.
2. Forward + backward + optimizer step chạy trên GPU không OOM, loss hữu hạn (không NaN/Inf).
3. Generation (`model.generate` với `language="vi"`, `task="translate"`) sinh được câu tiếng Anh hợp lệ.
4. Tính được điểm **SacreBLEU** trên tập validation nhỏ.
5. Lưu checkpoint (gồm adapter weights, optimizer, scheduler, epoch/step, RNG state, config) và **load lại để resume 1 bước** thành công.

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
cd "${REPO_DIR}"
PYTHONUNBUFFERED=1 "$PY_BIN" scripts/train.py \
  --config configs/smoke.yaml \
  --output_dir "${REPO_DIR}/checkpoints/smoke_test" \
  2>&1 | tee "${REPO_DIR}/logs/smoke_test.log"
```

---

## 6. Chạy Train nền bằng `nohup`, Giám sát Log & VRAM

Luôn đặt `RUN_ID` riêng cho từng thí nghiệm (không ghi đè run cũ), dùng `PYTHONUNBUFFERED=1`, lưu PID ra file và kiểm tra ngay sau khi khởi chạy:

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
RUN_ID="dual_lora_vi_en_exp01"
PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"

mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints/${RUN_ID}"
cd "${REPO_DIR}"

nohup env PYTHONUNBUFFERED=1 "$PY_BIN" scripts/train.py \
  --config configs/exp01.yaml \
  --output_dir "${REPO_DIR}/checkpoints/${RUN_ID}" \
  > "${REPO_DIR}/logs/${RUN_ID}.log" 2>&1 &

echo $! > "${REPO_DIR}/logs/${RUN_ID}.pid"
sleep 3
ps -p "$(cat "${REPO_DIR}/logs/${RUN_ID}.pid")" -o pid,etime,cmd
```

### Lệnh theo dõi tiến độ, log và VRAM (chạy độc lập ở bất kỳ terminal nào)

```bash
# Xem log trực tiếp (Ctrl+C chỉ thoát tail, KHÔNG dừng train)
tail -n 80 -f "/home/marimo/<REPO_NAME>/logs/dual_lora_vi_en_exp01.log"

# Kiểm tra process còn sống & tài nguyên GPU/VRAM
ps -p "$(cat /home/marimo/<REPO_NAME>/logs/dual_lora_vi_en_exp01.pid)" -o pid,stat,etime,%cpu,%mem,cmd
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader

# Dừng an toàn đúng tiến trình (KHÔNG dùng pkill python toàn runtime)
kill -TERM "$(cat /home/marimo/<REPO_NAME>/logs/dual_lora_vi_en_exp01.pid)"
```

---

## 7. Backup Checkpoint sang Google Drive

- **Nguyên tắc an toàn**:
  - Training script nên lưu checkpoint theo kiểu **atomic** (ghi vào thư mục tạm `.tmp` rồi rename) và luôn giữ đủ: `adapter_model`, `optimizer.pt`, `scheduler.pt`, `trainer_state.json`, `rng_state.pth`, `effective_config.yaml`, `metrics.json`.
  - Đồng bộ lên Google Drive sau mỗi epoch/eval (hoặc qua vòng lặp backup chạy nền độc lập bằng `nohup`), loại trừ cache/file tạm.
  - Ghi file marker `READY.json` sau cùng để biết bản backup hoàn tất trọn vẹn.

### Backup thủ công / cuối run (hoặc tích hợp cuối script `.sh`):

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
RUN_ID="dual_lora_vi_en_exp01"
DRIVE_RUN_DIR="gdrive:<DRIVE_ROOT>/runs/${RUN_ID}"

export PATH="$HOME/.local/bin:$PATH"
[ -f "$HOME/env_rclone.sh" ] && source "$HOME/env_rclone.sh"

rclone copy "${REPO_DIR}/checkpoints/${RUN_ID}" "${DRIVE_RUN_DIR}/checkpoints" \
  --exclude "*.tmp/**" --exclude "*.pid" --exclude "*cache*/**" -P --transfers=4

rclone copy "${REPO_DIR}/logs/${RUN_ID}.log" "${DRIVE_RUN_DIR}/logs/" -P
```

### Backup định kỳ chạy nền bằng `nohup` (mỗi 10 phút)

```bash
REPO_DIR="/home/marimo/<REPO_NAME>"
RUN_ID="dual_lora_vi_en_exp01"
DRIVE_RUN_DIR="gdrive:<DRIVE_ROOT>/runs/${RUN_ID}"

nohup bash -c '
  export PATH="$HOME/.local/bin:$PATH"
  [ -f "$HOME/env_rclone.sh" ] && source "$HOME/env_rclone.sh"
  while true; do
    if [ -d "'"${REPO_DIR}/checkpoints/${RUN_ID}"'" ]; then
      echo "[$(date -Iseconds)] SYNC_START"
      rclone copy "'"${REPO_DIR}/checkpoints/${RUN_ID}"'" "'"${DRIVE_RUN_DIR}/checkpoints"'" \
        --exclude "*.tmp/**" --exclude "*.pid" --transfers=4
      rclone copy "'"${REPO_DIR}/logs/${RUN_ID}.log"'" "'"${DRIVE_RUN_DIR}/logs/"'"
      echo "[$(date -Iseconds)] BACKUP_COMPLETE"
    fi
    sleep 600
  done
' > "${REPO_DIR}/logs/${RUN_ID}_backup.log" 2>&1 &
echo $! > "${REPO_DIR}/logs/${RUN_ID}_backup.pid"
```

---

## 8. Quy trình Resume khi đứt Session Molab

Khi Molab thu hồi runtime hoặc mất phiên, thực hiện **đúng thứ tự** sau (tuyệt đối **không** bật backup worker trước khi restore xong để tránh ghi đè checkpoint trên Drive):

1. **Khởi tạo lại môi trường** (Mục 2 → Mục 3 → Mục 4): Kiểm tra `nvidia-smi` & Python/CUDA, `git clone/pull` đúng commit/branch của run, cài dependencies không đè PyTorch, cấu hình lại `rclone`.
2. **Stage lại dataset** (Mục 5.1) nếu local storage bị xóa.
3. **Restore checkpoint mới nhất từ Google Drive**:
   ```bash
   REPO_DIR="/home/marimo/<REPO_NAME>"
   RUN_ID="dual_lora_vi_en_exp01"
   DRIVE_RUN_DIR="gdrive:<DRIVE_ROOT>/runs/${RUN_ID}"

   export PATH="$HOME/.local/bin:$PATH"
   [ -f "$HOME/env_rclone.sh" ] && source "$HOME/env_rclone.sh"

   mkdir -p "${REPO_DIR}/checkpoints/${RUN_ID}" "${REPO_DIR}/logs"
   rclone copy "${DRIVE_RUN_DIR}/checkpoints" "${REPO_DIR}/checkpoints/${RUN_ID}" -P --transfers=4
   ls -lh "${REPO_DIR}/checkpoints/${RUN_ID}"
   ```
4. **Kiểm tra checkpoint & tiếp tục train (`--resume_from_checkpoint`)**:
   Không thay đổi batch size, gradient accumulation, LR schedule hay LoRA config khi exact-resume.
   ```bash
   REPO_DIR="/home/marimo/<REPO_NAME>"
   RUN_ID="dual_lora_vi_en_exp01"
   PY_BIN="$( [ -x /tmp/uv-venv/bin/python ] && echo /tmp/uv-venv/bin/python || command -v python3 || command -v python )"
   cd "${REPO_DIR}"

   nohup env PYTHONUNBUFFERED=1 "$PY_BIN" scripts/train.py \
     --config configs/exp01.yaml \
     --output_dir "${REPO_DIR}/checkpoints/${RUN_ID}" \
     --resume_from_checkpoint "${REPO_DIR}/checkpoints/${RUN_ID}/latest" \
     >> "${REPO_DIR}/logs/${RUN_ID}.log" 2>&1 &

   echo $! > "${REPO_DIR}/logs/${RUN_ID}.pid"
   sleep 3
   tail -n 30 "${REPO_DIR}/logs/${RUN_ID}.log"
   ```
5. **Bật lại backup worker** (Mục 7) sau khi đã xác nhận log resume load checkpoint thành công và bước train mới đang chạy bình thường.

---

## 9. Bảng xử lý sự cố thường gặp

| Dấu hiệu | Nguyên nhân & Cách xử lý |
|---|---|
| `set: pipefail: invalid option name` hoặc `\r: command not found` | File `.sh` có CRLF do chỉnh trên Windows. Kiểm tra `.gitattributes` (`*.sh text eol=lf`), chuyển về LF rồi commit/pull lại. |
| `torch.cuda.is_available()` là `False` sau khi `pip install` | `pip` đã cài đè bản PyTorch CPU. Kiểm tra `pip list | grep torch`; không cài lại `torch` khi setup dependencies trên Molab. |
| `rclone` báo `invalid_grant` hoặc `token expired` | OAuth token (Testing app) đã hết hạn sau ~7 ngày. Chạy lại `rclone authorize` trên Windows và cập nhật env var/config trên Molab. |
| Không thấy thư mục repo ở sidebar bên trái Molab | Repo đang ở `/home/marimo/<REPO_NAME>` chưa có symlink. Chạy `ln -sfn /home/marimo/<REPO_NAME> /marimo/<REPO_NAME>` (nếu `/marimo/<REPO_NAME>` trống hoặc là symlink). |
| `tail -f` đứng yên không ra log mới | Python đang buffer output hoặc process đã chết/OOM. Kiểm tra `ps -p $(cat ...pid)` và `nvidia-smi`; luôn chạy với `PYTHONUNBUFFERED=1`. |
| CUDA Out of Memory (OOM) với `whisper-large-v3` | Bật `bf16`/`fp16`, bật `gradient_checkpointing`, giảm `per_device_train_batch_size` và tăng `gradient_accumulation_steps` (giữ nguyên effective batch size). |
