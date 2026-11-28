# Quy chuẩn dự án: Asymmetric Dual-LoRA trên Whisper-large-v3 (S2TT Việt–Anh Low-Resource)

## 1. Phạm vi & Stack công nghệ
- **Đề tài**: Direct Speech-to-Text Translation (S2TT) Việt–Anh tài nguyên thấp (Low-Resource) sử dụng kiến trúc **Asymmetric Dual-LoRA** trên nền `openai/whisper-large-v3`.
- **Môi trường phát triển**: Code trên Windows (Antigravity); thực nghiệm GPU trên **Marimo Molab**; lưu trữ dataset và checkpoint trên Google Drive qua **Rclone**.
- **Stack bắt buộc**:
  - **PyTorch** (sử dụng bản GPU native có sẵn trên Molab, không tự ý cài đè).
  - **HuggingFace**: `transformers`, `peft`, `datasets`, `accelerate`.
  - **Đánh giá**: `sacrebleu` (ưu tiên chuẩn SacreBLEU cho mọi báo cáo BLEU/chrF++).

## 2. Quy định bắt buộc khi đưa lệnh chạy trên Marimo Molab
Mọi lệnh mà agent cung cấp để người dùng chạy trên Terminal Molab phải tuân thủ **đầy đủ** các yêu cầu sau:
1. **Lệnh Bash đầy đủ đường dẫn & độc lập**: Phải có đầy đủ đường dẫn tuyệt đối (ví dụ `/home/marimo/<REPO_NAME>/...`) và tự xác định Python interpreter (`/tmp/uv-venv/bin/python` hoặc `which python3`), chạy được ngay trong một terminal mở mới mà **không phụ thuộc** vào biến shell (`$PY`, `$WORK`, `$RUN`, v.v.) đã khai báo ở terminal trước đó.
2. **Kèm lệnh kiểm tra trạng thái, log và VRAM**: Bất cứ khi nào cung cấp lệnh khởi chạy training/evaluation nền (dùng `nohup` và `PYTHONUNBUFFERED=1`), phải luôn đi kèm:
   - Lệnh xem log trực tiếp (`tail -n 80 -f <full_log_path>`).
   - Lệnh kiểm tra process còn sống theo PID file (`ps -p "$(cat <full_pid_path>)" ...`).
   - Lệnh kiểm tra GPU/VRAM (`nvidia-smi`).
3. **Kèm hướng dẫn Resume**: Mọi lệnh chạy training dài đều phải đi kèm lệnh/cách khôi phục (`rclone copy` từ Drive + `--resume_from_checkpoint`) trong trường hợp phiên Molab bị ngắt giữa chừng.
4. **Không ghi đè PyTorch native**: Không đưa `torch`, `torchvision`, `torchaudio` vào lệnh `pip install` trên Molab trừ khi đã kiểm tra và xác nhận runtime chưa có CUDA PyTorch.

## 3. An toàn mã nguồn, tái lập & bảo mật
- **Tuyệt đối không commit secrets**: Không đưa OAuth `client_id`, `client_secret`, `refresh_token`, `rclone.conf`, `.env`, hoặc GitHub PAT vào mã nguồn, config hay tài liệu Markdown.
- **Line ending cho Shell Scripts**: Mọi file `*.sh` phải giữ chuẩn **LF** (được ép bởi `.gitattributes`), không tạo file `.sh` có CRLF.
- **Smoke test trước khi train full**: Không coi kiểm tra `import` là smoke test. Luôn chạy smoke test thực tế trên GPU (forward/backward + generate + tính `sacrebleu` + lưu và load lại checkpoint) trước khi khởi chạy phiên train đầy đủ.
- **Tính tái lập (Reproducibility)**: Ghi lại commit hash, seed, hyperparameter và effective config cho mỗi run; không thay đổi recipe (effective batch size, LR schedule, LoRA ranks/targets) khi exact-resume.
- **Tham khảo quy trình vận hành Molab**: Luôn kích hoạt và tuân thủ skill `molab-s2tt-runner` tại `.agents/skills/molab-s2tt-runner/SKILL.md` khi thiết lập phiên Molab, đồng bộ Rclone, backup hoặc resume checkpoint.
