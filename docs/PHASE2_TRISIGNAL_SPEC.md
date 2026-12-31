# Technical Design Spec: Phase 2 — Zone-Confined Tri-Signal Adaptation (Whisper-large-v3 S2TT)

> File này là nguồn đặc tả chuẩn duy nhất (Single Source of Truth) cho toàn bộ Sprint 1, 2, 3.
> Mọi mã nguồn mới phải giữ tương thích ngược 100% với codebase Stage-1 hiện có và không ghi đè bất kỳ checkpoint/kết quả cũ nào.

## 1. Bối cảnh Nghiên cứu & Mục tiêu Paper (Interspeech 2027 / ARR)
- **Backbone cố định:** `openai/whisper-large-v3` (1.55B, 128 Mel-bin, Byte-BPE `vocab=51,866`, 50 Hz cố định).
- **Kiến trúc Student cố định:** **4-Zone Selective DoRA** (`17.45M` params = 1.13%) + Whisper `SpecAugment`:
  - `enc_low` (layers 0–15): `r=0` (đóng băng tuyệt đối — bảo toàn âm học phổ quát).
  - `enc_high` (layers 16–31): `r=32, alpha=64` (học ngữ nghĩa/phương ngữ tiếng Việt).
  - `dec_cross` (encoder_attn): `r=32, alpha=64` (cầu nối dịch thuật Việt -> Anh).
  - `dec_self` (self_attn): `r=4, alpha=8` (điều chỉnh nhẹ, tránh học vẹt).
- **Mốc nền Stage-1 cần vượt (FLEURS-test `vi->en`, N=857):**
  - Zero-Shot Whisper-large-v3: `19.91 BLEU / 77.17 COMET`
  - True OOD (VIVOS-Only, 0% FLEURS-train): `18.52 BLEU / 77.70 COMET / 3.38% Rep`
  - Stage-1 Selective v2 + DoRA (22.3h Mixed): `22.38 BLEU / 79.05 COMET / 1.98% Rep`
  - Cascaded (`PhoWhisper-large + NLLB-600M`): `23.02 BLEU / 78.98 COMET`
  - `SeamlessM4T-v2-large` (2.3B Zero-Shot): `25.49 BLEU / 81.90 COMET`
- **3 Nguyên tắc Bất biến (Invariants):**
  1. **Zero-Overhead Deployment:** Mọi tín hiệu phụ (Teacher Encoder, QE, CPO) chỉ dùng lúc huấn luyện. Lúc suy luận bắt buộc merge DoRA ở **FP32 trước khi cast BF16** (`merge_and_unload()`), cho ra 1 model `WhisperForConditionalGeneration` thuần (0 `LoraLayer`, ~3.88 GiB VRAM BS=1).
  2. **KHÔNG hợp nhất trọng số `PhoWhisper-large` vào `Whisper-large-v3`:** `PhoWhisper-large` dựa trên `whisper-large-v2` (80 Mel-bin, `vocab=51,865`), bất tương thích cấu trúc với `large-v3`. Chỉ dùng `PhoWhisper-large` làm ASR trong Teacher B ngoại tuyến.
  3. **Tách bạch chế độ đánh giá & Chống trùng thước đo:**
     - Tách rõ 3 nhóm bảng: **Constrained** (chỉ 22.3h cũ), **Semi-Supervised Mixed** (22.3h + 60h audio mở), và **True OOD** (`include_fleurs_train: false`, chỉ VIVOS-train + 60h audio mở).
     - Không gọi `FLEURS-test` là OOD khi có dùng `FLEURS-train` (gọi là `Human Gold Multi-Domain Benchmark`).
     - Tách biệt QE lọc dữ liệu với thước đo nơ-ron độc lập: nếu Sprint 1 lọc bằng `cometkiwi`, dùng `MetricX-24` (ref-based) + `WMT22-COMET-DA` để đánh giá cuối; nếu Sprint 1 lọc bằng `metricx24_qe`, dùng `WMT22-COMET-DA` làm thước đo nơ-ron độc lập chính.

---

## 2. Đặc tả Kỹ thuật Chặt cho Sprint 1 (Data + Teachers + QE Filtering)

### 2.1. Kiểm tra Dataset Mở trước khi tải
- Trước khi viết loader cố định, kiểm tra thực tế cấu trúc split & tên cột của `nguyendv02/ViMD_Dataset` (~40h, phân tầng Bắc-Trung-Nam) và nguồn phụ (`doof-ferb/vlsp2020_vinai_100h` hoặc `doof-ferb/LSVSC` hoặc `linhtran92/viet_bud500`, ~20h). Hỗ trợ CLI `--secondary_source` để dễ đổi nếu 1 repo bị lỗi/giới hạn.
- Lưu audio 16 kHz mono dạng `.flac` (nhẹ đĩa ~5–7 GB cho 60h).
- Schema chuẩn cho mọi dòng trong `outputs/kd_manifests/cpqwd_60h.jsonl`:
  `{utterance_id, audio_path, duration_sec, source_dataset, dialect_region, vi_asr, en_teacher_a, en_teacher_b, en_target, winner, q_a, q_b, s_agree, rep_a, rep_b, len_pen_a, len_pen_b, score_a, score_b, sample_weight}`

### 2.2. Công thức Toán học Đóng kín cho Bộ lọc Chống Reward Hacking
Với `vi_asr` (từ `PhoWhisper-large`) và ứng viên tiếng Anh `y_k` (`k ∈ {A, B}`):
- **Lọc cứng (loại ngay trước khi chấm điểm):**
  - `y_k` rỗng hoặc `< 2` từ; hoặc chứa ký tự CJK (`[\u4e00-\u9fff]`); hoặc có bất kỳ 4-gram nào lặp `>= 3` lần; hoặc `word_ratio = len(en_words) / max(len(vi_words), 1)` nằm ngoài `[0.35, 2.80]`.
  - Nếu cả A và B bị loại cứng -> bỏ mẫu. Nếu chỉ 1 bản qua lọc cứng -> chỉ giữ bản qua nếu `q_qe >= 0.70`, nhưng không đưa vào tập cặp CPO.
- **Công thức `rep_penalty(y)` ∈ [0.0, 1.0]:**
  - Lấy `n = 4` (nếu `len(words) < 6` thì dùng `n = 3`).
  - `rep_penalty(y) = 1.0 - (len(set(ngrams)) / len(ngrams))` nếu `len(ngrams) > 0` else `0.0`.
- **Công thức `len_anomaly(vi_asr, y)` ∈ [0.0, 1.0]:**
  - `r = len(en_words) / max(len(vi_words), 1)`.
  - Vùng bình thường Việt->Anh là `[0.60, 1.50]` -> phạt `0.0`.
  - Nếu `r < 0.60`: `clip((0.60 - r) / (0.60 - 0.35), 0.0, 1.0)`.
  - Nếu `r > 1.50`: `clip((r - 1.50) / (2.80 - 1.50), 0.0, 1.0)`.
- **Độ đồng thuận chéo `s_agree` ∈ [0.0, 1.0]:**
  - `s_agree = sacrebleu.sentence_chrf(y_A, [y_B], word_order=2).score / 100.0` (đối xứng hóa bằng trung bình `(chrf(A,B) + chrf(B,A)) / 200.0`).
- **Điểm tổng hợp `S(y_k)`:**
  - `S(y_k) = clip(0.65 * q_qe(vi_asr, y_k) + 0.25 * s_agree - 0.10 * rep_penalty(y_k) - 0.10 * len_anomaly(vi_asr, y_k), 0.0, 1.0)`
- **Trọng số mềm CP-QWD:**
  - `y_star = y_A if S(y_A) >= S(y_B) else y_B`, `S_star = max(S(y_A), S(y_B))`.
  - `sample_weight = clip((S_star - tau) / (1.0 - tau), 0.0, 1.0)` với `tau = 0.45`; loại mẫu `sample_weight <= 0.0`.
- **Lọc cặp CP-CPO (`cpcpo_pairs_60h.jsonl`):**
  - Cả `y_A` và `y_B` đều qua lọc cứng; `margin = |S(y_A) - S(y_B)| >= 0.06`; `S(y_w) >= 0.65`. Sắp giảm dần theo `margin`, giữ tối đa `20,000` cặp.
  - Song song lưu thêm trường `winner_qe_only` (chọn chỉ theo `q_qe` không tính `s_agree`, `rep_penalty`, `len_anomaly`) để phục vụ ablation chống Reward Hacking ở Sprint 3.

### 2.3. Quy cách Bắt buộc cho `MetricX-24` (`google/metricx-24-hybrid-large-v2p6-bfloat16`)
- **CẢNH BÁO:** Không dùng `AutoModelForSequenceClassification` hay `.generate()`.
- Cài đặt lớp `MT5ForRegression` đúng chuẩn Google MetricX-24:
  - Nạp `MT5ForConditionalGeneration` (hoặc `MT5Model` + `lm_head`) và tokenizer `google/mt5-xl` (hoặc tokenizer kèm theo repo; kiểm tra `config.json` của repo HF).
  - Định dạng input chuỗi:
    - Chế độ QE: `"source: {src} candidate: {hyp}"`
    - Chế độ Reference-based: `"source: {src} candidate: {hyp} reference: {ref}"`
  - Truyền `decoder_input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=device)` (pad/start token `0`), lấy `logits[:, 0, 250089]` (token `<extra_id_10>` của mT5), rồi `torch.clamp(score, 0.0, 25.0)`.
  - Đảo chiều về `[0, 1]` cho QE: `q_qe = clip(1.0 - raw_score / 25.0, 0.0, 1.0)`.
  - **Bắt buộc có sanity test tự động trước khi chạy full:** test 3 cặp mẫu (dịch đúng, dịch sai nghĩa, dịch lặp) và assert `raw_score(good) < raw_score(bad) - 5.0` (chứng minh model nạp đúng trọng số và đọc đúng token ID).

---

## 3. Đặc tả Kỹ thuật Chặt cho Sprint 2 (CP-QWD + CAFE-CKA)

### 3.1. Trích xuất 50 Hz Pre-Adapter từ `w2v-BERT 2.0` (`SeamlessM4T-v2-large`)
- Nạp `SeamlessM4Tv2Model.from_pretrained("facebook/seamless-m4t-v2-large", torch_dtype=torch.bfloat16)`, chỉ giữ lại `teacher_enc = model.speech_encoder`, `del model`, `teacher_enc.eval()`, `requires_grad_(False)` (~1.2 GiB VRAM).
- **Tránh tuyệt đối bẫy 6.25 Hz:** KHÔNG lấy output cuối sau `teacher_enc.adapter`. Gắn forward hook trực tiếp lên `teacher_enc.encoder.layers[idx]` (24 tầng `SeamlessM4Tv2ConformerEncoder`, `d=1024`, **50 Hz**) cho `idx ∈ [13, 17, 21, 23]`.
- Assert runtime lần đầu: shape mỗi hook Teacher là `(B, T_t, 1024)` với `T_t ≈ round(duration_sec * 50)` (không bị chia 8), và shape mỗi hook Whisper Student ở `model.encoder.layers[idx]` (`idx ∈ [19, 23, 27, 31]`) là `(B, 1500, 1280)`.
- Cắt khung hợp lệ cho từng mẫu `i`: `T_valid = min(int(round(duration_i * 50)), T_t_valid_i, 1500)` trước khi nối batch thành `X: (N, 1280)` và `Y: (N, 1024)` ở **FP32** để tính Linear CKA.
- `SpecAugment` chỉ bật trên Whisper Student; đầu vào `SeamlessM4TFeatureExtractor` cho Teacher phải giữ **âm thanh sạch không mask**.

### 3.2. Tỷ lệ Trộn Dữ liệu (Data Mixing)
- Thêm cấu hình YAML `data.fleurs_upsample_factor` (mặc định `2` khi chạy Mixed `22.3h + 60h`, và `0` khi chạy True OOD `include_fleurs_train: false`) để tránh tập vàng `FLEURS-train` (2,923 câu) bị loãng xuống dưới 6% so với 60h pseudo-labels.
- Dữ liệu vàng `FLEURS-train` và `VIVOS-train` có `sample_weight = 1.0`.

---

## 4. Đặc tả Kỹ thuật Chặt cho Sprint 3 (Zone-Confined CP-CPO)

### 4.1. Prefix Masking & Shared Encoder trong Whisper CPO
- Chạy `enc_out = whisper.model.encoder(input_features)` **đúng 1 lần** mỗi batch (bọc `torch.no_grad()` khi `freeze_encoder_during_cpo: true`).
- Khi truyền `y_w` và `y_l` qua Decoder với `encoder_outputs=BaseModelOutput(last_hidden_state=enc_out)`:
  - **Bắt buộc mask `-100` toàn bộ token tiền tố Whisper** (`<|startoftranscript|>`, `<|vi|>`, `<|translate|>`, `<|notimestamps|>`) và toàn bộ token padding phía sau EOS, **chỉ giữ token tiếng Anh mục tiêu + token `<|endoftext|>` thật ở cuối câu**.
  - Kiểm tra kỹ phép dịch vị trí logits (`logits[:, :-1, :]` đối chiếu `labels[:, 1:]` hoặc khớp chính xác cơ chế `shift_tokens_right` của `WhisperForConditionalGeneration` đang dùng ở `trainer.py`).
  - Tính `avg_logp(y|x) = sum(token_logp * valid_mask) / valid_mask.sum().clamp(min=1)`.
- Với `length_norm: true` (khuyến nghị mặc định): `beta = 2.0, margin_gamma = 0.2, lambda_nll = 1.0, lr = 2e-5, epochs = 2..3`.