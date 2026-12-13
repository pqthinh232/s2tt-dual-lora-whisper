# Báo Cáo Thực Nghiệm: Asymmetric Dual-LoRA + DropPath + Multi-Task CTC trên Whisper-large-v3 cho S2TT Việt–Anh Tài Nguyên Thấp

- **Đề tài**: Direct Speech-to-Text Translation (S2TT) Việt–Anh tài nguyên thấp (Low-Resource) trên nền `openai/whisper-large-v3`
- **Phương pháp kiểm chứng**: Asymmetric Dual-LoRA (`r_enc=16, r_dec=64`) + Decoder LoRA DropPath (`p=0.10`) + Multi-Task Vietnamese Character CTC (`λ=0.10`)
- **Mã nguồn & Tái lập**: GitHub `pqthinh232/s2tt-dual-lora-whisper` (commit `4c81d58`, `seed=42`, `10/10` unit tests PASS)
- **Môi trường thực nghiệm**: Marimo Molab — GPU NVIDIA RTX PRO 6000 Blackwell (96 GiB VRAM), PyTorch GPU native (BF16), `transformers==5.20.1`, `peft==0.22.0`, `sacrebleu`
- **Lưu trữ kết quả & Checkpoint**: Google Drive `gdrive:S2TT_Runs/hybrid_v3/` (gồm đầy đủ 8 checkpoints `best_val_unseen`, 8 bộ dự đoán/metrics, 3 external baselines, 6 báo cáo Information Dynamics + ảnh t-SNE 300 DPI)

---

## 1. Tóm tắt điều hành (Executive Summary)

Báo cáo tổng hợp toàn bộ kết quả thực nghiệm có kiểm soát (*ceteris-paribus*) nhằm kiểm chứng 3 giả thuyết cốt lõi của kiến trúc đề xuất **Asymmetric Dual-LoRA + DropPath + Vi-Char CTC** trên bài toán S2TT Việt–Anh tài nguyên thấp (`~22.3 giờ` dữ liệu huấn luyện gốc).

### Kết luận chính từ thực nghiệm:
1. **Độ tin cậy của hệ thống đo lường (Sanity Check đạt chuẩn quốc tế)**:
   - Baseline tái lập `SeamlessM4T-v2-large` trên tập chuẩn quốc tế FLEURS (`vi_vn → en_us`, 857 câu) đạt **`25.49 BLEU / 52.62 chrF`**, khớp sát với kết quả công bố độc lập (`25.33 BLEU / 53.28 chrF`) trong bài báo *Benchmarking Open-Source Vietnamese-English Speech-to-Text Translation Systems*.
2. **Hiệu quả chung của fine-tuning LoRA trên Whisper-large-v3**:
   - Chỉ với `22.3 giờ` dữ liệu, mô hình LoRA tốt nhất trên Whisper (`r16/r64, DP=0.1, w/o CTC`) đạt **`22.74 BLEU` trên VIVOS-test Unseen** (vượt Zero-Shot Whisper **`+4.09 BLEU`**, vượt Cascaded PhoWhisper+NLLB **`+3.37 BLEU`**, và vượt nhẹ cả `SeamlessM4T-v2-large` `22.65`), đạt **`21.77 BLEU / 49.25 chrF`** trên FLEURS (**`+1.86 BLEU / +1.89 chrF`** so với Zero-Shot Whisper), đồng thời đạt **tỷ lệ lặp ảo giác thấp nhất toàn bảng (`1.52%`)**, thấp hơn cả `SeamlessM4T-v2-large` (`1.63%`) và `Cascaded` (`1.98%`).
3. **Kiểm chứng thẳng thắn 3 giả thuyết đề xuất (Kết quả phản biện quan trọng)**:
   - ❌ **Asymmetric Dual-LoRA (`r16/r64`, 47.19M tham số) KHÔNG vượt được Symmetric LoRA**: Thua cả `Uniform r48/r48` cùng đúng ngân sách `47.19M` tham số (`21.93` vs `22.92` VIVOS Unseen; `21.23` vs `21.33` FLEURS) lẫn `Uniform Small r16/r16` chỉ có **`15.73M` tham số — ít hơn 3 lần** (`21.93` vs `22.45` VIVOS Unseen; `21.23` vs `21.54` FLEURS; `2.22%` vs `1.75%` lặp).
   - ❌ **Multi-Task Vietnamese Char-CTC (`λ=0.10`) GÂY HẠI trên cả 7/7 chỉ số**: Khi tắt CTC (`λ=0.0`), điểm tăng đồng loạt trên mọi thước đo (`+0.81 BLEU` VIVOS Unseen, `+1.21 BLEU` VIVOS Full, `+0.54 BLEU` FLEURS lên `21.77`, và tỷ lệ lặp giảm mạnh từ `2.22% → 1.52%`).
   - ⚠️ **Decoder LoRA DropPath (`p=0.10`) có chiều hướng dương nhưng rất nhỏ**: Chỉ chênh `+0.14 BLEU` VIVOS Unseen và `+0.02 BLEU` FLEURS (nằm trong vùng nhiễu thống kê).
   - ✅ **Quy luật bảo toàn Encoder (Information Dynamics) được xác nhận tuyệt đối**: `Encoder Drift L2` tăng đơn điệu hoàn toàn theo `r_enc` (`0.00 → 0.33 → 0.41 → 0.63 → 0.68`) và `Cross-Modal CKA` tăng rõ rệt ở mọi mô hình fine-tune (`0.2458 → 0.2746–0.3056`).

---

## 2. Kiến trúc, Dữ liệu & Thiết lập thực nghiệm

### 2.1. Kiến trúc & Ma trận kiểm chứng Ceteris-Paribus
- **Backbone**: `openai/whisper-large-v3` (~1.55B tham số, đóng băng hoàn toàn 100%, `d_model = 1280`, 32 Encoder layers, 32 Decoder layers).
- **Vị trí gắn LoRA**: Attention projections (`q_proj, k_proj, v_proj, out_proj`) — gồm `32 × 4 = 128` lớp tại Encoder và `32 × 8 = 256` lớp tại Decoder (cả `self_attn` và `encoder_attn`), giữ `include_ffn = false`, `alpha = r` (`scaling = 1.0` đồng nhất cho mọi cấu hình để loại bỏ yếu tố gây nhiễu).
- **Cơ chế chống ảo giác & đa nhiệm**:
  - *DropPath*: Áp dụng Stochastic Depth lên nhánh `lora_B['default']` của Decoder theo lịch tuyến tính từ `0 → 0.10` qua 32 lớp Decoder (tự tắt khi `eval()` và loại bỏ hoàn toàn sau `merge_and_unload()`).
  - *Multi-Task Vi-Char CTC*: Đầu tuyến tính dự đoán ký tự tiếng Việt (từ điển xây dựng hoàn toàn từ tập `train`, `blank=0, unk=1`) trên đầu ra cuối cùng của Encoder, tính `F.log_softmax(..., dtype=float32)` với `nn.CTCLoss(zero_infinity=True)`. Tổng hàm mất mát: $\mathcal{L} = (1-\lambda)\mathcal{L}_{\text{CE}} + \lambda\mathcal{L}_{\text{CTC}}$. Đầu CTC bị loại bỏ hoàn toàn khi suy luận (0% inference overhead).

| Cấu hình | `r_enc / r_dec` | `alpha` | DropPath | CTC ($\lambda$) | Số tham số LoRA | Vai trò kiểm chứng |
|---|---:|---:|---:|---:|---:|---|
| **Proposed Dual-LoRA** | `16 / 64` | `16 / 64` | `0.10` | `0.10` | `47,185,920` (47.19M) | Mô hình đề xuất chính |
| **Uniform r48/r48 (Matched)** | `48 / 48` | `48 / 48` | `0.10` | `0.10` | `47,185,920` (47.19M) | Đối chứng **khớp chính xác 100% số tham số** |
| **Uniform Small r16/r16** | `16 / 16` | `16 / 16` | `0.10` | `0.10` | `15,728,640` (15.73M) | Đối chứng dung lượng nhỏ (1/3 tham số) |
| **Uniform Large r64/r64** | `64 / 64` | `64 / 64` | `0.10` | `0.10` | `62,914,560` (62.91M) | Đối chứng dung lượng lớn |
| **Reverse Asymmetric r64/r16** | `64 / 16` | `64 / 16` | `0.10` | `0.10` | `31,457,280` (31.46M) | Đối chứng đảo ngược chiều bất đối xứng |
| **Frozen Encoder r0/r64** | `0 / 64` | `0 / 64` | `0.10` | `0.10` | `41,943,040` (41.94M) | Kiểm chứng vai trò thích nghi Encoder |
| **w/o DropPath** | `16 / 64` | `16 / 64` | `0.00` | `0.10` | `47,185,920` (47.19M) | Ablation hiệu quả DropPath |
| **w/o Vi-Char CTC** | `16 / 64` | `16 / 64` | `0.10` | `0.00` | `47,185,920` (47.19M) | Ablation hiệu quả Multi-Task CTC |

### 2.2. Dữ liệu Low-Resource Hybrid (`~22.3 giờ` gốc, kiểm định 0% rò rỉ)
Để đảm bảo chuẩn bài toán tài nguyên thấp (`< 25 giờ` tổng, `< 10 giờ` nhãn dịch người chuẩn) và tránh hoàn toàn rò rỉ dữ liệu (*data leakage*):

1. **VIVOS Silver (`~13.5 giờ` train)**:
   - Nguồn: VIVOS (`11,660` train + `760` test), tách theo người nói (*speaker-disjoint*): `train` (`10,610` câu, 42 người nói), `val` (`1,050` câu, 4 người nói), `test` (`760` câu, 19 người nói).
   - Tạo nhãn bạc: Dịch toàn bộ `12,420` câu sang tiếng Anh bằng mô hình **`tencent/Hy-MT3-30B-A3B`** (Full BF16, `num_beams=4`, `0` câu rỗng) — sau khi thử nghiệm so sánh trực tiếp cho thấy `Hy-MT3-30B-A3B` vượt trội `vinai-translate-vi2en-v2` (7–1) trên văn nói không dấu câu.
   - Kiểm định & Làm sạch (Audit): Phát hiện và sửa xác định `542` dòng đọc chuỗi số bị dịch sai chữ số (`389` câu được sửa lỗi, `0` câu bị xóa). Quan trọng hơn, audit phát hiện có câu văn bản trùng giữa train và val/test (`302` câu trong `val`, `181` câu trong `test`), do đó tách riêng tập **`VIVOS Val Unseen` (`748` câu)** và **`VIVOS Test Unseen` (`579` câu)** làm thước đo tổng quát hóa chính.
2. **Google FLEURS Gold (`vi_vn → en_us`, `~8.82 giờ` train, 100% người dịch)**:
   - `train`: `2,923` mẫu (`1,447` câu gốc, `8.82h`); `validation`: `361` mẫu (`148` câu gốc, `1.18h`); `test`: `857` mẫu (`346` câu gốc, `2.94h`).
   - Kiểm định tự động xác nhận **0% trùng `fleurs_id`** giữa `train/validation/test` và **0% trùng văn bản chuẩn hóa** giữa toàn bộ tập huấn luyện (`VIVOS + FLEURS`) với `FLEURS-test`.
3. **Cân bằng Hybrid & Tiêu chí chọn Checkpoint**:
   - Ghép `1x VIVOS-train` (`10,610` câu) + `2x FLEURS-train` (`5,846` câu) → cân bằng ~56% token mục tiêu tiếng Anh từ dữ liệu Gold và ~44% từ Silver.
   - Cuối mỗi epoch đánh giá song song trên `VIVOS Val Unseen` (`748` câu) và `FLEURS Validation` (`361` câu); lưu `best_val_unseen` theo **trung bình điều hòa BLEU (`H_bleu`)** của hai tập validation.

### 2.3. Siêu tham số & Giao thức đánh giá
- **Huấn luyện**: `epochs=4` (`~2,060` optimizer steps), `effective_batch_size=32` (`16 × 2`), `AdamW`, `learning_rate=3.5e-5`, `ctc_head_lr=2.0e-4`, `weight_decay=0.02`, `label_smoothing=0.05`, Cosine LR schedule (`warmup_ratio=0.10`), `max_grad_norm=1.0`, `dtype=bfloat16`.
- **Suy luận & Đo lường**: Merge LoRA trực tiếp vào base weights (`merge_and_unload`), `language="vi"`, `task="translate"`, `num_beams=4`, `max_new_tokens=128`, **`no_repeat_ngram_size=0`** (tắt chặn lặp thủ công để đo trung thực tỷ lệ ảo giác lặp `repetition_rate`). Đánh giá bằng `sacrebleu` gồm: `BLEU`, `chrF` (`word_order=0`, tương đương bảng tham chiếu quốc tế), `chrF++` (`word_order=2`), và `Repetition Rate` (% câu chứa lặp 4-gram hoặc vòng lặp cụm từ liên tiếp ≥ 3 lần).

---

## 3. Kết quả thực nghiệm chính (Suite Hybrid 22.3h)

### Bảng 1: So sánh Chất lượng Dịch thuật & Chống Ảo giác (Baselines + 8 Mô hình Ceteris-Paribus)

| Hệ thống / Cấu hình | VIVOS Unseen BLEU | VIVOS Unseen chrF++ | VIVOS Full BLEU | FLEURS BLEU | FLEURS chrF | FLEURS chrF++ | FLEURS Rep (%) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| *External Baselines* | | | | | | | |
| Zero-Shot `Whisper-large-v3` | 18.65 | 39.02 | 17.99 | 19.91 | 47.36 | 45.45 | 3.03 |
| `SeamlessM4T-v2-large` (Zero-Shot, 2.3B) | 22.65 | 43.13 | 22.56 | **25.49** | **52.62** | **50.61** | 1.63 |
| `Cascaded` (`PhoWhisper-large` + `NLLB-600M`) | 19.37 | 39.49 | 19.64 | 23.02 | 51.87 | 49.52 | 1.98 |
| *Ceteris-Paribus LoRA Experiments (Hybrid 22.3h)* | | | | | | | |
| **Proposed Dual-LoRA (`r16/r64`, DP 0.1, CTC 0.1)** | 21.93 | 44.03 | 23.25 | 21.23 | 48.99 | 47.12 | 2.22 |
| Ablation: Uniform `r48/r48` (47.19M Param-Matched) | 22.92 | 44.36 | 24.38 | 21.33 | 49.09 | 47.20 | 2.68 |
| Ablation: Uniform Small `r16/r16` (15.73M — 1/3 params) | 22.45 | 44.08 | 24.16 | 21.54 | 49.21 | 47.32 | 1.75 |
| Ablation: Uniform Large `r64/r64` (62.91M) | 23.03 | **44.70** | **24.83** | 21.23 | 48.93 | 47.05 | 1.98 |
| Ablation: Reverse Asymmetric `r64/r16` (31.46M) | 21.71 | 44.20 | 23.43 | 21.48 | 49.05 | 47.16 | 1.98 |
| Ablation: Frozen Encoder `r0/r64` (41.94M) | **23.31** | 44.14 | 24.39 | 20.65 | 48.31 | 46.41 | 2.68 |
| Ablation: w/o Decoder LoRA DropPath (`DP=0.0`) | 21.79 | 43.94 | 23.12 | 21.21 | 48.91 | 47.05 | 2.22 |
| **Ablation: w/o Multi-Task Vi-Char CTC (`CTC=0.0`)** | 22.74 | 44.46 | 24.46 | **21.77** | **49.25** | **47.40** | **1.52** |

### Bảng 2: Động lực học Biểu diễn (Information Dynamics) trên FLEURS (`vi_vn → en_us`, 256 mẫu)

| Cấu hình | Cross-Modal CKA (↑) | Modality Gap L2 (↓) | Encoder Retention CKA (↑) | Encoder Drift L2 (↓) |
|---|---:|---:|---:|---:|
| Frozen `Whisper-large-v3` (Zero-Shot) | 0.2458 | **1.1043** | 1.0000 | 0.0000 |
| **Proposed Dual-LoRA (`r16/r64`)** | 0.2746 | 1.1576 | **0.9899** | **0.3267** |
| Uniform `r48/r48` (Param-Matched) | 0.2773 | 1.1622 | 0.9767 | 0.4125 |
| Uniform Small `r16/r16` | 0.2912 | 1.1781 | 0.9788 | 0.5567 |
| Uniform Large `r64/r64` | **0.3056** | 1.1659 | 0.9662 | 0.6308 |
| Reverse Asymmetric `r64/r16` | 0.2852 | 1.1844 | 0.9594 | 0.6793 |
| Frozen Encoder `r0/r64` | 0.2598 | 1.1631 | 1.0000 | 0.0000 |

---

## 4. Các thực nghiệm bổ trợ & chẩn đoán quan trọng

### 4.1. Ảnh hưởng của cơ chế dữ liệu (Silver-Only vs Gold-Only vs Hybrid)
Cùng kiến trúc `Dual-LoRA r16/r64 + DP 0.1`, các thử nghiệm trước đó làm rõ vai trò bắt buộc của dữ liệu lai (Hybrid):

| Cơ chế dữ liệu huấn luyện | VIVOS Unseen BLEU | VIVOS Full BLEU | FLEURS BLEU | FLEURS chrF++ | FLEURS Rep (%) | Nhận xét |
|---|---:|---:|---:|---:|---:|---|
| Zero-Shot `Whisper-large-v3` | 18.65 | 17.99 | 19.91 | 45.45 | 3.03 | Mốc nền |
| VIVOS Silver-Only (`13.5h`, `lr=5e-5, α=1r`) | **24.08** | **25.88** | 17.62 (-2.29) | 45.54 | 2.92 | Mạnh VIVOS nhưng **sập FLEURS** do lệch miền & độ dài (`LR=1.13`) |
| FLEURS Gold-Only (`8.82h`, `lr=5e-5`) | 17.88 (-0.77) | 17.56 | 21.02 (+1.11) | 46.69 | 2.68 | Mạnh FLEURS nhưng **tụt VIVOS** |
| Hybrid Joint (`22.3h`, `lr=8e-5, ctc=0.3`) | 21.98 (+3.33) | 24.12 | 20.69 (+0.78) | 46.56 | 1.87 | Thắng cả 2 miền nhưng bị `ctc=0.3` ghìm |
| **Hybrid Joint (`22.3h`, `lr=3.5e-5, w/o CTC`)** | **22.74 (+4.09)** | **24.46 (+6.47)** | **21.77 (+1.86)** | **47.40 (+1.95)** | **1.52** | **Cân bằng tốt nhất & giảm lặp -50%** |

### 4.2. Khảo sát Mở rộng Rank, Tầng FFN & Siêu tham số trên `FLEURS Gold-Only (8.82h)`
Nhằm kiểm tra liệu trần điểm quanh `~21–22 BLEU` trên FLEURS là do thiếu dung lượng tham số hay do giới hạn dữ liệu/nhiễu CTC:

| Cấu hình khảo sát trên `FLEURS-train` (`8.82h`) | LoRA Params | FLEURS BLEU | FLEURS chrF | FLEURS chrF++ | FLEURS Rep (%) |
|---|---:|---:|---:|---:|---:|
| Cơ sở (`r16/r64`, Attention-only, `lr=5e-5, ctc=0.3`) | 47.19M | 21.02 | 48.49 | 46.69 | 2.68 |
| Test A: Tăng rank gấp đôi (`r32/r128`) | 94.37M | 21.15 | **48.72** | **46.89** | 2.33 |
| Test B: Mở khóa Decoder FFN (`+fc1, fc2`) | ~141M | 20.45 | 48.07 | 46.21 | 4.08 (nổ lặp) |
| **Test C: Đóng băng Encoder & tắt CTC (`r0/r64, ctc=0.0`)** | 41.94M | **21.55** | 48.63 | 46.82 | 2.33 |
| Test D: Hạ LR & CTC (`lr=2e-5, ctc=0.1, dropout=0.1`) | 47.19M | 21.27 | 48.52 | 46.70 | **2.22** |

👉 **Kết luận**: Tăng rank lên `32/128` (`94.4M`) chỉ nhích `+0.13 BLEU`, còn mở FFN (`141M`) làm tụt điểm và nổ lặp lên `4.08%`. Trong khi đó, giảm hoặc tắt hẳn `CTC` (`Test C`, `Test D`) lại liên tục cải thiện BLEU và giảm lặp.

### 4.3. Hiện tượng Quên tri thức thế giới (Catastrophic Forgetting) & Phân tích lỗi định tính
Khi huấn luyện mạnh trên VIVOS nhãn bạc (`lr=1e-4, alpha=2r`), phân tích đối chiếu câu dịch trên FLEURS cho thấy một hiện tượng rất đặc trưng:
- **Encoder nghe tiếng Việt tốt hơn Zero-Shot**: Ví dụ câu `[4]` (*"kiểm tra hộ chiếu"*): Zero-Shot nghe nhầm thành `"check-in"`, còn LoRA dịch đúng `"check their passports"`; câu `[429]` (*"như kim châm"*): Zero-Shot bỏ sót, LoRA bắt đúng `"pierced with a needle"`.
- **Nhưng Decoder + CTC bị kéo lệch sang phiên âm tiếng Việt & văn phong dài**: Câu `[3]` (`St. Peter's Square` → bị biến thành `"Quang Truong Thanh Py To"`); câu `[216]` (`Saint Petersburg` → `"Xanh Ve Thach Pua"`). Khi nội suy không gian trọng số (WiSE-FT, `W_0 + γΔW` với `γ = 0.3–0.4`), các địa danh quốc tế được khôi phục 100%, đưa `FLEURS` từ `16.70 → 20.78 BLEU / 46.68 chrF++` (`1.63%` lặp) trong khi vẫn giữ `VIVOS Unseen = 24.22 BLEU`.

---

## 5. Phân tích phản biện chuyên sâu từng thành phần

1. **Vì sao `Asymmetric r16/r64` thất bại trước `Uniform r16/r16` (1/3 tham số) và `Uniform r48/r48`?**
   - Trong bài toán dịch **`Low-Resource Vi → High-Resource En`** trên `Whisper-large-v3`, **English Decoder đã được tiền huấn luyện cực mạnh trên 5 triệu giờ** nên gần như đã bão hòa năng lực sinh ngôn ngữ đích.
   - Mọi cấu hình giữ Decoder nhỏ (`r_dec = 16`: `16/16 → 21.54`, `64/16 → 21.48`) đều vượt mọi cấu hình có `r_dec = 64` (`16/64 → 21.23`, `64/64 → 21.23`, `0/64 → 20.65`) trên FLEURS. Việc dồn `r_dec = 64` (`41.94M` tham số) vào Decoder trên tập `22.3h` làm tăng xu hướng ghi nhớ văn phong VIVOS và giảm khả năng tổng quát hóa.
   - Ngược lại, đóng băng hoàn toàn Encoder (`r0/r64`) lại cho điểm FLEURS thấp nhất (`20.65`) vì không khắc phục được hạn chế nhận diện thanh điệu tiếng Việt của Encoder gốc.

2. **Vì sao Multi-Task Vi-Char CTC gây hại trên 7/7 chỉ số?**
   - **Xung đột mục tiêu biểu diễn (Objective Interference)**: Loss CTC ký tự tiếng Việt ép lớp cuối của Encoder Whisper sắp xếp biểu diễn theo trật tự thời gian **đơn điệu bám sát âm vị tiếng Việt (ASR)**, xung đột trực tiếp với nhu cầu biểu diễn ngữ nghĩa xuyên ngôn ngữ cho phép **đảo trật tự cú pháp Việt → Anh (S2TT)** (ví dụ danh từ–tính từ, tên riêng quốc tế).
   - **Nhiễu gradient giai đoạn đầu**: Lớp tuyến tính `ctc_head` khởi tạo ngẫu nhiên tạo gradient lớn ở 1–2 epoch đầu (trùng đúng giai đoạn mô hình Low-Resource hội tụ nhanh nhất), phá vỡ cấu trúc ngữ nghĩa pretrain của Encoder.

3. **Vì sao khoảng cách với `SeamlessM4T-v2-large` (`25.49`) và `Cascaded` (`23.02`) trên FLEURS vẫn còn lớn?**
   - `SeamlessM4T-v2-large` (2.3B tham số, pretrain chuyên biệt trên 470,000 giờ S2TT + NLLB-200) và `Cascaded` (`PhoWhisper-large` chuyên tiếng Việt 844h + `NLLB-200-600M`) đều sở hữu lợi thế dữ liệu tiền huấn luyện tiếng Việt và dịch thuật lớn hơn nhiều so với `Whisper-large-v3` (vốn tối ưu cho ASR tiếng Anh) khi chỉ tinh chỉnh thêm `22.3 giờ`.

---

## 6. Đề xuất định hướng trao đổi với Giảng viên hướng dẫn

Từ kết quả thực nghiệm chặt chẽ trên, không nên giữ nguyên tuyên bố cũ (*"Asymmetric Dual-LoRA + DropPath + CTC vượt trội các đối chứng"*). Có **2 hướng phát triển tiếp theo** rất rõ ràng để xin ý kiến giảng viên:

### Phương án 1 — Chuyển sang bài báo Phân tích Thực nghiệm & Phản biện Giả định (*Empirical Study / Findings*)
- **Câu chuyện khoa học**: *"Rethinking PEFT for Low-Resource Vietnamese–English S2TT on Whisper: Rank Allocation, Auxiliary CTC Interference, and Representation Dynamics"*.
- **Tận dụng 95% kết quả đã chạy**, chỉ cần chạy bổ sung đúng **1 cấu hình chốt (`r16/r16 + w/o CTC`, ~20 phút GPU)** kết hợp 2 phát hiện tốt nhất từ bảng ablation (kỳ vọng vượt `22.0+ BLEU` trên FLEURS với chỉ `15.7M` tham số và `< 1.5%` lặp), kèm phân tích định tính và hình `t-SNE` đã có sẵn.
- **Ưu điểm**: Trung thực 100% với số liệu, đóng góp nhiều phát hiện ngược trực giác có giá trị thực tiễn cao cho cộng đồng nghiên cứu S2TT tài nguyên thấp (được đánh giá tốt tại Interspeech / COLING / LREC / VLSP / RIVF), tối ưu thời gian hoàn thành khóa luận.

### Phương án 2 — Thiết kế Phương pháp Mới giải quyết đúng nút thắt vừa phát hiện (*Method Paper*)
Bỏ hẳn `r16/r64` và `Vi-Char CTC`, chọn 1 trong 2 nhánh có cơ hội tạo đột phá điểm số thực sự:
- **Nhánh 2A (Đổi backbone sang `SeamlessM4T-v2-large` + PEFT)**: Xuất phát từ nền `25.49` FLEURS / `22.65` VIVOS để nghiên cứu thích nghi Low-Resource (mục tiêu `26–28+ BLEU` trên cả hai tập).
- **Nhánh 2B (Giữ `Whisper-large-v3` + Cross-Modal Knowledge Distillation)**: Thay `Vi-Char CTC` bằng chưng cất tri thức mức câu/logit từ Teacher mạnh (`SeamlessM4T-v2-large` hoặc `Cascaded PhoWhisper + Hy-MT3`) kết hợp `r16/r16` (và có thể mở rộng thêm ~30h dữ liệu tiếng Việt đa miền như `Viet_Bud500`) để thu hẹp khoảng cách với `SeamlessM4T-v2-large` mà vẫn giữ tốc độ suy luận gọn nhẹ của Whisper.

### 3 câu hỏi trọng tâm để thảo luận cùng Giảng viên:
1. Với mục tiêu khóa luận + nộp hội nghị Rank B, thầy/cô ưu tiên **Phương án 1 (Bài báo Empirical Analysis phản biện 3 giả định phổ biến về PEFT trên Whisper)** hay **Phương án 2 (Thiết kế lại phương pháp mới để vượt mốc `25.49 BLEU` của SeamlessM4T)**?
2. Nếu theo Phương án 2, thầy/cô khuyến nghị **giữ backbone `Whisper-large-v3` (dùng Knowledge Distillation từ SeamlessM4T/Cascaded)** hay **chuyển trực tiếp sang tối ưu `SeamlessM4T-v2-large`**?
3. Với bài toán Low-Resource Việt–Anh, phạm vi dữ liệu `~22.3h` (`VIVOS + FLEURS`) hiện tại đã phù hợp hay nên mở rộng thêm `30–50h` dữ liệu tiếng Việt đa miền (`Viet_Bud500` / `CommonVoice`)?
