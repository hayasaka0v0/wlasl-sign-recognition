# Hướng dẫn viết Chương 2 — Đồ án tốt nghiệp
## "Nhận dạng ngôn ngữ ký hiệu ASL sử dụng Transformer trên chuỗi Landmark"

> **Dành cho Claude Web:** Đọc toàn bộ file này trước khi bắt đầu viết.
> Yêu cầu đầu ra: file `.docx` (Word), font Times New Roman 13pt, cách dòng 1.5,
> lề trên/dưới 2.5 cm, lề trái 3 cm, lề phải 2 cm — theo chuẩn luận văn ĐHBK.

---

## Quy tắc bắt buộc về định dạng

### Công thức toán học
- **TUYỆT ĐỐI KHÔNG** viết công thức dưới dạng text thường (ví dụ: `x = (a+b)/2`).
- **MỌI** công thức phải được chèn bằng **Word Equation Editor** (Insert → Equation) hoặc xuất ra LaTeX block rõ ràng để người dùng chèn tay.
- Mỗi công thức display (công thức tách dòng) phải có **số thứ tự** ở lề phải: `(2.1)`, `(2.2)`, ...
- Ký hiệu trong công thức phải **nhất quán** xuyên suốt tài liệu — định nghĩa ký hiệu ngay lần đầu xuất hiện.

### Định dạng block công thức trong output của Claude
Khi Claude Web xuất công thức, dùng cú pháp:

```
$$
\text{[LaTeX công thức ở đây]}
\tag{2.x}
$$
```

và ghi chú ngay bên dưới: *"Chèn vào Word bằng Insert → Equation → LaTeX mode."*

### Trích dẫn tài liệu
- Mỗi công thức hoặc khái niệm lý thuyết phải có trích dẫn `[số]` theo chuẩn IEEE.
- Ghi nguồn tài liệu tham khảo vào cuối tài liệu theo định dạng IEEE.
- Ưu tiên nguồn: paper gốc → sách giáo khoa → tài liệu chính thức framework.

---

## Yêu cầu nội dung Chương 2

### Tiêu đề chương
**Chương 2: Phương pháp nhận dạng ngôn ngữ ký hiệu sử dụng Transformer trên chuỗi Landmark**

**Độ dài mục tiêu:** 15–20 trang A4.

**Lưu ý quan trọng từ GVHD:** Trình bày lý thuyết *áp dụng cụ thể vào bài toán này*, không sao chép lý thuyết chung chung. Ví dụ: không viết "Self-Attention là..." chung chung mà viết "Trong bài toán này, Self-Attention tính mối quan hệ giữa frame t và frame t' trong chuỗi 60 frame landmark...".

---

## 2.1 — Giới thiệu phương pháp và sơ đồ khối tổng thể

**Yêu cầu:**
1. Đặt vấn đề: bài toán nhận dạng ký hiệu từ video webcam thời gian thực.
2. Vẽ **sơ đồ khối** (block diagram) đầy đủ gồm các khối sau (theo thứ tự pipeline):

```
[Video thô (MP4/Webcam)]
         ↓
[Trích xuất Landmark — MediaPipe Holistic]
         ↓
[Chuẩn hóa tọa độ — Shoulder-Centered Normalization]
         ↓
[Trích xuất đặc trưng — Feature Engineering (756 chiều)]
         ↓
[Mô hình Transformer — LandmarkTransformer Encoder]
         ↓
[Mean Pooling có mặt nạ — Masked Mean Pooling]
         ↓
[Phân loại — Classifier Head (Softmax)]
         ↓
[Nhãn ký hiệu dự đoán]
```

3. Mô tả ngắn gọn vai trò từng khối (1–2 câu mỗi khối).
4. Ghi rõ: mỗi khối tiếp theo sẽ là một mục con 2.2, 2.3, ... giải thích chi tiết.

---

## 2.2 — Trích xuất Landmark với MediaPipe Holistic

**Yêu cầu nội dung:**
- Giải thích MediaPipe Holistic là gì, tại sao chọn thay vì CNN đầu-cuối.
- Mô tả cấu trúc vector landmark **258 chiều** được trích xuất từ mỗi frame:

**Công thức cần trình bày (dùng Equation block):**

```latex
\mathbf{x}_t \in \mathbb{R}^{258}, \quad t = 1, 2, \ldots, T
\tag{2.1}
```
*Trong đó:*
- $\mathbf{x}_t$: vector landmark tại frame $t$
- Cấu trúc: $[0{:}132]$ — 33 pose keypoints $\times$ 4 (x, y, z, visibility); $[132{:}195]$ — 21 keypoints bàn tay trái $\times$ 3; $[195{:}258]$ — 21 keypoints bàn tay phải $\times$ 3.

```latex
T_{\text{chuẩn}} = 60 \text{ frames}
\tag{2.2}
```

Giải thích zero-padding (video ngắn hơn 60 frame) và uniform downsampling (video dài hơn):
```latex
\text{frame chọn}_i = \left\lfloor \frac{i \cdot T_{\text{gốc}}}{T_{\text{chuẩn}}} \right\rfloor, \quad i = 0, 1, \ldots, T_{\text{chuẩn}}-1
\tag{2.3}
```

**Tài liệu tham khảo gợi ý:**
- [1] C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," *arXiv:1906.08172*, 2019.
- [2] Google LLC, "MediaPipe Holistic," https://mediapipe.dev, 2023.

---

## 2.3 — Chuẩn hóa tọa độ Shoulder-Centered

**Yêu cầu nội dung:**
- Giải thích tại sao cần chuẩn hóa: bất biến với vị trí người trong frame và khoảng cách đến camera.
- Áp dụng cụ thể vào bài toán: dùng hai điểm vai làm hệ quy chiếu vì chúng luôn hiện diện trong ký hiệu ASL.

**Các công thức cần trình bày (Equation block, có số thứ tự):**

Tâm vai:
```latex
\mathbf{c}_t = \frac{\mathbf{p}^{\text{left}}_t + \mathbf{p}^{\text{right}}_t}{2}
\tag{2.4}
```

Thước tỉ lệ (khoảng cách vai trong mặt phẳng xy):
```latex
s_t = \left\| \mathbf{p}^{\text{left}}_t{}_{[x,y]} - \mathbf{p}^{\text{right}}_t{}_{[x,y]} \right\|_2
\tag{2.5}
```

Chuẩn hóa từng keypoint:
```latex
\hat{\mathbf{x}}_{t,i} =
\begin{cases}
\dfrac{\mathbf{x}_{t,i} - \mathbf{c}_t}{\max(s_t,\, \epsilon)}, & \text{nếu keypoint } i \text{ hiện diện} \\[6pt]
\mathbf{0}, & \text{nếu keypoint bị che khuất}
\end{cases}
\tag{2.6}
```
*với $\epsilon = 10^{-4}$ để tránh chia cho 0.*

Fallback khi vai không nhìn thấy:
```latex
\mathbf{c}_{\text{fallback}} = \text{median}_{t \in \mathcal{V}} \left( \mathbf{c}_t \right), \quad
s_{\text{fallback}} = \text{median}_{t \in \mathcal{V}} \left( s_t \right)
\tag{2.7}
```
*với $\mathcal{V}$ là tập các frame có thể nhìn thấy vai (visibility > 0.1).*

**Tài liệu tham khảo gợi ý:**
- [3] J. Huang et al., "Sign Language Recognition Using MediaPipe," *IEEE Access*, 2021.

---

## 2.4 — Trích xuất đặc trưng (Feature Engineering 756 chiều)

**Yêu cầu nội dung:**
- Giải thích tại sao vector 258-dim raw không đủ (thiếu thông tin quan hệ giữa các khớp, thiếu động học).
- Mô tả 5 nhóm đặc trưng được ghép nối thành vector **756 chiều** mỗi frame.

**Trình bày bảng tóm tắt** (dùng Table trong Word):

| Nhóm đặc trưng | Chiều | Mô tả |
|---|---|---|
| Tọa độ chọn lọc | 153 | 9 pose + 21 left + 21 right × 3 |
| Khoảng cách trong bàn tay trái | 210 | $\binom{21}{2}$ cặp điểm |
| Khoảng cách trong bàn tay phải | 210 | $\binom{21}{2}$ cặp điểm |
| Góc khớp ngón (trái + phải) | 30 | 15 khớp × 2 tay |
| Véctơ chuyển động (velocity) | 153 | Chênh lệch tọa độ liên frame |
| **Tổng** | **756** | |

**Các công thức cần trình bày (Equation block):**

Khoảng cách Euclidean giữa hai keypoint trong cùng bàn tay:
```latex
d_{ij,t} = \left\| \hat{\mathbf{l}}_{t,i} - \hat{\mathbf{l}}_{t,j} \right\|_2, \quad \forall (i, j) \in \binom{[21]}{2}
\tag{2.8}
```

Góc uốn tại khớp B (giữa hai đoạn A-B và B-C):
```latex
\theta_B = \arccos \left( \frac{\mathbf{v}_A \cdot \mathbf{v}_C}{\|\mathbf{v}_A\| \cdot \|\mathbf{v}_C\|} \right), \quad
\mathbf{v}_A = \hat{\mathbf{l}}_A - \hat{\mathbf{l}}_B,\quad \mathbf{v}_C = \hat{\mathbf{l}}_C - \hat{\mathbf{l}}_B
\tag{2.9}
```

Véctơ vận tốc tọa độ:
```latex
\boldsymbol{\delta}_t = \hat{\mathbf{c}}_t - \hat{\mathbf{c}}_{t-1}, \quad \boldsymbol{\delta}_1 = \mathbf{0}
\tag{2.10}
```

Vector đặc trưng hoàn chỉnh mỗi frame:
```latex
\mathbf{f}_t = \left[ \hat{\mathbf{c}}_t \;\|\; \mathbf{d}^{\text{left}}_t \;\|\; \mathbf{d}^{\text{right}}_t \;\|\; \boldsymbol{\theta}^{\text{left}}_t \;\|\; \boldsymbol{\theta}^{\text{right}}_t \;\|\; \boldsymbol{\delta}_t \right] \in \mathbb{R}^{756}
\tag{2.11}
```

**Tài liệu tham khảo gợi ý:**
- [4] H. Cooper and R. Bowden, "Large Lexicon Detection of Sign Language," *ECCV Workshop*, 2007.
- [5] O. Koller, "Quantitative Survey of the State of the Art in Sign Language Recognition," *arXiv:2008.09918*, 2020.

---

## 2.5 — Kiến trúc LandmarkTransformer

**Yêu cầu nội dung:**
- Giải thích lý do chọn Transformer thay vì RNN/GRU: xử lý song song, không bị vanishing gradient, attention có thể nắm bắt phụ thuộc xa trong chuỗi ký hiệu.
- Trình bày kiến trúc từng thành phần theo thứ tự forward pass.

### 2.5.1 — Input Projection

```latex
\mathbf{z}^{(0)}_t = \text{LayerNorm}\left( \mathbf{W}_{\text{proj}} \mathbf{f}_t + \mathbf{b}_{\text{proj}} \right), \quad \mathbf{z}^{(0)}_t \in \mathbb{R}^{d_{\text{model}}}
\tag{2.12}
```

### 2.5.2 — Positional Embedding (Learned)

Khác với sinusoidal cố định, bài toán dùng **embedding học được** để mô hình tự học đặc trưng vị trí phù hợp với chuỗi ký hiệu:

```latex
\mathbf{z}^{(0)}_t \leftarrow \mathbf{z}^{(0)}_t + \mathbf{E}_{\text{pos}}[t], \quad \mathbf{E}_{\text{pos}} \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}
\tag{2.13}
```

**So sánh với sinusoidal** (trích dẫn nguồn gốc):
```latex
\text{PE}(t, 2k) = \sin\!\left(\frac{t}{10000^{2k/d}}\right), \quad
\text{PE}(t, 2k+1) = \cos\!\left(\frac{t}{10000^{2k/d}}\right)
\tag{2.14}
```
*Công thức (2.14) là positional encoding gốc [6]; bài toán này dùng embedding học được (2.13) vì độ dài chuỗi cố định (T=60).*

**Tài liệu tham khảo:**
- [6] A. Vaswani et al., "Attention Is All You Need," *NeurIPS*, 2017. *(nguồn gốc Transformer)*

### 2.5.3 — Multi-Head Self-Attention

```latex
\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
\tag{2.15}
```

```latex
\text{MultiHead}(\mathbf{H}) = \text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,\mathbf{W}_O
\tag{2.16}
```

```latex
\text{head}_i = \text{Attention}(\mathbf{H}\mathbf{W}^Q_i,\; \mathbf{H}\mathbf{W}^K_i,\; \mathbf{H}\mathbf{W}^V_i)
\tag{2.17}
```

*Trong bài toán này: $h=8$ heads, $d_k = d_{\text{model}}/h = 256/8 = 32$.*

**Giải thích ứng dụng cụ thể:** Attention cho phép frame $t$ "nhìn" toàn bộ chuỗi — ví dụ, chuyển động bàn tay ở frame 30 có thể phụ thuộc vào tư thế vai ở frame 5. Điều này quan trọng với ký hiệu ASL có thời lượng và nhịp điệu thay đổi.

**Padding Mask** (bỏ qua frame zero-padded):
```latex
M_{bt} =
\begin{cases}
-\infty & \text{nếu } t \geq L_b \\
0 & \text{nếu } t < L_b
\end{cases}
\tag{2.18}
```
*với $L_b$ là số frame thực của mẫu $b$.*

### 2.5.4 — Pre-Layer Normalization Transformer Block

Bài toán sử dụng **Pre-LN** (chuẩn hóa trước sub-layer) thay vì Post-LN gốc [6] vì ổn định hơn khi huấn luyện sâu:

```latex
\tilde{\mathbf{x}}^{(\ell)} = \mathbf{x}^{(\ell)} + \text{MultiHead}\!\left(\text{LN}(\mathbf{x}^{(\ell)})\right)
\tag{2.19}
```

```latex
\mathbf{x}^{(\ell+1)} = \tilde{\mathbf{x}}^{(\ell)} + \text{FFN}\!\left(\text{LN}(\tilde{\mathbf{x}}^{(\ell)})\right)
\tag{2.20}
```

```latex
\text{FFN}(\mathbf{h}) = \mathbf{W}_2\,\text{ReLU}(\mathbf{W}_1 \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2
\tag{2.21}
```

*$\mathbf{W}_1 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, $d_{\text{ff}} = 512$; $\mathbf{W}_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$.*

**Tài liệu tham khảo:**
- [7] X. Liu et al., "Understanding the Difficulty of Training Transformers," *EMNLP*, 2020. *(phân tích Pre-LN vs Post-LN)*

---

## 2.6 — Masked Mean Pooling và Phân loại

**Yêu cầu nội dung:**
- Giải thích tại sao cần masked pooling: các frame zero-padded không được đóng góp vào biểu diễn của chuỗi.
- So sánh với CLS token (như BERT) — mean pooling phù hợp hơn với chuỗi ký hiệu có độ dài thay đổi nhiều.

**Mean Pooling có mặt nạ:**
```latex
\bar{\mathbf{x}} = \frac{\sum_{t=1}^{T} \mathbf{x}^{(L)}_t \cdot \mathbb{1}[t \leq L_b]}{\max\!\left(\sum_{t=1}^{T} \mathbb{1}[t \leq L_b],\; 1\right)}
\tag{2.22}
```

**Classifier Head:**
```latex
\hat{\mathbf{y}} = \mathbf{W}_c\,\text{Dropout}\!\left(\text{LN}(\bar{\mathbf{x}})\right) + \mathbf{b}_c, \quad \hat{\mathbf{y}} \in \mathbb{R}^{C}
\tag{2.23}
```

**Xác suất dự đoán:**
```latex
P(\text{class} = k \mid \mathbf{x}) = \frac{e^{\hat{y}_k}}{\sum_{j=1}^{C} e^{\hat{y}_j}}
\tag{2.24}
```

*với $C$ là số lớp ký hiệu (100, 300 hoặc 2000 tùy cấu hình).*

---

## 2.7 — Huấn luyện mô hình

**Yêu cầu nội dung:**
- Hàm mất mát, optimizer, data augmentation áp dụng cụ thể vào bài toán.

### 2.7.1 — Hàm mất mát

Cross-Entropy Loss:
```latex
\mathcal{L}_{\text{CE}} = -\frac{1}{N}\sum_{n=1}^{N} \sum_{k=1}^{C} y_{nk} \log P(k \mid \mathbf{x}_n)
\tag{2.25}
```

### 2.7.2 — MixUp Augmentation

Áp dụng trực tiếp trong không gian đặc trưng (feature space), không phải pixel:

```latex
\tilde{\mathbf{F}} = \lambda\,\mathbf{F}_i + (1-\lambda)\,\mathbf{F}_j, \quad \lambda \sim \text{Beta}(\alpha, \alpha)
\tag{2.26}
```

```latex
\tilde{\mathbf{y}} = \lambda\,\mathbf{y}_i + (1-\lambda)\,\mathbf{y}_j
\tag{2.27}
```

**Tài liệu tham khảo:**
- [8] H. Zhang et al., "MixUp: Beyond Empirical Risk Minimization," *ICLR*, 2018.

### 2.7.3 — Xử lý mất cân bằng lớp (WeightedRandomSampler)

```latex
w_i = \frac{1}{N_{c(i)}}, \quad P(\text{chọn mẫu } i) = \frac{w_i}{\sum_j w_j}
\tag{2.28}
```
*với $N_{c(i)}$ là số mẫu trong lớp của mẫu $i$.*

### 2.7.4 — Các tham số huấn luyện

Trình bày dưới dạng **bảng** trong Word:

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| $d_{\text{model}}$ | 256 | Chiều embedding |
| $h$ (số heads) | 8 | Multi-head attention |
| $L$ (số lớp encoder) | 4 | Độ sâu mô hình |
| $d_{\text{ff}}$ | 512 | Chiều FFN |
| Dropout | 0.1 | |
| Optimizer | AdamW | Weight decay = 1e-4 |
| Batch size | 64 | |
| $T$ (độ dài chuỗi) | 60 frames | |

---

## Hướng dẫn tạo file .docx

Khi Claude Web tạo tài liệu, làm theo thứ tự sau:

1. **Tạo cấu trúc heading** theo đúng cấp: Heading 1 cho Chương, Heading 2 cho mục 2.x, Heading 3 cho mục 2.x.y.

2. **Chèn công thức:** Với mỗi công thức có ký hiệu `$$...$$` trong hướng dẫn này, chèn vào Word bằng:
   - `Insert → Equation → LaTeX` (Word 365/2019+)
   - Dán LaTeX code vào, nhấn Space hoặc Enter để render
   - Đánh số công thức ở lề phải bằng tab stop

3. **Hình vẽ sơ đồ khối (mục 2.1):** Dùng `Insert → SmartArt → Process` hoặc vẽ bằng Shapes. Chú thích bên dưới hình: *"Hình 2.1: Sơ đồ khối pipeline nhận dạng ký hiệu ASL."*

4. **Bảng:** Dùng Table với Header row tô màu nhạt, border 0.5pt.

5. **Tài liệu tham khảo:** Tạo mục riêng cuối chương, định dạng IEEE, đánh số theo thứ tự xuất hiện trong văn bản.

---

## Danh sách tài liệu tham khảo gợi ý (IEEE format)

```
[1] C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines,"
    arXiv preprint arXiv:1906.08172, 2019.

[2] Google LLC, "MediaPipe Solutions Guide — Holistic Landmarker,"
    https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker, 2023.

[3] A. Vaswani et al., "Attention Is All You Need,"
    in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 5998–6008.

[4] X. Liu et al., "Understanding the Difficulty of Training Transformers,"
    in Proc. EMNLP, 2020, pp. 5747–5763.

[5] H. Zhang et al., "MixUp: Beyond Empirical Risk Minimization,"
    in Proc. ICLR, 2018.

[6] B. Li et al., "Word-Level Deep Sign Language Recognition from Video:
    A New Large-Scale Dataset and Methods Comparison (WLASL),"
    in Proc. WACV, 2020, pp. 1459–1469.

[7] O. Koller, "Quantitative Survey of the State of the Art in Sign Language Recognition,"
    arXiv preprint arXiv:2008.09918, 2020.

[8] J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for
    Language Understanding," in Proc. NAACL, 2019, pp. 4171–4186.
    (tham khảo cho so sánh CLS token vs mean pooling)
```

---

---

## 2.8 — Pipeline Inference Thời Gian Thực (Ứng dụng Camera)

> **Lưu ý GVHD:** Đây là phần *ứng dụng thực tế* của mô hình — khác với training pipeline.
> Trình bày như một pipeline độc lập với sơ đồ khối riêng.

**Yêu cầu nội dung:**
- Vẽ **sơ đồ khối riêng** cho inference pipeline (khác sơ đồ ở 2.1):

```
[Webcam (30 fps)]
       ↓
[CameraThread — đọc frame liên tục (QThread)]
       ↓
[MediaPipe HolisticLandmarker — mỗi frame → 258-dim landmark]
       ↓
[SignSegmenter — phát hiện biên ký hiệu]
       ├─── Auto mode: so sánh motion với ngưỡng
       └─── Manual mode: giữ phím Space
       ↓  (khi phát hiện đủ 1 ký hiệu)
[Buffer (list các frame landmark thô)]
       ↓
[Inferencer.predict() — tiền xử lý + forward pass]
       ↓
[Top-K nhãn + xác suất]
       ↓
[MainWindow — hiển thị kết quả lên UI]
       ↓  (khi có ≥ 1 từ)
[LLMThread — Gemini/OpenAI sinh câu hoàn chỉnh]
```

- Giải thích tại sao dùng kiến trúc đa luồng (QThread): camera không block UI thread.

---

## 2.9 — Phát hiện biên ký hiệu (SignSegmenter)

**Nguồn:** `app/segmenter.py`

**Yêu cầu nội dung:**
- Đặt vấn đề: trong luồng video liên tục, cần xác định *khi nào* bắt đầu và kết thúc một ký hiệu — không có nhãn thời gian sẵn.
- Hệ thống hỗ trợ 2 chế độ; giải thích ưu/nhược từng chế độ.

### 2.9.1 — Đo chuyển động bàn tay

Chỉ dùng phần landmark bàn tay (index 132–257) để tránh nhiễu từ chuyển động thân người:

```latex
m_t = \frac{1}{126} \sum_{i=132}^{257} \left| x_{t,i} - x_{t-1,i} \right|
\tag{2.29}
```

*với $x_{t,i}$ là giá trị chiều thứ $i$ của vector landmark tại frame $t$; $126 = 21 \times 3 \times 2$ (hai bàn tay).*

Frame được coi là "không có tay" (và bỏ qua) nếu $\sum_i |x_{t,i}| = 0$:

```latex
m_t = 0 \quad \text{nếu} \quad \sum_{i \in \mathcal{H}} |x_{t,i}| = 0 \;\text{ hoặc }\; \sum_{i \in \mathcal{H}} |x_{t-1,i}| = 0
\tag{2.30}
```

### 2.9.2 — Máy trạng thái Auto Mode

Hệ thống hoạt động như một **finite-state machine** với hai trạng thái:

```
Trạng thái: IDLE  ←──────────────────────────────────────┐
    │                                                      │
    │  m_t > θ_motion                                     │ flush() → buffer < L_min
    ▼                                                      │
Trạng thái: RECORDING                                      │
    │  └─ tích lũy frame vào buffer                       │
    │  └─ nếu m_t < θ_motion → silence_count++           │
    │  └─ nếu m_t ≥ θ_motion → silence_count = 0        │
    │                                                      │
    │  silence_count ≥ N_silence                          │
    ▼                                                      │
    flush() → trả buffer nếu len ≥ L_min  ───────────────┘
```

**Các tham số ngưỡng** (trình bày dưới dạng bảng trong Word):

| Ký hiệu | Giá trị | Ý nghĩa |
|---|---|---|
| $\theta_{\text{motion}}$ | 0.015 | Ngưỡng chuyển động bắt đầu/kết thúc ký hiệu |
| $N_{\text{silence}}$ | 12 frames | Số frame "im lặng" liên tiếp để kết thúc |
| $L_{\text{min}}$ | 15 frames | Độ dài tối thiểu buffer hợp lệ (~0.5s tại 30fps) |

**Điều kiện kết thúc ký hiệu:**

```latex
\text{end sign} \iff \text{silence\_count} \geq N_{\text{silence}} \;\land\; |\text{buf}| - N_{\text{silence}} \geq L_{\min}
\tag{2.31}
```

**Cắt bỏ frame im lặng ở cuối buffer:**

```latex
\text{buf}_{\text{final}} = \text{buf}\left[0 \;:\; |\text{buf}| - \text{silence\_count}\right]
\tag{2.32}
```

### 2.9.3 — Manual Mode

Người dùng giữ phím **Space** để ghi, thả ra để kết thúc. Buffer được trả về nếu $|\text{buf}| \geq L_{\min}$. Phù hợp với người dùng mới cần kiểm soát thủ công hơn.

---

## 2.10 — Pipeline Inference Online (Inferencer.predict)

**Nguồn:** `app/inferencer.py:L50–79`

**Yêu cầu nội dung:**
- Giải thích sự khác biệt giữa inference online và training: không có augmentation, dropout = 0, dùng `torch.no_grad()`.

### Bước 1 — Chuẩn hóa độ dài buffer

```latex
\mathbf{A} \in \mathbb{R}^{60 \times 258}, \quad
A_{t,:} =
\begin{cases}
\mathbf{x}_t & \text{nếu } t < |\text{buf}| \\
\mathbf{0}   & \text{nếu } t \geq |\text{buf}|}
\end{cases}
\tag{2.33}
```

### Bước 2 — Tiền xử lý

Áp dụng chuẩn hóa và trích xuất đặc trưng **giống hệt lúc training** (tái sử dụng cùng hàm `normalize_landmark_coordinates` và `extract_features`):

```latex
\mathbf{F} = \text{ExtractFeatures}\!\left(\text{Normalize}(\mathbf{A})\right) \in \mathbb{R}^{60 \times 756}
\tag{2.34}
```

### Bước 3 — Xác định độ dài thực

```latex
L_{\text{true}} = \max\left\{ t \;\Big|\; \sum_{j} |F_{t,j}| > 0 \right\} + 1
\tag{2.35}
```

### Bước 4 — Forward pass (không gradient)

```latex
\hat{\mathbf{y}} = \text{LandmarkTransformer}\!\left(\mathbf{F},\; L_{\text{true}}\right) \in \mathbb{R}^{C}
\tag{2.36}
```

### Bước 5 — Top-K dự đoán

```latex
P_k = \frac{e^{\hat{y}_k}}{\sum_j e^{\hat{y}_j}}, \qquad
\text{output} = \left\{ \left(\text{label}_k,\, P_k\right) \right\}_{k \in \text{Top-}K}
\tag{2.37}
```

*Mặc định $K=5$; UI hiển thị top-1 với thanh xác suất top-5.*

---

## 2.11 — Tích hợp LLM để sinh câu (LLMThread)

**Nguồn:** `app/llm_client.py`

**Yêu cầu nội dung:**
- Giải thích vai trò: mô hình Transformer chỉ nhận dạng *từng từ đơn lẻ* → cần LLM ghép thành câu tự nhiên.
- Hỗ trợ 2 backend: Google Gemini và OpenAI-compatible API.

**Prompt gửi đến LLM** (trình bày như một hộp code/quote trong Word):

```
Input:  ["BOOK", "READ", "WANT"]
Prompt: "Convert these ASL glosses into a natural English sentence: ..."
Output: "I want to read a book."
```

**Sơ đồ luồng xử lý bất đồng bộ** (vẽ bằng Sequence Diagram hoặc mô tả dạng bảng):

| Bước | Thread | Hành động |
|---|---|---|
| 1 | Main/UI Thread | Phát tín hiệu `sign_detected` → thêm từ vào danh sách |
| 2 | Main/UI Thread | Người dùng nhấn "Generate" → gọi `_generate_sentence()` |
| 3 | LLMThread (QThread) | Gọi API Gemini/OpenAI với danh sách từ |
| 4 | LLMThread | Phát tín hiệu `llm_result` với câu trả về |
| 5 | Main/UI Thread | Cập nhật UI (sentence card) |

**Lý do dùng luồng riêng:** Tránh block UI trong khi chờ phản hồi API (latency 1–3s).

---

## Cập nhật sơ đồ khối tổng thể (mục 2.1)

Khi viết mục 2.1, cần vẽ **hai sơ đồ**:

**Hình 2.1a — Training Pipeline:**
```
WLASL Videos → MediaPipe → .npy (258-dim) → Normalize → Feature Engineering (756-dim)
→ LandmarkTransformer → Cross-Entropy Loss → AdamW → Checkpoint (.pt)
```

**Hình 2.1b — Inference Pipeline (Ứng dụng thực tế):**
```
Webcam → MediaPipe (per frame) → SignSegmenter (boundary detection)
→ Buffer → Inferencer.predict() → Top-K words → LLMThread → Câu hoàn chỉnh
```

Giải thích mối liên hệ: Checkpoint từ training pipeline được nạp vào Inferencer để dùng trong inference pipeline.

---

*File hướng dẫn này được tạo từ phân tích source code dự án tại `scripts/train_transformer.py`, `app/inferencer.py`, `app/segmenter.py`, `app/camera_thread.py`, `app/llm_client.py`, và `extracted_full_padded.py`.*
