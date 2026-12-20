# Sam: mô hình ngôn ngữ tiếng Việt 260M tham số, train từ đầu

**A Vietnamese LLM built from scratch in PyTorch: 260M-parameter decoder-only transformer, pretrained on ~5B Vietnamese tokens, fine-tuned into a small chat assistant. Runs on free/cheap Colab and Kaggle GPUs.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-260.5M-blue)
![Context](https://img.shields.io/badge/context-1024%20tokens-blue)
![Language](https://img.shields.io/badge/ng%C3%B4n%20ng%E1%BB%AF-ti%E1%BA%BFng%20Vi%E1%BB%87t-red)
![Colab](https://img.shields.io/badge/Colab-T4%20%7C%20A100-F9AB00?logo=googlecolab&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-T4-20BEFF?logo=kaggle&logoColor=white)
[![Stars](https://img.shields.io/github/stars/quoctinapp/LLMs_from_Scratch?style=social)](https://github.com/quoctinapp/LLMs_from_Scratch/stargazers)

Sam là một trợ lý trò chuyện tiếng Việt nhỏ, được xây từ con số 0: tự viết kiến trúc transformer, tự train tokenizer, tự gom và lọc dữ liệu, pretrain rồi fine-tune. Không dùng trọng số của mô hình nào có sẵn.

Mục tiêu của dự án là đi hết một vòng làm LLM với ngân sách của một người: mọi bước đều chạy được trên Colab hoặc Kaggle, mỗi phiên tự lưu checkpoint và tự chạy tiếp khi bị ngắt.

## Điểm chính

- **Viết từ đầu, gọn:** toàn bộ mô hình nằm trong một file (`src/sam_model.py`, khoảng 340 dòng), chỉ phụ thuộc PyTorch.
- **Kiến trúc hiện đại:** RMSNorm, RoPE, SwiGLU, QK-norm, logit soft-capping, dùng chung embedding vào/ra.
- **Tối ưu bằng Muon** cho các ma trận trong block, AdamW cho phần còn lại, lịch học WSD.
- **Sinh chữ nhanh** nhờ KV cache, có top-k, top-p, phạt lặp và chặn lặp n-gram.
- **Dữ liệu tiếng Việt ~5 tỷ token:** Wikipedia, FineWeb2-HQ, FinePDFs, có lọc chất lượng và khử trùng lặp.
- **SFT biết trả lời câu hỏi gộp nhiều ý**, vẫn giữ kiến thức từ pretrain nhờ ôn lại Wikipedia trong lúc fine-tune.

## Kiến trúc

| Thành phần | Giá trị |
|---|---|
| Kiểu mô hình | Decoder-only transformer (pre-norm) |
| Số tham số | **260.5M** |
| Số lớp | 18 |
| Số chiều ẩn (d_model) | 1024 |
| Số đầu attention | 16 (head dim 64) |
| MLP | SwiGLU, hidden 2752 |
| Độ dài ngữ cảnh | 1024 token |
| Từ vựng | 32.000 (BPE, train trên Wikipedia tiếng Việt) |
| Chuẩn hóa | RMSNorm, QK-norm trên query/key |
| Mã hóa vị trí | RoPE |
| Embedding | Tied (lớp vào và lớp ra dùng chung trọng số) |
| Logit soft-cap | 30 |
| Optimizer | Muon (ma trận trong block) + AdamW (embedding, norm) |
| Lịch học | WSD: warmup, giữ LR cố định, hạ về 0 ở 25% bước cuối |
| Suy luận | KV cache |

Một vài chi tiết:

- **QK-norm** chuẩn hóa query và key bằng RMSNorm trước khi nhân, giúp attention ổn định khi dùng LR cao của Muon.
- **Muon** trực giao hóa cập nhật bằng vài vòng lặp Newton-Schulz. Ma trận `qkv` được tách thành 3 phần trước khi trực giao hóa, để q, k, v được xử lý riêng.
- **Lịch WSD** (warmup, stable, decay) giữ LR cố định tới 75% số bước rồi mới hạ. Nhờ vậy có thể dừng sớm hay kéo dài quá trình train mà không phải tính lại lịch từ đầu.
- Các lớp chiếu ra (`proj`, `w2`) khởi tạo bằng 0, nên lúc mới train mỗi block gần như là phép đồng nhất.

## Pipeline

```
 ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
 │ 1. Chuẩn bị      │──▶│ 2. Pretrain      │──▶│ 3. Pretrain      │──▶│ 4. SFT           │
 │    dữ liệu       │   │    baseline (v2) │   │    kiến thức (v3)│   │    trợ lý Sam    │
 └──────────────────┘   └──────────────────┘   └──────────────────┘   └──────────────────┘
  Wikipedia + web +      110M tham số,          260M tham số,          ghép câu nhiều ý,
  PDF, lọc, khử trùng,   Wikipedia, T4          ~5,1 tỷ token, A100    ôn Wikipedia, T4
  tokenizer BPE 32k
```

### 1. Chuẩn bị dữ liệu

- `train_baseline.py --prepare` tải Wikipedia tiếng Việt (`wikimedia/wikipedia`, bản 20231101.vi), train tokenizer BPE 32k có sẵn các token đặc biệt cho hội thoại (`<|user|>`, `<|assistant|>`, `<|endoftext|>`...), rồi mã hóa thành `train.bin` / `val.bin`.
- `prepare_data.py` lấy thêm văn bản tiếng Việt từ Hugging Face theo kiểu stream, không cần tải cả bộ về máy:

  | Nguồn | Nội dung | Mặc định |
  |---|---|---|
  | `epfml/FineWeb2-HQ` | trang web tiếng Việt chất lượng cao | 3,5 tỷ token |
  | `HuggingFaceFW/finepdfs` | sách, giáo trình, bài báo trích từ PDF | 1 tỷ token |
  | `HuggingFaceFW/fineweb-2` | web tiếng Việt đã lọc (dự phòng) | tắt |

  Mỗi văn bản được chuẩn hóa Unicode NFC, bỏ bài quá ngắn, bài nhiều số và ký hiệu, bài không phải tiếng Việt (dựa trên tỷ lệ chữ có dấu) và bài lặp dòng. Bài trùng bị loại bằng hash BLAKE2b. Kết quả được lưu thành các mảnh `uint16` 200 triệu token, kèm `manifest.json`. Script ghi lại tiến độ vào `state.json` nên có thể dừng và chạy tiếp bất cứ lúc nào.

### 2. Pretrain baseline (bản 2)

`train_baseline.py`: mô hình 12 lớp, 768 chiều (~110M tham số), train 6.000 bước trên Wikipedia. Đây là bản dùng để thử kiến trúc và optimizer trước khi tăng kích thước. Val loss trên Wikipedia đạt **2,293**.

### 3. Pretrain kiến thức (bản 3)

`train_knowledge.py`: mô hình 260.5M tham số, train 1 epoch trên toàn bộ dữ liệu web + PDF, cộng thêm Wikipedia lặp 2 lần, tổng khoảng 5,1 tỷ token (~19.500 bước, batch 262k token). Có hỗ trợ nhiều GPU với DDP, `torch.compile` và bf16/fp16 tự chọn theo GPU. Mỗi phiên tự dừng trước giới hạn thời gian của Colab và lưu checkpoint, mở lại là chạy tiếp. Val loss được đo riêng trên từng nguồn dữ liệu.

### 4. SFT thành trợ lý

`finetune.py` dạy mô hình trả lời theo định dạng hội thoại `<|user|> ... <|assistant|> ... <|endoftext|>`, loss chỉ tính trên phần trả lời.

- **Ghép câu nhiều ý:** dữ liệu hỏi đáp gốc chỉ có câu một ý. Mỗi epoch, khoảng 30% mẫu được ghép ngẫu nhiên từ 2 đến 4 cặp thành một tin nhắn, nối bằng nhiều cách tự nhiên ("còn", "à mà", "với lại", đánh số, xuống dòng, viết thường...). Câu trả lời ghép đúng theo thứ tự các ý. Mô hình học cách tách ý ngay trong trọng số, lúc chạy không cần code nào để tách câu hỏi.
- **Ôn Wikipedia để không quên:** mỗi bước học thêm vài đoạn văn bản pretrain. Loss Wikipedia được theo dõi sau mỗi epoch. Khi chọn epoch tốt nhất, epoch nào làm loss này tăng quá ngưỡng (`VAL_TOL`) sẽ bị xếp sau các epoch còn giữ được kiến thức.
- **Chấm điểm mỗi epoch:** câu đã học (đúng y hệt), câu đã học nhưng hỏi kiểu khác, câu cùng ý viết khác chưa từng học, câu kiến thức ngoài dữ liệu fine-tune (thủ đô, tác giả...) và loss Wikipedia. Script lưu lại epoch tốt nhất.

## Kết quả

**Pretrain** (val loss, cross-entropy trên mỗi token, càng thấp càng tốt):

| Mô hình | Tham số | Dữ liệu | Val Wikipedia | Val web |
|---|---|---|---|---|
| Bản 2 | 110M | Wikipedia | 2,293 | – |
| **Bản 3** | **260.5M** | Wikipedia + web + PDF, ~5,1 tỷ token | **2,176** | **1,996** |

**SFT** (epoch được chọn: 12):

| Bài kiểm tra | Kết quả |
|---|---|
| Câu đã học, trả lời đúng y hệt | **96%** |
| Câu đã học nhưng hỏi kiểu khác (thêm "Sam ơi", viết thường, bỏ dấu hỏi...) | **85%** |

## Bắt đầu nhanh

### Cài đặt

```bash
git clone https://github.com/quoctinapp/LLMs_from_Scratch.git
cd LLMs_from_Scratch
pip install -r requirements.txt
```

Các script đọc cấu hình từ biến môi trường, nên chỉ cần đổi đường dẫn hay siêu tham số mà không phải sửa code. Chạy từ thư mục gốc của repo.

### Chạy toàn bộ pipeline trên máy có GPU

```bash
# 1. Wikipedia + tokenizer, rồi dữ liệu web/PDF
python src/train_baseline.py --prepare
TOKENIZER=out_v2/data/tokenizer.json OUT_DATA=data_v3 python src/prepare_data.py

# 2. Pretrain baseline (tùy chọn)
python src/train_baseline.py

# 3. Pretrain bản 3, 260M
DATA_DIR=data_v3 WIKI_DIR=out_v2/data OUT_DIR=out_v3 python src/train_knowledge.py

# 4. SFT trên file hỏi đáp
BASE_MODEL=out_v3/best_model.pt TOKENIZER=data_v3/tokenizer.json \
QA_PATH=data/qa OUT_DIR=out_sft \
REPLAY_BIN=out_v2/data/train.bin VAL_BIN=out_v2/data/val.bin \
python src/finetune.py
```

Muốn chạy thử nhanh với ít dữ liệu, giảm `TARGET_M` (ví dụ `TARGET_M=fw2hq=50,pdf=10`) hoặc `EPOCHS`, `MAX_STEPS`.

### Trò chuyện với Sam

```bash
SFT_PATH=out_sft/sft_model.pt TOKENIZER=data_v3/tokenizer.json python src/finetune.py --chat
```

Có thể hỏi gộp nhiều ý trong một tin nhắn, ví dụ: *"Thủ đô của Pháp là gì? Còn tác giả Truyện Kiều là ai?"*. Gõ `moi` để xóa lịch sử, `thoat` để dừng.

### Dữ liệu hỏi đáp cho SFT

`QA_PATH` nhận một file hoặc một thư mục chứa các file `.json` / `.jsonl`. Mỗi mục là một cặp hỏi đáp:

```json
{"questions": [
  {"message": "xin chào", "response": "Xin chào! Tớ là Sam."},
  {"message": "Thủ đô của Nhật Bản là gì?", "response": "Thủ đô của Nhật Bản là Tokyo."}
]}
```

Chấp nhận cả khóa `question` / `answer`.

### Chạy trên Colab / Kaggle

Mỗi bước có sẵn một notebook trong `notebooks/`. Notebook tự ghi script ra máy ảo bằng `%%writefile`, đọc và lưu dữ liệu trên Google Drive, nên chỉ cần mở lên và chạy lần lượt từng ô.

| Notebook | Bước | GPU | |
|---|---|---|---|
| `prepare_data_colab.ipynb` | Tải, lọc, mã hóa dữ liệu web/PDF | CPU | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/quoctinapp/LLMs_from_Scratch/blob/main/notebooks/prepare_data_colab.ipynb) |
| `train_baseline_colab.ipynb` | Pretrain bản 2 | T4 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/quoctinapp/LLMs_from_Scratch/blob/main/notebooks/train_baseline_colab.ipynb) |
| `train_knowledge_colab.ipynb` | Pretrain bản 3 (260M) | A100 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/quoctinapp/LLMs_from_Scratch/blob/main/notebooks/train_knowledge_colab.ipynb) |
| `finetune_kaggle.ipynb` | SFT và trò chuyện | Kaggle T4 | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/quoctinapp/LLMs_from_Scratch/blob/main/notebooks/finetune_kaggle.ipynb) |

## Cấu trúc repo

```
LLMs_from_Scratch/
├── src/
│   ├── sam_model.py         # GPT, RMSNorm, RoPE, KV cache, sinh chữ, Muon
│   ├── prepare_data.py      # stream, lọc, khử trùng, mã hóa dữ liệu web/PDF
│   ├── train_baseline.py    # tokenizer + pretrain bản 2 (110M)
│   ├── train_knowledge.py   # pretrain bản 3 (260M), DDP, chạy tiếp theo phiên
│   └── finetune.py          # SFT, ghép câu nhiều ý, ôn Wikipedia, chấm điểm, chat
├── notebooks/               # notebook Colab / Kaggle cho từng bước
├── requirements.txt
└── README.md
```

Khi sửa file trong `src/`, nhớ cập nhật ô `%%writefile` tương ứng trong notebook để hai bên giống nhau.

## Lộ trình

- [x] Kiến trúc GPT với QK-norm, RoPE, SwiGLU, KV cache
- [x] Optimizer Muon và lịch học WSD
- [x] Pipeline dữ liệu tiếng Việt ~5 tỷ token, có thể dừng và chạy tiếp
- [x] Pretrain 260M tham số
- [x] SFT trả lời câu nhiều ý, chống quên kiến thức
- [ ] Đưa trọng số lên Hugging Face Hub
- [ ] Demo trên web (Gradio / Hugging Face Spaces)
- [ ] Mở rộng ngữ cảnh lên 2048 token
- [ ] Hội thoại nhiều lượt, có nhớ lịch sử
- [ ] Bộ đánh giá tiếng Việt chuẩn hóa để so với các mô hình khác
- [ ] Lượng tử hóa để chạy trên CPU

## Ghi nguồn dữ liệu

Wikipedia tiếng Việt (CC BY-SA). FineWeb2-HQ, FineWeb-2 và FinePDFs dùng giấy phép ODC-By 1.0, kèm điều khoản sử dụng của Common Crawl.

## Đóng góp

Mọi góp ý, issue và pull request đều được hoan nghênh. Nếu thấy dự án có ích, hãy cho repo một ⭐.
