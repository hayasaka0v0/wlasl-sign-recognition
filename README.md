# ASL Sign Language Recognition

Real-time American Sign Language (ASL) recognition desktop app trained on the [WLASL dataset](https://github.com/dxli94/WLASL). The system uses MediaPipe for landmark extraction and a Transformer model to classify signs, with an optional Gemini integration to compose detected words into natural sentences.

## Requirements

- Python 3.14+
- [uv](https://github.com/astral-sh/uv) package manager
- A webcam
- WLASL dataset videos (for training only)

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd New_DATN_Test
uv sync
```

### 2. Configure API key (optional)

The app integrates with Google Gemini to form sentences from detected signs. Create a `.env` file in the project root:

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
```

You can also set it later via the **Set Gemini Key** button inside the app.

---

## Running the desktop app

A pre-trained checkpoint is required. Place it under `checkpoints/`, then run:

```bash
uv run python main.py --checkpoint checkpoints/asl100_transformer_v4_no_weight_best.pt
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/asl100_transformer_v4_no_weight_best.pt` | Path to model checkpoint |
| `--camera` | `0` | Camera device index |
| `--confidence` | `0.35` | Minimum confidence threshold (0–1) |

---

## Training from scratch

Follow these steps in order.

### Step 1 — Extract landmarks

Place raw WLASL `.mp4` videos under `dataset/WLASL2000/`, then run:

```bash
uv run python scripts/extracted_full_padded.py
# Quick smoke test with only 50 videos:
uv run python scripts/extracted_full_padded.py --limit 50
```

Output: `.npy` files saved to `landmarks/WLASL2000_padded/`.

Each file is a `(60, 258)` array — 60 frames, 258 features (33 pose × 4 + 21 left-hand × 3 + 21 right-hand × 3). Videos longer than 60 frames are uniformly downsampled; shorter ones are zero-padded.

### Step 2 — Build metadata

```bash
uv run python scripts/prepare_landmark_dataset.py
```

Writes `landmarks/WLASL2000_padded/metadata.csv` and `class_distribution.csv`.

### Step 3 — Train

**Transformer (recommended):**

```bash
uv run python scripts/train_transformer.py --num-classes 100 --run-name asl100_v1
```

**BiGRU baseline:**

```bash
uv run python scripts/train_landmark_model_padded_data.py --num-classes 100 --run-name wlasl100_bigru
```

Key training flags:

| Flag | Default | Description |
|---|---|---|
| `--num-classes` | — | Number of top classes to train on |
| `--run-name` | — | Prefix for saved checkpoint files |
| `--d-model` | `256` | Transformer embedding dimension |
| `--nhead` | `8` | Number of attention heads |
| `--num-layers` | `4` | Transformer encoder layers |
| `--weighted-sampler` | off | Enable weighted sampling for class imbalance |
| `--no-normalize` | off | Disable shoulder-centered normalization |

Checkpoints are saved to `checkpoints/<run-name>_best.pt` and `checkpoints/<run-name>_last.pt`.

### Step 4 — Evaluate

```bash
uv run python scripts/evaluate_transformer.py --checkpoint checkpoints/asl100_v1_best.pt
```

Reports are written to `reports/`.

---

## Project structure

```
├── main.py                          # App entry point
├── app/
│   ├── camera_thread.py             # Webcam capture + MediaPipe thread
│   ├── inferencer.py                # Model inference
│   ├── segmenter.py                 # Sign boundary detection
│   ├── main_window.py               # PyQt6 UI
│   └── llm_client.py                # Gemini sentence generation
├── scripts/
│   ├── extracted_full_padded.py     # Landmark extraction
│   ├── prepare_landmark_dataset.py  # Build metadata CSV
│   ├── train_transformer.py         # Transformer training + model definition
│   ├── train_landmark_model_padded_data.py  # BiGRU training
│   └── evaluate_transformer.py      # Evaluation
├── models/
│   └── holistic_landmarker.task     # MediaPipe model (auto-downloaded if missing)
├── checkpoints/                     # Saved model weights and experiment logs
├── landmarks/WLASL2000_padded/      # Extracted .npy files and CSVs
└── dataset/WLASL2000/               # Raw .mp4 source videos
```

---

## How it works

1. **Landmark extraction** — MediaPipe `HolisticLandmarker` extracts pose, left-hand, and right-hand keypoints from each video frame.
2. **Feature engineering** — At inference time, raw 258-dim landmarks are expanded to a 756-dim feature vector per frame: selected pose coordinates + pairwise hand distances + finger joint angles + motion deltas.
3. **Normalization** — Coordinates are shoulder-centered (translated to the midpoint between shoulders, divided by shoulder width) for scale and position invariance.
4. **Transformer encoder** — Positional encoding is added to the frame sequence, which is processed by a multi-head self-attention encoder and mean-pooled over valid (non-padding) frames before classification.
5. **Sign segmentation** — The `SignSegmenter` detects sign boundaries either automatically via hand-motion thresholding or manually via Space bar hold.
