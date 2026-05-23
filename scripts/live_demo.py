"""
Real-time ASL sign recognition using webcam.
Uses the same MediaPipe Tasks HolisticLandmarker as extracted_full_padded.py.

Controls:
  q — quit
  r — reset frame buffer
  d — toggle landmark drawing
"""

import argparse
import collections
import time
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from train_transformer import (
    ANGLE_DIM,
    INPUT_SIZE,
    LandmarkTransformer,
    extract_features,
    normalize_landmark_coordinates,
)

BUFFER_SIZE = 60

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "holistic_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)

# Hand landmark connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Key pose connections for drawing (upper body only)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Real-time ASL sign recognition via webcam.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-frames", type=int, default=20,
                   help="Minimum buffered frames before predicting.")
    p.add_argument("--pred-interval", type=int, default=5,
                   help="Run inference every N frames.")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model + MediaPipe setup
# ---------------------------------------------------------------------------

def ensure_model_file():
    if MODEL_PATH.exists():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe holistic model to {MODEL_PATH} ...")
    urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    id_to_label = ckpt["id_to_label"]
    stored_input_size = int(ckpt.get("input_size", INPUT_SIZE))
    include_angles = stored_input_size != (INPUT_SIZE - ANGLE_DIM)
    ckpt_args = ckpt.get("args", {})

    model = LandmarkTransformer(
        input_size=stored_input_size,
        d_model=int(ckpt_args.get("d_model", 256)),
        nhead=int(ckpt_args.get("nhead", 8)),
        num_layers=int(ckpt_args.get("num_layers", 4)),
        num_classes=len(id_to_label),
        dropout=0.0,
        dim_feedforward=int(ckpt_args.get("dim_feedforward", 512)),
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, id_to_label, include_angles


def create_landmarker():
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    return vision.HolisticLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Landmark extraction  (identical format to extracted_full_padded.py)
# ---------------------------------------------------------------------------

def landmark_list_to_array(landmarks, count, dims):
    if not landmarks:
        return np.zeros(count * dims, dtype=np.float32)
    values = []
    for lm in landmarks[:count]:
        values.extend([lm.x or 0.0, lm.y or 0.0, lm.z or 0.0])
        if dims == 4:
            values.append(lm.visibility or 0.0)
    while len(values) < count * dims:
        values.append(0.0)
    return np.array(values, dtype=np.float32)


def extract_landmark_vector(results):
    """Convert HolisticLandmarker results to (258,) array — same layout as training."""
    pose = landmark_list_to_array(results.pose_landmarks, 33, 4)
    left_hand = landmark_list_to_array(results.left_hand_landmarks, 21, 3)
    right_hand = landmark_list_to_array(results.right_hand_landmarks, 21, 3)
    return np.concatenate([pose, left_hand, right_hand])


def buffer_to_array(frame_buffer):
    """Pad buffer to (60, 258) — frames first, zeros at end (matches training)."""
    n = len(frame_buffer)
    array = np.zeros((BUFFER_SIZE, 258), dtype=np.float32)
    array[:n] = np.array(frame_buffer, dtype=np.float32)
    return array


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(model, landmark_array, include_angles, device, top_k):
    normalized = normalize_landmark_coordinates(landmark_array)
    features = extract_features(normalized, include_angles=include_angles)

    is_nonzero = np.abs(features).sum(axis=1) > 0
    nonzero_idx = np.where(is_nonzero)[0]
    true_length = int(nonzero_idx[-1] + 1) if len(nonzero_idx) > 0 else 1

    features_t = torch.from_numpy(features).unsqueeze(0).to(device)
    lengths_t = torch.tensor([true_length])

    with torch.no_grad():
        logits = model(features_t, lengths_t)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_indices = probs.topk(min(top_k, len(probs)))

    return top_indices.cpu().tolist(), top_probs.cpu().tolist()


# ---------------------------------------------------------------------------
# Drawing  (manual — mp.solutions.drawing_utils not available in Tasks API)
# ---------------------------------------------------------------------------

def lm_to_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def draw_hand(frame, landmarks, connections, dot_color, line_color):
    if not landmarks:
        return
    h, w = frame.shape[:2]
    pts = [lm_to_px(lm, w, h) for lm in landmarks]
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], line_color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, dot_color, -1)


def draw_pose(frame, landmarks, connections, dot_color, line_color):
    if not landmarks:
        return
    h, w = frame.shape[:2]
    pts = [lm_to_px(lm, w, h) for lm in landmarks]
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], line_color, 1)
    for i in set(idx for pair in connections for idx in pair):
        if i < len(pts):
            cv2.circle(frame, pts[i], 3, dot_color, -1)


def draw_landmarks(frame, results):
    draw_pose(frame, results.pose_landmarks, POSE_CONNECTIONS,
              (180, 180, 255), (150, 150, 220))
    draw_hand(frame, results.left_hand_landmarks, HAND_CONNECTIONS,
              (0, 230, 0), (0, 180, 0))
    draw_hand(frame, results.right_hand_landmarks, HAND_CONNECTIONS,
              (0, 140, 255), (0, 100, 220))


def draw_ui(frame, top_indices, top_probs, id_to_label, buffer_size, fps, ready):
    h, w = frame.shape[:2]

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 0), 2)

    # Buffer bar
    bar_x, bar_y, bar_w, bar_h = 12, h - 36, 220, 14
    fill = int(bar_w * min(buffer_size, BUFFER_SIZE) / BUFFER_SIZE)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                  (0, 200, 100) if ready else (0, 140, 220), -1)
    cv2.putText(frame, f"Buffer {min(buffer_size, BUFFER_SIZE)}/{BUFFER_SIZE}",
                (bar_x + bar_w + 8, bar_y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    if not ready or not top_indices:
        cv2.putText(frame, f"Collecting frames... ({buffer_size}/{BUFFER_SIZE})",
                    (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 220), 1)
        return

    # Prediction panel (top-right)
    panel_w = 300
    panel_x = w - panel_w - 10
    panel_h = 20 + len(top_indices) * 38 + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x - 8, 8), (w - 8, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "Top predictions", (panel_x, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    for rank, (idx, prob) in enumerate(zip(top_indices, top_probs)):
        label = id_to_label.get(str(idx), f"cls_{idx}")
        y = 55 + rank * 38
        conf_len = int((panel_w - 10) * prob)
        cv2.rectangle(frame, (panel_x, y - 16),
                      (panel_x + conf_len, y - 4),
                      (0, 180, 80) if rank == 0 else (60, 60, 80), -1)
        cv2.putText(frame, f"{rank + 1}. {label}  {prob:.0%}",
                    (panel_x, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60 if rank == 0 else 0.52,
                    (0, 255, 120) if rank == 0 else (190, 190, 190),
                    2 if rank == 0 else 1)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    ensure_model_file()

    print(f"Loading checkpoint: {args.checkpoint}")
    model, id_to_label, include_angles = load_model(args.checkpoint, device)
    print(f"Classes     : {len(id_to_label)}")
    print(f"Device      : {device}")

    landmarker = create_landmarker()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        landmarker.close()
        raise RuntimeError(f"Cannot open camera index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    frame_buffer = collections.deque(maxlen=BUFFER_SIZE)
    top_indices, top_probs = [], []
    frame_count = 0
    fps = 0.0
    fps_start = time.time()
    draw_lm = True

    print("Ready.  q = quit | r = reset buffer | d = toggle landmarks")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

        frame_buffer.append(extract_landmark_vector(results))
        frame_count += 1

        ready = len(frame_buffer) >= args.min_frames
        if ready and frame_count % args.pred_interval == 0:
            landmark_array = buffer_to_array(list(frame_buffer))
            top_indices, top_probs = predict(
                model, landmark_array, include_angles, device, args.top_k
            )

        if frame_count % 30 == 0:
            elapsed = time.time() - fps_start
            fps = 30.0 / elapsed if elapsed > 0 else 0.0
            fps_start = time.time()

        if draw_lm:
            draw_landmarks(frame, results)
        draw_ui(frame, top_indices, top_probs, id_to_label, len(frame_buffer), fps, ready)

        cv2.imshow("ASL Sign Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            frame_buffer.clear()
            top_indices, top_probs = [], []
            print("Buffer reset.")
        elif key == ord("d"):
            draw_lm = not draw_lm

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
