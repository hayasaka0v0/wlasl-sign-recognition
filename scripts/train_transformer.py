import argparse
import csv
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LANDMARK_ROOT = Path("landmarks/WLASL2000_padded")
METADATA_PATH = LANDMARK_ROOT / "metadata.csv"
CLASS_DISTRIBUTION_PATH = LANDMARK_ROOT / "class_distribution.csv"
CHECKPOINT_DIR = Path("checkpoints")
EXPERIMENT_LOG_PATH = CHECKPOINT_DIR / "experiments_transformer.csv"

MAX_SEQ_LEN = 60

# Key pose landmarks: nose, shoulders, elbows, wrists, hips (9 points)
POSE_IDX = np.array([0, 11, 12, 13, 14, 15, 16, 23, 24])

# Precomputed pairwise index arrays for 21 hand landmarks → 210 pairs per hand
_HAND_PAIRS = np.array(list(combinations(range(21), 2)))
PAIR_I = _HAND_PAIRS[:, 0]
PAIR_J = _HAND_PAIRS[:, 1]
N_PAIRS = len(_HAND_PAIRS)  # 210

COORD_DIM = len(POSE_IDX) * 3 + 21 * 3 + 21 * 3  # 27 + 63 + 63 = 153
DIST_DIM = N_PAIRS * 2                              # 210 * 2 = 420
ANGLE_DIM = 15 * 2                                  # 15 angles × 2 hands = 30
MOTION_DIM = COORD_DIM                              # 153
INPUT_SIZE = COORD_DIM + DIST_DIM + ANGLE_DIM + MOTION_DIM  # 756

# Pose landmark index pairs to swap when horizontally flipping
POSE_FLIP_PAIRS = [(11, 12), (13, 14), (15, 16), (23, 24)]

# Coordinate columns in the 258-dim raw array (excludes visibility channels)
COORDINATE_INDICES = np.array([i for i in range(258) if not (i < 132 and i % 4 == 3)])

# Finger joint triplets (joint_before, joint_at, joint_after): angle computed at joint_at
# 3 bends per finger × 5 fingers = 15 angles per hand
_TRIPLETS = np.array([
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Pinky
])
TRIPLET_A = _TRIPLETS[:, 0]
TRIPLET_B = _TRIPLETS[:, 1]
TRIPLET_C = _TRIPLETS[:, 2]


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_labels(class_distribution_path, num_classes):
    rows = read_csv(class_distribution_path)
    rows = [r for r in rows if int(r["train"]) > 0]
    rows.sort(key=lambda r: (-int(r["train"]), r["label"]))
    if num_classes > 0:
        rows = rows[:num_classes]
    labels = sorted(r["label"] for r in rows)
    label_to_id = {label: i for i, label in enumerate(labels)}
    id_to_label = {str(i): label for label, i in label_to_id.items()}
    return label_to_id, id_to_label


def load_split_rows(metadata_path, label_to_id, max_samples_per_split=None):
    selected = set(label_to_id)
    split_rows = {"train": [], "val": [], "test": []}
    for row in read_csv(metadata_path):
        if row["valid"] != "1" or row["label"] not in selected or row["split"] not in split_rows:
            continue
        split_rows[row["split"]].append({
            "path": row["path"],
            "label": row["label"],
            "target": label_to_id[row["label"]],
            "video_id": row["video_id"],
        })
    if max_samples_per_split is not None:
        for split in split_rows:
            split_rows[split] = balanced_limit(split_rows[split], max_samples_per_split)
    return split_rows


def balanced_limit(rows, max_samples):
    by_label = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    limited = []
    labels = sorted(by_label)
    while len(limited) < max_samples:
        added = False
        for label in labels:
            if by_label[label]:
                limited.append(by_label[label].pop(0))
                added = True
                if len(limited) == max_samples:
                    break
        if not added:
            break
    return limited


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def normalize_landmark_coordinates(landmarks):
    normalized = landmarks.copy()
    pose = normalized[:, :132].reshape(-1, 33, 4)
    left_hand = normalized[:, 132:195].reshape(-1, 21, 3)
    right_hand = normalized[:, 195:258].reshape(-1, 21, 3)

    left_shoulder = pose[:, 11, :3]
    right_shoulder = pose[:, 12, :3]
    shoulder_visibility = pose[:, [11, 12], 3]

    centers = (left_shoulder + right_shoulder) / 2.0
    scales = np.linalg.norm(left_shoulder[:, :2] - right_shoulder[:, :2], axis=1)
    valid_reference = (
        np.isfinite(centers).all(axis=1)
        & np.isfinite(scales)
        & (scales > 1e-4)
        & (shoulder_visibility > 0.1).all(axis=1)
    )

    if valid_reference.any():
        fallback_center = np.median(centers[valid_reference], axis=0)
        fallback_scale = float(np.median(scales[valid_reference]))
    else:
        fallback_center = np.zeros(3, dtype=np.float32)
        fallback_scale = 1.0

    centers = np.where(valid_reference[:, None], centers, fallback_center)
    scales = np.where(valid_reference, scales, fallback_scale).astype(np.float32)
    scales = np.maximum(scales, 1e-4)

    for coords in (pose[:, :, :3], left_hand, right_hand):
        present = np.abs(coords).sum(axis=2, keepdims=True) > 0
        coords[:] = np.where(present, (coords - centers[:, None, :]) / scales[:, None, None], 0.0)

    return normalized.astype(np.float32)


def flip_landmarks(landmarks):
    """Horizontal flip: negate x coordinates and swap left/right landmarks."""
    flipped = landmarks.copy()

    pose = flipped[:, :132].reshape(-1, 33, 4)
    pose[:, :, 0] = -pose[:, :, 0]
    for left_idx, right_idx in POSE_FLIP_PAIRS:
        pose[:, [left_idx, right_idx]] = pose[:, [right_idx, left_idx]]
    flipped[:, :132] = pose.reshape(-1, 132)

    left = flipped[:, 132:195].copy()
    right = flipped[:, 195:258].copy()
    left[:, 0::3] = -left[:, 0::3]
    right[:, 0::3] = -right[:, 0::3]
    flipped[:, 132:195] = right   # left slot ← right hand
    flipped[:, 195:258] = left    # right slot ← left hand

    return flipped


def compute_cross_hand_distances(left_hand, right_hand):
    """left_hand, right_hand: (T, 21, 3) → (T, 441) all left-to-right landmark distances."""
    left_exp = left_hand[:, :, np.newaxis, :]    # (T, 21, 1, 3)
    right_exp = right_hand[:, np.newaxis, :, :]  # (T, 1, 21, 3)
    dists = np.linalg.norm(left_exp - right_exp, axis=3)  # (T, 21, 21)
    return dists.reshape(left_hand.shape[0], -1).astype(np.float32)  # (T, 441)


def compute_joint_angles(hand):
    """hand: (T, 21, 3) → (T, 15) bend angles in radians at each finger joint."""
    vec_a = hand[:, TRIPLET_A] - hand[:, TRIPLET_B]  # (T, 15, 3) — vector toward proximal joint
    vec_c = hand[:, TRIPLET_C] - hand[:, TRIPLET_B]  # (T, 15, 3) — vector toward distal joint

    norm_a = np.linalg.norm(vec_a, axis=2)  # (T, 15)
    norm_c = np.linalg.norm(vec_c, axis=2)
    valid = (norm_a > 1e-6) & (norm_c > 1e-6)

    dot = (vec_a * vec_c).sum(axis=2)
    cos_angle = np.where(valid, dot / np.maximum(norm_a * norm_c, 1e-8), 0.0)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.where(valid, np.arccos(cos_angle), 0.0).astype(np.float32)


def extract_features(landmarks, include_angles=True):
    """
    landmarks: (T, 258) normalized float32
    Returns:   (T, 756) when include_angles=True, (T, 726) when False

    Feature layout per frame:
      [0:153]   selected coordinates (9 pose × 3 + 21 left × 3 + 21 right × 3)
      [153:363] within-hand pairwise distances — left  (210)
      [363:573] within-hand pairwise distances — right (210)
      [573:588] finger joint angles — left hand  (15, only if include_angles)
      [588:603] finger joint angles — right hand (15, only if include_angles)
      [573/603:726/756] motion vectors (153)
    """
    T = landmarks.shape[0]

    pose = landmarks[:, :132].reshape(T, 33, 4)
    left_hand = landmarks[:, 132:195].reshape(T, 21, 3)
    right_hand = landmarks[:, 195:258].reshape(T, 21, 3)

    # Selected coordinates
    pose_sel = pose[:, POSE_IDX, :3]  # (T, 9, 3)
    coords = np.concatenate([
        pose_sel.reshape(T, -1),       # (T, 27)
        left_hand.reshape(T, -1),      # (T, 63)
        right_hand.reshape(T, -1),     # (T, 63)
    ], axis=1)  # (T, 153)

    # Within-hand pairwise Euclidean distances
    left_diff = left_hand[:, PAIR_I] - left_hand[:, PAIR_J]    # (T, 210, 3)
    right_diff = right_hand[:, PAIR_I] - right_hand[:, PAIR_J]  # (T, 210, 3)
    left_dists = np.linalg.norm(left_diff, axis=2)    # (T, 210)
    right_dists = np.linalg.norm(right_diff, axis=2)  # (T, 210)

    # Frame-to-frame velocity of selected coordinates
    motion = np.zeros_like(coords)   # (T, 153)
    motion[1:] = coords[1:] - coords[:-1]

    if include_angles:
        left_angles = compute_joint_angles(left_hand)   # (T, 15)
        right_angles = compute_joint_angles(right_hand)  # (T, 15)
        return np.concatenate([
            coords, left_dists, right_dists, left_angles, right_angles, motion,
        ], axis=1).astype(np.float32)

    return np.concatenate([
        coords, left_dists, right_dists, motion,
    ], axis=1).astype(np.float32)


def temporal_shift_sequence(landmarks, max_shift):
    if max_shift <= 0:
        return landmarks
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return landmarks
    if shift > 0:
        pad = np.repeat(landmarks[:1], shift, axis=0)
        return np.concatenate([pad, landmarks[:-shift]], axis=0)
    shift = abs(shift)
    pad = np.repeat(landmarks[-1:], shift, axis=0)
    return np.concatenate([landmarks[shift:], pad], axis=0)


def aug_resample(landmarks, min_rate=0.5, max_rate=1.5):
    """Stretch or squash the time axis then pad/truncate back to MAX_SEQ_LEN."""
    T = landmarks.shape[0]
    rate = random.uniform(min_rate, max_rate)
    new_len = max(2, int(round(T * rate)))
    old_t = np.linspace(0.0, 1.0, T)
    new_t = np.linspace(0.0, 1.0, new_len)
    resampled = np.empty((new_len, landmarks.shape[1]), dtype=np.float32)
    for j in range(landmarks.shape[1]):
        resampled[:, j] = np.interp(new_t, old_t, landmarks[:, j])
    if new_len >= T:
        return resampled[:T]
    pad = np.zeros((T - new_len, landmarks.shape[1]), dtype=np.float32)
    return np.concatenate([resampled, pad], axis=0)


def aug_landmark_cutout(landmarks, max_len=8):
    """Zero out a randomly chosen hand for a contiguous block of frames."""
    groups = [(132, 195), (195, 258)]  # left hand, right hand
    landmarks = landmarks.copy()
    start, end = random.choice(groups)
    t_start = random.randint(0, landmarks.shape[0] - 1)
    t_end = min(landmarks.shape[0], t_start + random.randint(1, max_len))
    landmarks[t_start:t_end, start:end] = 0.0
    return landmarks


def apply_noise_and_masking(landmarks, noise_std, frame_mask_prob):
    if noise_std > 0:
        noise = np.random.normal(0.0, noise_std, size=(landmarks.shape[0], len(COORDINATE_INDICES)))
        landmarks[:, COORDINATE_INDICES] += noise.astype(np.float32)
    if frame_mask_prob > 0:
        mask = np.random.random(landmarks.shape[0]) < frame_mask_prob
        for i in np.where(mask)[0]:
            landmarks[i] = landmarks[max(0, i - 1)]
    return landmarks


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LandmarkDataset(Dataset):
    def __init__(self, rows, normalize=True, augment=False, flip_prob=0.5,
                 noise_std=0.0, frame_mask_prob=0.0, temporal_shift=0,
                 resample_rate=(0.5, 1.5), cutout_prob=0.5, cutout_max_len=8,
                 include_angles=True):
        self.rows = rows
        self.normalize = normalize
        self.augment = augment
        self.flip_prob = flip_prob
        self.noise_std = noise_std
        self.frame_mask_prob = frame_mask_prob
        self.temporal_shift = temporal_shift
        self.resample_rate = resample_rate
        self.cutout_prob = cutout_prob
        self.cutout_max_len = cutout_max_len
        self.include_angles = include_angles

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        landmarks = np.load(row["path"]).astype(np.float32)  # (60, 258)

        if self.normalize:
            landmarks = normalize_landmark_coordinates(landmarks)

        if self.augment:
            if random.random() < self.flip_prob:
                landmarks = flip_landmarks(landmarks)
            landmarks = aug_resample(landmarks, *self.resample_rate)
            if random.random() < self.cutout_prob:
                landmarks = aug_landmark_cutout(landmarks, self.cutout_max_len)
            landmarks = temporal_shift_sequence(landmarks, self.temporal_shift)
            landmarks = apply_noise_and_masking(landmarks, self.noise_std, self.frame_mask_prob)

        features = extract_features(landmarks, include_angles=self.include_angles)

        is_nonzero = np.abs(features).sum(axis=1) > 0
        nonzero_idx = np.where(is_nonzero)[0]
        true_length = int(nonzero_idx[-1] + 1) if len(nonzero_idx) > 0 else 1

        return (
            torch.from_numpy(features),
            torch.tensor(row["target"], dtype=torch.long),
            true_length,
        )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LandmarkTransformer(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, num_classes,
                 dropout, dim_feedforward, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN: more stable training than Post-LN
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features, lengths):
        B, T, _ = features.shape

        x = self.input_proj(features)  # (B, T, d_model)

        positions = torch.arange(T, device=features.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)

        # True where frame is padding (should be ignored by attention)
        lengths_dev = lengths.to(features.device)
        pad_mask = torch.arange(T, device=features.device).unsqueeze(0) >= lengths_dev.unsqueeze(1)

        x = self.encoder(x, src_key_padding_mask=pad_mask)  # (B, T, d_model)

        # Mean pool over non-padded frames
        valid = (~pad_mask).float().unsqueeze(2)   # (B, T, 1)
        x = (x * valid).sum(1) / valid.sum(1).clamp(min=1.0)  # (B, d_model)

        return self.classifier(x)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def topk_correct(logits, targets, topk=(1, 5)):
    max_k = min(max(topk), logits.shape[1])
    predictions = logits.topk(max_k, dim=1).indices
    correct = predictions.eq(targets.unsqueeze(1))
    return [correct[:, :min(k, logits.shape[1])].any(dim=1).sum().item() for k in topk]


def mixup_batch(features, targets, lengths, alpha):
    """Mix pairs of samples within a batch. Returns mixed features, both label sets, lam, and mixed lengths."""
    lam = float(np.random.beta(alpha, alpha))
    B = features.size(0)
    idx = torch.randperm(B, device=features.device)
    mixed_features = lam * features + (1.0 - lam) * features[idx]
    mixed_lengths = torch.maximum(lengths, lengths[idx])
    return mixed_features, targets, targets[idx], lam, mixed_lengths


def run_epoch(model, dataloader, criterion, optimizer, device, train, mixup_alpha=0.0):
    model.train(train)
    total_loss = total_samples = total_top1 = total_top5 = 0

    with torch.set_grad_enabled(train):
        progress = tqdm(dataloader, desc="Train" if train else "Eval", leave=False)
        for features, targets, lengths in progress:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            use_mixup = train and mixup_alpha > 0.0
            if use_mixup:
                features, targets_a, targets_b, lam, lengths = mixup_batch(features, targets, lengths, mixup_alpha)
                logits = model(features, lengths)
                loss = lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)
            else:
                logits = model(features, lengths)
                loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            bs = targets.shape[0]
            # Accuracy always measured against the primary (un-mixed) targets
            primary_targets = targets_a if use_mixup else targets
            top1, top5 = topk_correct(logits, primary_targets)
            total_loss += loss.item() * bs
            total_samples += bs
            total_top1 += top1
            total_top5 += top5

            progress.set_postfix(
                loss=total_loss / total_samples,
                top1=total_top1 / total_samples,
            )

    return {
        "loss": total_loss / total_samples,
        "top1": total_top1 / total_samples,
        "top5": total_top5 / total_samples,
    }


def build_weighted_sampler(rows):
    class_counts = Counter(row["target"] for row in rows)
    weights = [1.0 / class_counts[row["target"]] for row in rows]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def save_checkpoint(path, model, optimizer, epoch, metrics, label_to_id, id_to_label, args, input_size):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "input_size": input_size,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }, path)


def append_experiment_log(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def print_split_summary(split_rows, num_classes):
    print(f"Classes: {num_classes}  |  Feature dim per frame: {INPUT_SIZE}")
    for split, rows in split_rows.items():
        counts = Counter(row["label"] for row in rows)
        if counts:
            print(f"  {split}: {len(rows)} samples, {len(counts)} classes, "
                  f"min/class={min(counts.values())}, max/class={max(counts.values())}")


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train a Transformer on engineered WLASL landmark features.")
    p.add_argument("--metadata", type=Path, default=METADATA_PATH)
    p.add_argument("--class-distribution", type=Path, default=CLASS_DISTRIBUTION_PATH)
    p.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    p.add_argument("--experiment-log", type=Path, default=EXPERIMENT_LOG_PATH)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    # Transformer hyperparameters
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-feedforward", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    # Optimizer
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    # Training schedule
    p.add_argument("--early-stopping-patience", type=int, default=12)
    p.add_argument("--min-delta", type=float, default=0.0)
    # Augmentation
    p.add_argument("--augment", action="store_true")
    p.add_argument("--flip-prob", type=float, default=0.5, help="Probability of horizontal flip per sample.")
    p.add_argument("--noise-std", type=float, default=0.005)
    p.add_argument("--frame-mask-prob", type=float, default=0.05)
    p.add_argument("--temporal-shift", type=int, default=3)
    p.add_argument("--resample-min", type=float, default=0.5)
    p.add_argument("--resample-max", type=float, default=1.5)
    p.add_argument("--cutout-prob", type=float, default=0.5)
    p.add_argument("--cutout-max-len", type=int, default=8)
    # MixUp
    p.add_argument("--mixup-alpha", type=float, default=0.0,
                   help="MixUp Beta distribution alpha. 0 disables MixUp. Try 0.2–0.4.")
    # LR schedule
    p.add_argument("--cosine-lr", action="store_true", help="Use cosine annealing instead of ReduceLROnPlateau.")
    p.add_argument("--eta-min", type=float, default=1e-6)
    # Misc
    p.add_argument("--weighted-sampler", action="store_true")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--no-angles", action="store_true", help="Exclude joint angles from features (INPUT_SIZE=726).")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples-per-split", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")

    label_to_id, id_to_label = select_labels(args.class_distribution, args.num_classes)
    split_rows = load_split_rows(args.metadata, label_to_id, args.max_samples_per_split)
    print_split_summary(split_rows, len(label_to_id))

    if not split_rows["train"] or not split_rows["val"]:
        raise RuntimeError("Train and val splits must both contain samples.")

    train_sampler = build_weighted_sampler(split_rows["train"]) if args.weighted_sampler else None
    include_angles = not args.no_angles
    actual_input_size = INPUT_SIZE if include_angles else (INPUT_SIZE - ANGLE_DIM)

    train_loader = DataLoader(
        LandmarkDataset(
            split_rows["train"],
            normalize=not args.no_normalize,
            augment=args.augment,
            flip_prob=args.flip_prob,
            noise_std=args.noise_std,
            frame_mask_prob=args.frame_mask_prob,
            temporal_shift=args.temporal_shift,
            resample_rate=(args.resample_min, args.resample_max),
            cutout_prob=args.cutout_prob,
            cutout_max_len=args.cutout_max_len,
            include_angles=include_angles,
        ),
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        LandmarkDataset(split_rows["val"], normalize=not args.no_normalize,
                        include_angles=include_angles),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = LandmarkTransformer(
        input_size=actual_input_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        num_classes=len(label_to_id),
        dropout=args.dropout,
        dim_feedforward=args.dim_feedforward,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    if args.cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.eta_min
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4
        )

    run_name = args.run_name or f"wlasl{len(label_to_id)}_transformer"
    best_path = args.checkpoint_dir / f"{run_name}_best.pt"
    last_path = args.checkpoint_dir / f"{run_name}_last.pt"
    label_subset_path = args.checkpoint_dir / f"{run_name}_labels.json"

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with label_subset_path.open("w", encoding="utf-8") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, f, indent=2, ensure_ascii=False)

    best_top1 = -1.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_m = run_epoch(model, train_loader, criterion, optimizer, device, train=True, mixup_alpha=args.mixup_alpha)
        val_m = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        if args.cosine_lr:
            scheduler.step()
        else:
            scheduler.step(val_m["top1"])

        print(
            f"train loss={train_m['loss']:.4f} top1={train_m['top1']:.4f} top5={train_m['top5']:.4f} | "
            f"val loss={val_m['loss']:.4f} top1={val_m['top1']:.4f} top5={val_m['top5']:.4f}"
        )

        save_checkpoint(last_path, model, optimizer, epoch,
                        {"train": train_m, "val": val_m}, label_to_id, id_to_label, args, actual_input_size)

        is_best = val_m["top1"] > best_top1 + args.min_delta
        if is_best:
            best_top1 = val_m["top1"]
            no_improve = 0
            save_checkpoint(best_path, model, optimizer, epoch,
                            {"train": train_m, "val": val_m}, label_to_id, id_to_label, args, actual_input_size)
            print(f"Saved best checkpoint: {best_path}")
        else:
            no_improve += 1
            print(f"No val top1 improvement for {no_improve}/{args.early_stopping_patience} epochs")

        append_experiment_log(args.experiment_log, {
            "run_name": run_name,
            "epoch": epoch,
            "is_best": int(is_best),
            "num_classes": len(label_to_id),
            "train_loss": train_m["loss"],
            "train_top1": train_m["top1"],
            "train_top5": train_m["top5"],
            "val_loss": val_m["loss"],
            "val_top1": val_m["top1"],
            "val_top5": val_m["top5"],
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "augment": int(args.augment),
            "flip_prob": args.flip_prob if args.augment else 0.0,
            "mixup_alpha": args.mixup_alpha,
            "weighted_sampler": int(args.weighted_sampler),
        })

        if no_improve >= args.early_stopping_patience:
            print("Early stopping triggered.")
            break

    print(f"\nTraining finished. Best val top1: {best_top1:.4f}")
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
