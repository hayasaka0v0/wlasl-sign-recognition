"""
Conv1D + Transformer hybrid based on the 1st place GISLR solution (hoyso48).

Architecture: 3× Conv1DBlock → 1× TransformerBlock → 3× Conv1DBlock → 1× TransformerBlock
Key differences vs train_transformer.py:
  - Depthwise separable Conv1D with causal padding (kernel=17) as local tokeniser
  - Stochastic depth (drop path) p=0.2 on every block residual
  - Heavy classifier dropout after global average pooling (default 0.8)
  - Lag-2 acceleration features in addition to lag-1 velocity (+153 dims → 909 total)
  - Random resample augmentation (0.5×–1.5× time stretch)
  - Random landmark cutout augmentation
  - Cosine LR decay (no warmup) instead of ReduceLROnPlateau
  - Adversarial Weight Perturbation (AWP) activated after a configurable epoch
  - Optional RAdam + Lookahead optimizer (install: uv add torch-optimizer)
"""
import argparse
import csv
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

try:
    import torch_optimizer as topt
    _HAS_TORCH_OPTIMIZER = True
except ImportError:
    _HAS_TORCH_OPTIMIZER = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LANDMARK_ROOT = Path("landmarks/WLASL2000_padded")
METADATA_PATH = LANDMARK_ROOT / "metadata.csv"
CLASS_DISTRIBUTION_PATH = LANDMARK_ROOT / "class_distribution.csv"
CHECKPOINT_DIR = Path("checkpoints")
EXPERIMENT_LOG_PATH = CHECKPOINT_DIR / "experiments_conv1d.csv"

MAX_SEQ_LEN = 60

POSE_IDX = np.array([0, 11, 12, 13, 14, 15, 16, 23, 24])

_HAND_PAIRS = np.array(list(combinations(range(21), 2)))
PAIR_I = _HAND_PAIRS[:, 0]
PAIR_J = _HAND_PAIRS[:, 1]
N_PAIRS = len(_HAND_PAIRS)  # 210

POSE_FLIP_PAIRS = [(11, 12), (13, 14), (15, 16), (23, 24)]
COORDINATE_INDICES = np.array([i for i in range(258) if not (i < 132 and i % 4 == 3)])

_TRIPLETS = np.array([
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
])
TRIPLET_A = _TRIPLETS[:, 0]
TRIPLET_B = _TRIPLETS[:, 1]
TRIPLET_C = _TRIPLETS[:, 2]

COORD_DIM = len(POSE_IDX) * 3 + 21 * 3 + 21 * 3  # 153
DIST_DIM = N_PAIRS * 2                              # 420
ANGLE_DIM = 15 * 2                                  # 30
MOTION_DIM = COORD_DIM * 2                          # 306  (lag-1 + lag-2)
INPUT_SIZE = COORD_DIM + DIST_DIM + ANGLE_DIM + MOTION_DIM  # 909


# ---------------------------------------------------------------------------
# Data utilities  (identical to train_transformer.py)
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
# Preprocessing  (identical to train_transformer.py)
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
    flipped[:, 132:195] = right
    flipped[:, 195:258] = left
    return flipped


def compute_joint_angles(hand):
    vec_a = hand[:, TRIPLET_A] - hand[:, TRIPLET_B]
    vec_c = hand[:, TRIPLET_C] - hand[:, TRIPLET_B]
    norm_a = np.linalg.norm(vec_a, axis=2)
    norm_c = np.linalg.norm(vec_c, axis=2)
    valid = (norm_a > 1e-6) & (norm_c > 1e-6)
    dot = (vec_a * vec_c).sum(axis=2)
    cos_angle = np.where(valid, dot / np.maximum(norm_a * norm_c, 1e-8), 0.0)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.where(valid, np.arccos(cos_angle), 0.0).astype(np.float32)


def extract_features(landmarks, include_angles=True):
    """
    landmarks: (T, 258) normalized float32
    Returns:   (T, 909) with angles, (T, 879) without.

    Layout: coords(153) | left_dists(210) | right_dists(210) | [angles(30)] | motion1(153) | motion2(153)
    motion1 = lag-1 velocity, motion2 = lag-2 acceleration (both from 1st-place solution).
    """
    T = landmarks.shape[0]
    pose = landmarks[:, :132].reshape(T, 33, 4)
    left_hand = landmarks[:, 132:195].reshape(T, 21, 3)
    right_hand = landmarks[:, 195:258].reshape(T, 21, 3)

    pose_sel = pose[:, POSE_IDX, :3]
    coords = np.concatenate([
        pose_sel.reshape(T, -1),
        left_hand.reshape(T, -1),
        right_hand.reshape(T, -1),
    ], axis=1)  # (T, 153)

    left_diff = left_hand[:, PAIR_I] - left_hand[:, PAIR_J]
    right_diff = right_hand[:, PAIR_I] - right_hand[:, PAIR_J]
    left_dists = np.linalg.norm(left_diff, axis=2)
    right_dists = np.linalg.norm(right_diff, axis=2)

    motion1 = np.zeros_like(coords)
    motion1[1:] = coords[1:] - coords[:-1]

    motion2 = np.zeros_like(coords)
    motion2[2:] = coords[2:] - coords[:-2]

    if include_angles:
        left_angles = compute_joint_angles(left_hand)
        right_angles = compute_joint_angles(right_hand)
        return np.concatenate(
            [coords, left_dists, right_dists, left_angles, right_angles, motion1, motion2],
            axis=1,
        ).astype(np.float32)

    return np.concatenate(
        [coords, left_dists, right_dists, motion1, motion2],
        axis=1,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------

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
    def __init__(self, rows, normalize=True, augment=False,
                 flip_prob=0.5, resample_rate=(0.5, 1.5),
                 cutout_prob=0.5, cutout_max_len=8,
                 noise_std=0.005, frame_mask_prob=0.0,
                 include_angles=True):
        self.rows = rows
        self.normalize = normalize
        self.augment = augment
        self.flip_prob = flip_prob
        self.resample_rate = resample_rate
        self.cutout_prob = cutout_prob
        self.cutout_max_len = cutout_max_len
        self.noise_std = noise_std
        self.frame_mask_prob = frame_mask_prob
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
# Model building blocks
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Stochastic depth: drop the entire residual branch with probability drop_prob."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        noise = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * noise


class Conv1DBlock(nn.Module):
    """
    Depthwise separable Conv1D with causal padding.
    Conv1d(groups=d) extracts local patterns per channel; 1×1 conv mixes channels.
    Causal padding ensures frame i only sees frames 0..i (no future leakage).
    """
    def __init__(self, d_model: int, kernel_size: int = 17, drop_path: float = 0.0):
        super().__init__()
        self.causal_pad = kernel_size - 1
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model)
        self.pw_conv = nn.Conv1d(d_model, d_model, 1)
        self.norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        residual = x
        h = x.transpose(1, 2)                        # (B, d_model, T)
        h = F.pad(h, (self.causal_pad, 0))           # left-pad for causal conv
        h = self.act(self.norm(self.pw_conv(self.dw_conv(h))))
        h = h.transpose(1, 2)                        # (B, T, d_model)
        return residual + self.drop_path(h)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with drop path on both attention and FFN sub-layers."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int,
                 dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, pad_mask=None) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=pad_mask)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class Conv1DTransformer(nn.Module):
    """
    (3 Conv1D + 1 Transformer) × 2 hybrid from the 1st place GISLR solution.
    The Conv stack acts as a trainable local tokeniser before global attention.
    """
    def __init__(self, input_size: int, d_model: int, nhead: int, dim_feedforward: int,
                 num_classes: int, kernel_size: int = 17, dropout: float = 0.1,
                 drop_path: float = 0.2, clf_dropout: float = 0.8,
                 max_seq_len: int = MAX_SEQ_LEN):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        self.stage1_conv = nn.ModuleList([
            Conv1DBlock(d_model, kernel_size, drop_path) for _ in range(3)
        ])
        self.stage1_attn = TransformerBlock(d_model, nhead, dim_feedforward, dropout, drop_path)

        self.stage2_conv = nn.ModuleList([
            Conv1DBlock(d_model, kernel_size, drop_path) for _ in range(3)
        ])
        self.stage2_attn = TransformerBlock(d_model, nhead, dim_feedforward, dropout, drop_path)

        self.classifier = nn.Sequential(
            nn.Dropout(clf_dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features: torch.Tensor, lengths) -> torch.Tensor:
        B, T, _ = features.shape
        lengths_dev = lengths.to(features.device)

        x = self.input_proj(features)
        positions = torch.arange(T, device=features.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)

        pad_mask = torch.arange(T, device=features.device).unsqueeze(0) >= lengths_dev.unsqueeze(1)

        for block in self.stage1_conv:
            x = block(x)
        x = self.stage1_attn(x, pad_mask)

        for block in self.stage2_conv:
            x = block(x)
        x = self.stage2_attn(x, pad_mask)

        valid = (~pad_mask).float().unsqueeze(2)
        x = (x * valid).sum(1) / valid.sum(1).clamp(min=1.0)

        return self.classifier(x)


# ---------------------------------------------------------------------------
# AWP (Adversarial Weight Perturbation)
# ---------------------------------------------------------------------------

class AWP:
    """
    Perturbs model weights in the gradient direction, runs a second forward-backward
    on the perturbed weights, then restores originals before stepping the optimizer.
    Activated after awp_start_epoch (1st place: epoch 15, lambda=0.2).
    """
    def __init__(self, model: nn.Module, adv_lr: float = 0.001, adv_eps: float = 0.001):
        self.model = model
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self._backup: dict = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self._backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm > 1e-8:
                    param.data.add_(self.adv_lr * param.grad / norm)
                    param.data.clamp_(
                        self._backup[name] - self.adv_eps,
                        self._backup[name] + self.adv_eps,
                    )

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self._backup:
                param.data = self._backup[name]
        self._backup.clear()


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def topk_correct(logits, targets, topk=(1, 5)):
    max_k = min(max(topk), logits.shape[1])
    predictions = logits.topk(max_k, dim=1).indices
    correct = predictions.eq(targets.unsqueeze(1))
    return [correct[:, :min(k, logits.shape[1])].any(dim=1).sum().item() for k in topk]


def run_epoch(model, dataloader, criterion, optimizer, device, train, awp=None):
    model.train(train)
    total_loss = total_samples = total_top1 = total_top5 = 0

    with torch.set_grad_enabled(train):
        progress = tqdm(dataloader, desc="Train" if train else "Eval", leave=False)
        for features, targets, lengths in progress:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(features, lengths)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if awp is not None:
                    awp.attack()
                    adv_loss = criterion(model(features, lengths), targets)
                    optimizer.zero_grad(set_to_none=True)
                    adv_loss.backward()
                    awp.restore()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

            bs = targets.shape[0]
            top1, top5 = topk_correct(logits, targets)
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


def build_optimizer(model, args):
    if args.optimizer == "radam_lookahead":
        if _HAS_TORCH_OPTIMIZER:
            base = topt.RAdam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            return topt.Lookahead(base, k=5, alpha=0.5)
        print("Warning: torch-optimizer not installed (uv add torch-optimizer). Falling back to AdamW.")
    return torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)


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
        "model_type": "conv1d_transformer",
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


def print_split_summary(split_rows, num_classes, feature_dim):
    print(f"Classes: {num_classes}  |  Feature dim per frame: {feature_dim}")
    for split, rows in split_rows.items():
        counts = Counter(row["label"] for row in rows)
        if counts:
            print(f"  {split}: {len(rows)} samples, {len(counts)} classes, "
                  f"min/class={min(counts.values())}, max/class={max(counts.values())}")


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Conv1D+Transformer hybrid (1st-place GISLR approach) on WLASL.")
    p.add_argument("--metadata", type=Path, default=METADATA_PATH)
    p.add_argument("--class-distribution", type=Path, default=CLASS_DISTRIBUTION_PATH)
    p.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    p.add_argument("--experiment-log", type=Path, default=EXPERIMENT_LOG_PATH)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    # Model
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--dim-feedforward", type=int, default=384)
    p.add_argument("--kernel-size", type=int, default=17)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.2)
    p.add_argument("--clf-dropout", type=float, default=0.8,
                   help="Dropout immediately after global average pooling (1st-place used 0.8).")
    # Optimizer
    p.add_argument("--optimizer", choices=["adamw", "radam_lookahead"], default="radam_lookahead",
                   help="radam_lookahead requires: uv add torch-optimizer")
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    # LR schedule
    p.add_argument("--eta-min", type=float, default=1e-6,
                   help="Minimum LR for cosine annealing.")
    # Early stopping
    p.add_argument("--early-stopping-patience", type=int, default=30)
    p.add_argument("--min-delta", type=float, default=0.0)
    # AWP
    p.add_argument("--awp-start-epoch", type=int, default=15)
    p.add_argument("--awp-lr", type=float, default=0.001)
    p.add_argument("--awp-eps", type=float, default=0.001)
    p.add_argument("--no-awp", action="store_true", help="Disable AWP.")
    # Augmentation
    p.add_argument("--augment", action="store_true")
    p.add_argument("--flip-prob", type=float, default=0.5)
    p.add_argument("--resample-min", type=float, default=0.5)
    p.add_argument("--resample-max", type=float, default=1.5)
    p.add_argument("--cutout-prob", type=float, default=0.5)
    p.add_argument("--cutout-max-len", type=int, default=8)
    p.add_argument("--noise-std", type=float, default=0.005)
    p.add_argument("--frame-mask-prob", type=float, default=0.05)
    # Misc
    p.add_argument("--weighted-sampler", action="store_true")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--no-angles", action="store_true",
                   help="Exclude joint angles (INPUT_SIZE → 879). Note: 1st place found angles unhelpful.")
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

    include_angles = not args.no_angles
    actual_input_size = INPUT_SIZE if include_angles else (INPUT_SIZE - ANGLE_DIM)
    print_split_summary(split_rows, len(label_to_id), actual_input_size)

    if not split_rows["train"] or not split_rows["val"]:
        raise RuntimeError("Train and val splits must both contain samples.")

    train_sampler = build_weighted_sampler(split_rows["train"]) if args.weighted_sampler else None

    train_loader = DataLoader(
        LandmarkDataset(
            split_rows["train"],
            normalize=not args.no_normalize,
            augment=args.augment,
            flip_prob=args.flip_prob,
            resample_rate=(args.resample_min, args.resample_max),
            cutout_prob=args.cutout_prob,
            cutout_max_len=args.cutout_max_len,
            noise_std=args.noise_std,
            frame_mask_prob=args.frame_mask_prob,
            include_angles=include_angles,
        ),
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        LandmarkDataset(
            split_rows["val"],
            normalize=not args.no_normalize,
            include_angles=include_angles,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = Conv1DTransformer(
        input_size=actual_input_size,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        num_classes=len(label_to_id),
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        drop_path=args.drop_path,
        clf_dropout=args.clf_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.eta_min
    )

    awp = None if args.no_awp else AWP(model, adv_lr=args.awp_lr, adv_eps=args.awp_eps)

    run_name = args.run_name or f"wlasl{len(label_to_id)}_conv1d"
    best_path = args.checkpoint_dir / f"{run_name}_best.pt"
    last_path = args.checkpoint_dir / f"{run_name}_last.pt"
    label_subset_path = args.checkpoint_dir / f"{run_name}_labels.json"

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with label_subset_path.open("w", encoding="utf-8") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, f, indent=2, ensure_ascii=False)

    best_top1 = -1.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        active_awp = awp if (awp is not None and epoch >= args.awp_start_epoch) else None
        if active_awp is not None and epoch == args.awp_start_epoch:
            print(f"AWP activated at epoch {epoch}.")

        print(f"\nEpoch {epoch}/{args.epochs}  lr={scheduler.get_last_lr()[0]:.2e}")
        train_m = run_epoch(model, train_loader, criterion, optimizer, device, train=True, awp=active_awp)
        val_m = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()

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
            "dim_feedforward": args.dim_feedforward,
            "kernel_size": args.kernel_size,
            "dropout": args.dropout,
            "drop_path": args.drop_path,
            "clf_dropout": args.clf_dropout,
            "optimizer": args.optimizer,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "awp_active": int(active_awp is not None),
            "augment": int(args.augment),
            "flip_prob": args.flip_prob if args.augment else 0.0,
            "weighted_sampler": int(args.weighted_sampler),
        })

        if no_improve >= args.early_stopping_patience:
            print("Early stopping triggered.")
            break

    print(f"\nTraining finished. Best val top1: {best_top1:.4f}")
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
