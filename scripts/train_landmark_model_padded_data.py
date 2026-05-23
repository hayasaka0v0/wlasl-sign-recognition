import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


LANDMARK_ROOT = Path("landmarks/WLASL2000_padded")
METADATA_PATH = LANDMARK_ROOT / "metadata.csv"
CLASS_DISTRIBUTION_PATH = LANDMARK_ROOT / "class_distribution.csv"
CHECKPOINT_DIR = Path("checkpoints")
EXPERIMENT_LOG_PATH = CHECKPOINT_DIR / "experiments.csv"
INPUT_SHAPE = (60, 258)
COORDINATE_INDICES = np.array([
    index for index in range(INPUT_SHAPE[1])
    if not (index < 132 and index % 4 == 3)
])


def parse_args():
    parser = argparse.ArgumentParser(description="Train a PyTorch GRU baseline on extracted WLASL landmarks.")
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--class-distribution", type=Path, default=CLASS_DISTRIBUTION_PATH)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--experiment-log", type=Path, default=EXPERIMENT_LOG_PATH)
    parser.add_argument("--num-classes", type=int, default=100, help="Use top-N classes by train count. Use 0 for all classes.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--no-normalize", action="store_true", help="Disable shoulder-centered coordinate normalization.")
    parser.add_argument("--augment", action="store_true", help="Enable training-time landmark augmentation.")
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--frame-mask-prob", type=float, default=0.05)
    parser.add_argument("--temporal-shift", type=int, default=3)
    parser.add_argument("--weighted-sampler", action="store_true", help="Sample classes inversely proportional to class frequency.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-split", type=int, default=None, help="Debug option for quick smoke tests.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training even if CUDA is available.")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_labels(class_distribution_path, num_classes):
    rows = read_csv(class_distribution_path)
    rows = [row for row in rows if int(row["train"]) > 0]
    rows.sort(key=lambda row: (-int(row["train"]), row["label"]))

    if num_classes > 0:
        rows = rows[:num_classes]

    labels = sorted(row["label"] for row in rows)
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {str(index): label for label, index in label_to_id.items()}

    return label_to_id, id_to_label


def load_split_rows(metadata_path, label_to_id, max_samples_per_split=None):
    selected_labels = set(label_to_id)
    split_rows = {"train": [], "val": [], "test": []}

    for row in read_csv(metadata_path):
        if row["valid"] != "1":
            continue

        if row["label"] not in selected_labels:
            continue

        split = row["split"]

        if split not in split_rows:
            continue

        item = {
            "path": row["path"],
            "label": row["label"],
            "target": label_to_id[row["label"]],
            "video_id": row["video_id"],
        }
        split_rows[split].append(item)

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
        coords[:] = np.where(
            present,
            (coords - centers[:, None, :]) / scales[:, None, None],
            0.0,
        )

    return normalized.astype(np.float32)


def temporal_shift_sequence(landmarks, max_shift):
    if max_shift <= 0:
        return landmarks

    shift = random.randint(-max_shift, max_shift)

    if shift == 0:
        return landmarks

    if shift > 0:
        padding = np.repeat(landmarks[:1], shift, axis=0)
        return np.concatenate([padding, landmarks[:-shift]], axis=0)

    shift = abs(shift)
    padding = np.repeat(landmarks[-1:], shift, axis=0)
    return np.concatenate([landmarks[shift:], padding], axis=0)


def augment_landmarks(landmarks, noise_std, frame_mask_prob, temporal_shift):
    augmented = temporal_shift_sequence(landmarks.copy(), temporal_shift)

    if noise_std > 0:
        noise = np.random.normal(0.0, noise_std, size=(augmented.shape[0], len(COORDINATE_INDICES)))
        augmented[:, COORDINATE_INDICES] += noise.astype(np.float32)

    if frame_mask_prob > 0:
        frame_mask = np.random.random(augmented.shape[0]) < frame_mask_prob

        for frame_index in np.where(frame_mask)[0]:
            replacement_index = max(0, frame_index - 1)
            augmented[frame_index] = augmented[replacement_index]

    return augmented.astype(np.float32)


class LandmarkDataset(Dataset):
    def __init__(self, rows, normalize=True, augment=False, noise_std=0.0, frame_mask_prob=0.0, temporal_shift=0):
        self.rows = rows
        self.normalize = normalize
        self.augment = augment
        self.noise_std = noise_std
        self.frame_mask_prob = frame_mask_prob
        self.temporal_shift = temporal_shift

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        landmarks = np.load(row["path"]).astype(np.float32)

        if landmarks.shape != INPUT_SHAPE:
            raise ValueError(f"Expected {INPUT_SHAPE}, got {landmarks.shape}: {row['path']}")

        if self.normalize:
            landmarks = normalize_landmark_coordinates(landmarks)

        if self.augment:
            landmarks = augment_landmarks(
                landmarks,
                noise_std=self.noise_std,
                frame_mask_prob=self.frame_mask_prob,
                temporal_shift=self.temporal_shift,
            )

        is_nonzero = (np.abs(landmarks).sum(axis=1) > 0)
        nonzero_indices = np.where(is_nonzero)[0]
        if len(nonzero_indices) > 0:
            true_length = nonzero_indices[-1] + 1
        else:
            true_length = 1

        return torch.from_numpy(landmarks), torch.tensor(row["target"], dtype=torch.long), true_length


class LandmarkGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
        super().__init__()
        # self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, landmarks, lengths):
        # landmarks = self.input_norm(landmarks)
        packed = nn.utils.rnn.pack_padded_sequence(
            landmarks, 
            lengths.cpu(), 
            batch_first=True, 
            enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        last_layer_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(last_layer_hidden)


def topk_correct(logits, targets, topk=(1, 5)):
    max_k = min(max(topk), logits.shape[1])
    predictions = logits.topk(max_k, dim=1).indices
    correct = predictions.eq(targets.unsqueeze(1))

    results = []
    for k in topk:
        k = min(k, logits.shape[1])
        results.append(correct[:, :k].any(dim=1).sum().item())

    return results


def run_epoch(model, dataloader, criterion, optimizer, device, train):
    model.train(train)
    total_loss = 0.0
    total_samples = 0
    total_top1 = 0
    total_top5 = 0

    desc = "Train" if train else "Eval"

    with torch.set_grad_enabled(train):
        progress = tqdm(dataloader, desc=desc, unit="batch", leave=False)

        for landmarks, targets, lengths in progress:
            landmarks = landmarks.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(landmarks, lengths)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = targets.shape[0]
            top1, top5 = topk_correct(logits, targets)

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            total_top1 += top1
            total_top5 += top5

            progress.set_postfix(
                loss=total_loss / total_samples,
                top1=total_top1 / total_samples,
                top5=total_top5 / total_samples,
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


def serialize_args(args):
    serialized = {}

    for key, value in vars(args).items():
        if isinstance(value, Path):
            serialized[key] = value.as_posix()
        else:
            serialized[key] = value

    return serialized


def save_checkpoint(path, model, optimizer, epoch, metrics, label_to_id, id_to_label, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
            "label_to_id": label_to_id,
            "id_to_label": id_to_label,
            "input_shape": INPUT_SHAPE,
            "args": serialize_args(args),
        },
        path,
    )


def append_experiment_log(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "epoch",
        "is_best",
        "num_classes",
        "train_loss",
        "train_top1",
        "train_top5",
        "val_loss",
        "val_top1",
        "val_top5",
        "hidden_size",
        "num_layers",
        "dropout",
        "learning_rate",
        "weight_decay",
        "augment",
        "weighted_sampler",
        "normalize",
        "checkpoint",
    ]
    write_header = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def print_split_summary(split_rows, num_classes):
    print(f"Classes: {num_classes}")

    for split, rows in split_rows.items():
        counts = Counter(row["label"] for row in rows)
        min_count = min(counts.values()) if counts else 0
        max_count = max(counts.values()) if counts else 0
        print(f"{split}: {len(rows)} samples, {len(counts)} classes, min/class={min_count}, max/class={max_count}")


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

    train_loader = DataLoader(
        LandmarkDataset(
            split_rows["train"],
            normalize=not args.no_normalize,
            augment=args.augment,
            noise_std=args.noise_std,
            frame_mask_prob=args.frame_mask_prob,
            temporal_shift=args.temporal_shift,
        ),
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        LandmarkDataset(split_rows["val"], normalize=not args.no_normalize),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = LandmarkGRU(
        input_size=INPUT_SHAPE[1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=len(label_to_id),
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    run_name = args.run_name or f"wlasl{len(label_to_id)}_bigru"
    best_path = args.checkpoint_dir / f"{run_name}_best.pt"
    last_path = args.checkpoint_dir / f"{run_name}_last.pt"
    label_subset_path = args.checkpoint_dir / f"{run_name}_labels.json"

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with label_subset_path.open("w", encoding="utf-8") as file:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, file, indent=2, ensure_ascii=False)

    best_top1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_metrics["top1"])

        metrics = {
            "train": train_metrics,
            "val": val_metrics,
        }

        print(
            f"train loss={train_metrics['loss']:.4f} top1={train_metrics['top1']:.4f} top5={train_metrics['top5']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} top1={val_metrics['top1']:.4f} top5={val_metrics['top5']:.4f}"
        )

        save_checkpoint(last_path, model, optimizer, epoch, metrics, label_to_id, id_to_label, args)

        is_best = val_metrics["top1"] > best_top1 + args.min_delta

        if is_best:
            best_top1 = val_metrics["top1"]
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, optimizer, epoch, metrics, label_to_id, id_to_label, args)
            print(f"Saved best checkpoint: {best_path}")
        else:
            epochs_without_improvement += 1
            print(
                f"No val top1 improvement for {epochs_without_improvement}/"
                f"{args.early_stopping_patience} epochs"
            )

        append_experiment_log(
            args.experiment_log,
            {
                "run_name": run_name,
                "epoch": epoch,
                "is_best": int(is_best),
                "num_classes": len(label_to_id),
                "train_loss": train_metrics["loss"],
                "train_top1": train_metrics["top1"],
                "train_top5": train_metrics["top5"],
                "val_loss": val_metrics["loss"],
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
                "hidden_size": args.hidden_size,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "augment": int(args.augment),
                "weighted_sampler": int(args.weighted_sampler),
                "normalize": int(not args.no_normalize),
                "checkpoint": best_path.as_posix() if is_best else last_path.as_posix(),
            },
        )

        if epochs_without_improvement >= args.early_stopping_patience:
            print("Early stopping triggered")
            break

    print(f"Training finished. Best val top1: {best_top1:.4f}")
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
