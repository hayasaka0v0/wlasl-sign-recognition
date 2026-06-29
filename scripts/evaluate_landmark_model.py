import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_landmark_model import (
    INPUT_SHAPE,
    METADATA_PATH,
    LandmarkGRU,
    normalize_landmark_coordinates,
    topk_correct,
)


REPORT_DIR = Path("reports")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained WLASL landmark checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--splits", type=str, default="val,test", help="Comma-separated splits to evaluate.")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--normalize", action="store_true", default=None, help="Force landmark normalization on.")
    parser.add_argument("--no-normalize", action="store_false", dest="normalize", help="Force landmark normalization off.")
    return parser.parse_args()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def checkpoint_normalize_default(checkpoint):
    args = checkpoint.get("args", {})

    if "no_normalize" in args:
        return not args["no_normalize"]

    # Older checkpoints were trained before coordinate normalization existed.
    return False


def get_model_args(checkpoint):
    args = checkpoint.get("args", {})
    model_state = checkpoint["model_state"]
    classifier_weight = model_state["classifier.2.weight"]
    num_classes = classifier_weight.shape[0]
    hidden_size = classifier_weight.shape[1] // 2

    return {
        "hidden_size": int(args.get("hidden_size", hidden_size)),
        "num_layers": int(args.get("num_layers", 1)),
        "dropout": float(args.get("dropout", 0.0)),
        "num_classes": int(num_classes),
    }


def load_rows(metadata_path, label_to_id, split):
    rows = []

    for row in read_csv(metadata_path):
        if row["valid"] != "1":
            continue

        if row["split"] != split:
            continue

        if row["label"] not in label_to_id:
            continue

        rows.append({
            "path": row["path"],
            "label": row["label"],
            "target": label_to_id[row["label"]],
            "video_id": row["video_id"],
            "split": split,
        })

    return rows


class EvalLandmarkDataset(Dataset):
    def __init__(self, rows, normalize):
        self.rows = rows
        self.normalize = normalize

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        landmarks = np.load(row["path"]).astype(np.float32)

        if landmarks.shape != INPUT_SHAPE:
            raise ValueError(f"Expected {INPUT_SHAPE}, got {landmarks.shape}: {row['path']}")

        if self.normalize:
            landmarks = normalize_landmark_coordinates(landmarks)

        is_nonzero = (np.abs(landmarks).sum(axis=1) > 0)
        nonzero_indices = np.where(is_nonzero)[0]
        true_length = int(nonzero_indices[-1] + 1) if len(nonzero_indices) > 0 else 1

        return torch.from_numpy(landmarks), torch.tensor(row["target"], dtype=torch.long), true_length, index


def evaluate_split(model, rows, normalize, batch_size, num_workers, device):
    dataloader = DataLoader(
        EvalLandmarkDataset(rows, normalize=normalize),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    total_samples = 0
    total_top1 = 0
    total_top5 = 0
    predictions = []

    with torch.no_grad():
        for landmarks, targets, lengths, indices in tqdm(dataloader, desc="Evaluating", unit="batch", leave=False):
            landmarks = landmarks.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(landmarks, lengths)
            loss = criterion(logits, targets)
            probabilities = torch.softmax(logits, dim=1)
            max_k = min(5, logits.shape[1])
            top_probs, top_indices = probabilities.topk(max_k, dim=1)
            top1, top5 = topk_correct(logits, targets)
            batch_size_actual = targets.shape[0]

            total_loss += loss.item() * batch_size_actual
            total_samples += batch_size_actual
            total_top1 += top1
            total_top5 += top5

            for batch_index, dataset_index in enumerate(indices.tolist()):
                predictions.append({
                    "row": rows[dataset_index],
                    "target": int(targets[batch_index].item()),
                    "top_indices": top_indices[batch_index].cpu().tolist(),
                    "top_probs": top_probs[batch_index].cpu().tolist(),
                })

    return {
        "loss": total_loss / total_samples,
        "top1": total_top1 / total_samples,
        "top5": total_top5 / total_samples,
        "samples": total_samples,
        "predictions": predictions,
    }


def compute_macro_f1(confusion):
    num_classes = confusion.shape[0]
    f1_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1_per_class[c] = 2 * tp / denom if denom > 0 else 0.0
    support = confusion.sum(axis=1)
    macro_f1 = f1_per_class.mean()
    weighted_f1 = (f1_per_class * support).sum() / support.sum() if support.sum() > 0 else 0.0
    return macro_f1, weighted_f1


def build_confusion_and_per_class(predictions, num_classes):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_class = {
        class_id: {"samples": 0, "top1": 0, "top5": 0}
        for class_id in range(num_classes)
    }

    for item in predictions:
        target = item["target"]
        pred = item["top_indices"][0]
        top5 = item["top_indices"]
        confusion[target, pred] += 1
        per_class[target]["samples"] += 1
        per_class[target]["top1"] += int(pred == target)
        per_class[target]["top5"] += int(target in top5)

    return confusion, per_class


def append_summary(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "checkpoint",
        "split",
        "samples",
        "loss",
        "top1",
        "top5",
        "macro_f1",
        "weighted_f1",
        "num_classes",
        "normalize",
    ]
    write_header = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def write_prediction_csv(path, predictions, id_to_label):
    fieldnames = [
        "split",
        "video_id",
        "label",
        "target_id",
        "pred_label",
        "pred_id",
        "pred_confidence",
        "correct_top1",
        "correct_top5",
        "top5_labels",
        "top5_ids",
        "top5_confidences",
        "path",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for item in predictions:
            row = item["row"]
            target = item["target"]
            top_indices = item["top_indices"]
            top_probs = item["top_probs"]
            top_labels = [id_to_label[str(index)] for index in top_indices]

            writer.writerow({
                "split": row["split"],
                "video_id": row["video_id"],
                "label": row["label"],
                "target_id": target,
                "pred_label": top_labels[0],
                "pred_id": top_indices[0],
                "pred_confidence": top_probs[0],
                "correct_top1": int(top_indices[0] == target),
                "correct_top5": int(target in top_indices),
                "top5_labels": "|".join(top_labels),
                "top5_ids": "|".join(str(index) for index in top_indices),
                "top5_confidences": "|".join(f"{prob:.6f}" for prob in top_probs),
                "path": row["path"],
            })


def write_per_class_csv(path, per_class, id_to_label):
    fieldnames = ["label", "label_id", "samples", "top1", "top5"]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for class_id in range(len(per_class)):
            stats = per_class[class_id]
            samples = stats["samples"]
            writer.writerow({
                "label": id_to_label[str(class_id)],
                "label_id": class_id,
                "samples": samples,
                "top1": stats["top1"] / samples if samples else 0.0,
                "top5": stats["top5"] / samples if samples else 0.0,
            })


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    checkpoint_args = get_model_args(checkpoint)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = checkpoint["id_to_label"]
    normalize = checkpoint_normalize_default(checkpoint) if args.normalize is None else args.normalize

    model = LandmarkGRU(
        input_size=INPUT_SHAPE[1],
        hidden_size=checkpoint_args["hidden_size"],
        num_layers=checkpoint_args["num_layers"],
        num_classes=checkpoint_args["num_classes"],
        dropout=checkpoint_args["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    stem = args.checkpoint.stem

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Classes: {len(label_to_id)}")
    print(f"Normalize landmarks: {normalize}")

    for split in splits:
        rows = load_rows(args.metadata, label_to_id, split)

        if not rows:
            print(f"Skipping {split}: no samples")
            continue

        result = evaluate_split(
            model,
            rows,
            normalize=normalize,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        confusion, per_class = build_confusion_and_per_class(result["predictions"], len(label_to_id))
        macro_f1, weighted_f1 = compute_macro_f1(confusion)

        prefix = args.output_dir / f"{stem}_{split}"
        np.save(prefix.with_name(prefix.name + "_confusion.npy"), confusion)
        write_prediction_csv(prefix.with_name(prefix.name + "_predictions.csv"), result["predictions"], id_to_label)
        write_per_class_csv(prefix.with_name(prefix.name + "_per_class.csv"), per_class, id_to_label)
        append_summary(
            args.output_dir / "evaluation_summary.csv",
            {
                "checkpoint": args.checkpoint.as_posix(),
                "split": split,
                "samples": result["samples"],
                "loss": result["loss"],
                "top1": result["top1"],
                "top5": result["top5"],
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "num_classes": len(label_to_id),
                "normalize": int(normalize),
            },
        )

        print(
            f"{split}: samples={result['samples']} "
            f"loss={result['loss']:.4f} top1={result['top1']:.4f} top5={result['top5']:.4f} "
            f"macro_f1={macro_f1:.4f} weighted_f1={weighted_f1:.4f}"
        )


if __name__ == "__main__":
    main()
