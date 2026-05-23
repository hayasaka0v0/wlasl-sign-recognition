import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_transformer import (
    INPUT_SIZE,
    METADATA_PATH,
    LandmarkTransformer,
    extract_features,
    normalize_landmark_coordinates,
    topk_correct,
)


REPORT_DIR = Path("reports")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained Transformer landmark checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--metadata", type=Path, default=METADATA_PATH)
    p.add_argument("--splits", type=str, default="val,test")
    p.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_rows(metadata_path, label_to_id, split):
    rows = []
    for row in read_csv(metadata_path):
        if row["valid"] != "1" or row["split"] != split or row["label"] not in label_to_id:
            continue
        rows.append({
            "path": row["path"],
            "label": row["label"],
            "target": label_to_id[row["label"]],
            "video_id": row["video_id"],
            "split": split,
        })
    return rows


class EvalDataset(Dataset):
    def __init__(self, rows, normalize, include_angles=True):
        self.rows = rows
        self.normalize = normalize
        self.include_angles = include_angles

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        landmarks = np.load(row["path"]).astype(np.float32)

        if self.normalize:
            landmarks = normalize_landmark_coordinates(landmarks)

        features = extract_features(landmarks, include_angles=self.include_angles)

        is_nonzero = np.abs(features).sum(axis=1) > 0
        nonzero_idx = np.where(is_nonzero)[0]
        true_length = int(nonzero_idx[-1] + 1) if len(nonzero_idx) > 0 else 1

        return torch.from_numpy(features), torch.tensor(row["target"], dtype=torch.long), true_length, index


def evaluate_split(model, rows, normalize, include_angles, batch_size, num_workers, device):
    loader = DataLoader(
        EvalDataset(rows, normalize=normalize, include_angles=include_angles),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = total_samples = total_top1 = total_top5 = 0
    predictions = []

    with torch.no_grad():
        for features, targets, lengths, indices in tqdm(loader, desc="Evaluating", leave=False):
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(features, lengths)
            loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            max_k = min(5, logits.shape[1])
            top_probs, top_indices = probs.topk(max_k, dim=1)
            top1, top5 = topk_correct(logits, targets)

            bs = targets.shape[0]
            total_loss += loss.item() * bs
            total_samples += bs
            total_top1 += top1
            total_top5 += top5

            for i, dataset_idx in enumerate(indices.tolist()):
                predictions.append({
                    "row": rows[dataset_idx],
                    "target": int(targets[i].item()),
                    "top_indices": top_indices[i].cpu().tolist(),
                    "top_probs": top_probs[i].cpu().tolist(),
                })

    return {
        "loss": total_loss / total_samples,
        "top1": total_top1 / total_samples,
        "top5": total_top5 / total_samples,
        "samples": total_samples,
        "predictions": predictions,
    }


def build_confusion_and_per_class(predictions, num_classes):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_class = {c: {"samples": 0, "top1": 0, "top5": 0} for c in range(num_classes)}

    for item in predictions:
        target = item["target"]
        pred = item["top_indices"][0]
        confusion[target, pred] += 1
        per_class[target]["samples"] += 1
        per_class[target]["top1"] += int(pred == target)
        per_class[target]["top5"] += int(target in item["top_indices"])

    return confusion, per_class


def write_prediction_csv(path, predictions, id_to_label):
    fieldnames = [
        "split", "video_id", "label", "target_id", "pred_label", "pred_id",
        "pred_confidence", "correct_top1", "correct_top5",
        "top5_labels", "top5_ids", "top5_confidences", "path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in predictions:
            row = item["row"]
            top_labels = [id_to_label[str(i)] for i in item["top_indices"]]
            writer.writerow({
                "split": row["split"],
                "video_id": row["video_id"],
                "label": row["label"],
                "target_id": item["target"],
                "pred_label": top_labels[0],
                "pred_id": item["top_indices"][0],
                "pred_confidence": item["top_probs"][0],
                "correct_top1": int(item["top_indices"][0] == item["target"]),
                "correct_top5": int(item["target"] in item["top_indices"]),
                "top5_labels": "|".join(top_labels),
                "top5_ids": "|".join(str(i) for i in item["top_indices"]),
                "top5_confidences": "|".join(f"{p:.6f}" for p in item["top_probs"]),
                "path": row["path"],
            })


def write_per_class_csv(path, per_class, id_to_label):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "label_id", "samples", "top1", "top5"])
        writer.writeheader()
        for class_id in range(len(per_class)):
            stats = per_class[class_id]
            n = stats["samples"]
            writer.writerow({
                "label": id_to_label[str(class_id)],
                "label_id": class_id,
                "samples": n,
                "top1": stats["top1"] / n if n else 0.0,
                "top5": stats["top5"] / n if n else 0.0,
            })


def append_summary(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["checkpoint", "split", "samples", "loss", "top1", "top5", "num_classes"]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def rebuild_model(checkpoint, device):
    args = checkpoint.get("args", {})
    classifier_weight = checkpoint["model_state"]["classifier.2.weight"]
    num_classes = classifier_weight.shape[0]
    input_size = int(checkpoint.get("input_size", INPUT_SIZE))

    model = LandmarkTransformer(
        input_size=input_size,
        d_model=int(args.get("d_model", 256)),
        nhead=int(args.get("nhead", 8)),
        num_layers=int(args.get("num_layers", 4)),
        num_classes=num_classes,
        dropout=float(args.get("dropout", 0.1)),
        dim_feedforward=int(args.get("dim_feedforward", 512)),
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    return model


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = checkpoint["id_to_label"]
    ckpt_args = checkpoint.get("args", {})
    normalize = not bool(ckpt_args.get("no_normalize", False))
    # Determine feature config from the stored input_size (726 = no angles, 756 = with angles)
    stored_input_size = int(checkpoint.get("input_size", INPUT_SIZE))
    include_angles = stored_input_size != 726

    model = rebuild_model(checkpoint, device)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.checkpoint.stem
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    print(f"Checkpoint : {args.checkpoint}")
    print(f"Device     : {device}")
    print(f"Classes    : {len(label_to_id)}")
    print(f"Input size : {stored_input_size} ({'with' if include_angles else 'without'} joint angles)")
    print(f"Normalize  : {normalize}")
    print(f"Splits     : {splits}")
    print()

    for split in splits:
        rows = load_rows(args.metadata, label_to_id, split)
        if not rows:
            print(f"  {split}: no samples found, skipping.")
            continue

        result = evaluate_split(model, rows, normalize=normalize,
                                include_angles=include_angles,
                                batch_size=args.batch_size,
                                num_workers=args.num_workers, device=device)
        confusion, per_class = build_confusion_and_per_class(result["predictions"], len(label_to_id))

        prefix = args.output_dir / f"{stem}_{split}"
        np.save(str(prefix) + "_confusion.npy", confusion)
        write_prediction_csv(Path(str(prefix) + "_predictions.csv"), result["predictions"], id_to_label)
        write_per_class_csv(Path(str(prefix) + "_per_class.csv"), per_class, id_to_label)
        append_summary(args.output_dir / "evaluation_summary.csv", {
            "checkpoint": args.checkpoint.as_posix(),
            "split": split,
            "samples": result["samples"],
            "loss": result["loss"],
            "top1": result["top1"],
            "top5": result["top5"],
            "num_classes": len(label_to_id),
        })

        print(
            f"  {split}: samples={result['samples']}  "
            f"loss={result['loss']:.4f}  top1={result['top1']:.4f}  top5={result['top5']:.4f}"
        )


if __name__ == "__main__":
    main()
