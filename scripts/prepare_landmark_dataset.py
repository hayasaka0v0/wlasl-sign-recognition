import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


LANDMARK_ROOT = Path("landmarks/WLASL2000")
TARGET_SHAPE = (60, 258)
SPLITS = ("train", "val", "test")


def parse_args():
    parser = argparse.ArgumentParser(description="Validate extracted WLASL landmarks and build training metadata.")
    parser.add_argument(
        "--landmark-root",
        type=Path,
        default=LANDMARK_ROOT,
        help="Root folder containing train/val/test landmark folders.",
    )
    return parser.parse_args()


def collect_landmark_files(landmark_root):
    files = []

    for split in SPLITS:
        split_dir = landmark_root / split

        if not split_dir.exists():
            continue

        files.extend(sorted(split_dir.glob("*/*.npy")))

    return files


def read_landmark_info(path):
    try:
        landmarks = np.load(path)
    except Exception as error:
        return {
            "shape": "load_error",
            "valid": False,
            "finite": False,
            "nonzero": False,
            "error": str(error),
        }

    shape = landmarks.shape
    valid = shape == TARGET_SHAPE
    finite = bool(np.isfinite(landmarks).all())
    nonzero = bool(np.abs(landmarks).sum() > 0)

    return {
        "shape": shape,
        "valid": valid and finite and nonzero,
        "finite": finite,
        "nonzero": nonzero,
        "error": "",
    }


def build_label_map(files, landmark_root):
    train_labels = set()

    for path in files:
        split, label, _ = path.relative_to(landmark_root).parts

        if split == "train":
            train_labels.add(label)

    labels = sorted(train_labels)
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {str(index): label for label, index in label_to_id.items()}

    return {
        "num_classes": len(labels),
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
    }


def write_metadata(landmark_root, files, label_map):
    metadata_path = landmark_root / "metadata.csv"
    invalid_path = landmark_root / "invalid_landmarks.csv"
    label_to_id = label_map["label_to_id"]

    rows = []
    invalid_rows = []
    split_counts = Counter()
    class_counts = defaultdict(Counter)

    for path in tqdm(files, desc="Validating landmarks", unit="file"):
        split, label, filename = path.relative_to(landmark_root).parts
        video_id = Path(filename).stem
        info = read_landmark_info(path)
        label_id = label_to_id.get(label, -1)

        row = {
            "split": split,
            "label": label,
            "label_id": label_id,
            "video_id": video_id,
            "path": path.as_posix(),
            "num_frames": info["shape"][0] if isinstance(info["shape"], tuple) else "",
            "feature_dim": info["shape"][1] if isinstance(info["shape"], tuple) and len(info["shape"]) == 2 else "",
            "valid": int(info["valid"]),
            "finite": int(info["finite"]),
            "nonzero": int(info["nonzero"]),
            "error": info["error"],
        }

        rows.append(row)

        if info["valid"]:
            split_counts[split] += 1
            class_counts[label][split] += 1
        else:
            invalid_rows.append(row)

    fieldnames = [
        "split",
        "label",
        "label_id",
        "video_id",
        "path",
        "num_frames",
        "feature_dim",
        "valid",
        "finite",
        "nonzero",
        "error",
    ]

    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with invalid_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(invalid_rows)

    return metadata_path, invalid_path, split_counts, class_counts, len(rows), len(invalid_rows)


def write_label_map(landmark_root, label_map):
    label_map_path = landmark_root / "label_map.json"

    with label_map_path.open("w", encoding="utf-8") as file:
        json.dump(label_map, file, indent=2, ensure_ascii=False)

    return label_map_path


def write_class_distribution(landmark_root, label_map, class_counts):
    distribution_path = landmark_root / "class_distribution.csv"
    label_to_id = label_map["label_to_id"]

    rows = []

    for label, label_id in sorted(label_to_id.items(), key=lambda item: item[1]):
        train = class_counts[label]["train"]
        val = class_counts[label]["val"]
        test = class_counts[label]["test"]

        rows.append({
            "label": label,
            "label_id": label_id,
            "train": train,
            "val": val,
            "test": test,
            "total": train + val + test,
        })

    with distribution_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["label", "label_id", "train", "val", "test", "total"])
        writer.writeheader()
        writer.writerows(rows)

    return distribution_path


def write_summary(landmark_root, label_map, split_counts, total_files, invalid_files):
    summary_path = landmark_root / "summary.json"
    summary = {
        "landmark_root": landmark_root.as_posix(),
        "target_shape": list(TARGET_SHAPE),
        "total_files": total_files,
        "valid_files": total_files - invalid_files,
        "invalid_files": invalid_files,
        "num_classes": label_map["num_classes"],
        "split_counts": {split: split_counts[split] for split in SPLITS},
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    return summary_path, summary


def main():
    args = parse_args()
    landmark_root = args.landmark_root

    if not landmark_root.exists():
        raise FileNotFoundError(f"Landmark root does not exist: {landmark_root}")

    files = collect_landmark_files(landmark_root)

    if not files:
        raise RuntimeError(f"No .npy landmark files found in {landmark_root}")

    label_map = build_label_map(files, landmark_root)
    label_map_path = write_label_map(landmark_root, label_map)
    metadata_path, invalid_path, split_counts, class_counts, total_files, invalid_files = write_metadata(
        landmark_root,
        files,
        label_map,
    )
    distribution_path = write_class_distribution(landmark_root, label_map, class_counts)
    summary_path, summary = write_summary(landmark_root, label_map, split_counts, total_files, invalid_files)

    print(f"Wrote: {metadata_path}")
    print(f"Wrote: {label_map_path}")
    print(f"Wrote: {distribution_path}")
    print(f"Wrote: {invalid_path}")
    print(f"Wrote: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
