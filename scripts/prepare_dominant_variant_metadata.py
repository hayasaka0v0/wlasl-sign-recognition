import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


LANDMARK_ROOT = Path("landmarks/WLASL2000")
METADATA_PATH = LANDMARK_ROOT / "metadata.csv"
WLASL_JSON = Path("dataset/WLASL_v0.3.json")
OUTPUT_METADATA_PATH = LANDMARK_ROOT / "metadata_dominant_variant.csv"
OUTPUT_DISTRIBUTION_PATH = LANDMARK_ROOT / "class_distribution_dominant_variant.csv"
OUTPUT_SUMMARY_PATH = LANDMARK_ROOT / "dominant_variant_summary.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Create WLASL metadata filtered to each class's dominant train variation.")
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--wlasl-json", type=Path, default=WLASL_JSON)
    parser.add_argument("--output-metadata", type=Path, default=OUTPUT_METADATA_PATH)
    parser.add_argument("--output-distribution", type=Path, default=OUTPUT_DISTRIBUTION_PATH)
    parser.add_argument("--output-summary", type=Path, default=OUTPUT_SUMMARY_PATH)
    parser.add_argument("--label-map", type=Path, default=None, help="Optional label map JSON to keep a fixed label set.")
    return parser.parse_args()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_video_variants(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    variants = {}

    for entry in data:
        gloss = entry["gloss"]

        for instance in entry["instances"]:
            variants[instance["video_id"]] = {
                "gloss": gloss,
                "variation_id": instance.get("variation_id"),
                "source": instance.get("source"),
                "signer_id": instance.get("signer_id"),
            }

    return variants


def load_allowed_labels(path):
    if path is None:
        return None

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "label_to_id" in data:
        return set(data["label_to_id"])

    raise ValueError(f"Label map must contain label_to_id: {path}")


def variant_sort_key(variation_id):
    try:
        return int(variation_id)
    except (TypeError, ValueError):
        return str(variation_id)


def choose_dominant_variants(metadata_rows, video_variants):
    counts = defaultdict(Counter)

    for row in metadata_rows:
        if row["split"] != "train" or row["valid"] != "1":
            continue

        video_id = row["video_id"]
        variant = video_variants.get(video_id, {}).get("variation_id")
        counts[row["label"]][variant] += 1

    dominant = {}

    for label, counter in counts.items():
        dominant[label] = sorted(counter.items(), key=lambda item: (-item[1], variant_sort_key(item[0])))[0][0]

    return dominant, counts


def enrich_and_filter_rows(metadata_rows, video_variants, dominant_variants, allowed_labels=None):
    filtered = []
    skipped_no_metadata = 0
    skipped_non_dominant = 0

    for row in metadata_rows:
        if allowed_labels is not None and row["label"] not in allowed_labels:
            continue

        video_id = row["video_id"]
        video_info = video_variants.get(video_id)

        if video_info is None:
            skipped_no_metadata += 1
            continue

        dominant_variant = dominant_variants.get(row["label"])

        if dominant_variant is None:
            skipped_no_metadata += 1
            continue

        variation_id = video_info["variation_id"]

        if variation_id != dominant_variant:
            skipped_non_dominant += 1
            continue

        output_row = dict(row)
        output_row["variation_id"] = variation_id
        output_row["dominant_variation_id"] = dominant_variant
        output_row["source"] = video_info.get("source")
        output_row["signer_id"] = video_info.get("signer_id")
        filtered.append(output_row)

    return filtered, skipped_no_metadata, skipped_non_dominant


def build_distribution(rows):
    counts = defaultdict(Counter)

    for row in rows:
        if row["valid"] != "1":
            continue

        counts[row["label"]][row["split"]] += 1

    distribution = []

    for label in sorted(counts):
        train = counts[label]["train"]
        val = counts[label]["val"]
        test = counts[label]["test"]
        distribution.append({
            "label": label,
            "label_id": "",
            "train": train,
            "val": val,
            "test": test,
            "total": train + val + test,
        })

    distribution.sort(key=lambda row: (-row["train"], row["label"]))

    for label_id, row in enumerate(sorted(distribution, key=lambda row: row["label"])):
        row["label_id"] = label_id

    return distribution


def write_summary(path, metadata_rows, filtered_rows, dominant_variants, variant_counts, skipped_no_metadata, skipped_non_dominant):
    split_counts = Counter(row["split"] for row in filtered_rows)
    original_split_counts = Counter(row["split"] for row in metadata_rows)
    dominant_info = {}

    for label, variant in dominant_variants.items():
        dominant_info[label] = {
            "dominant_variation_id": variant,
            "train_variant_counts": dict(variant_counts[label]),
        }

    summary = {
        "original_rows": len(metadata_rows),
        "filtered_rows": len(filtered_rows),
        "removed_rows": len(metadata_rows) - len(filtered_rows),
        "skipped_no_metadata": skipped_no_metadata,
        "skipped_non_dominant": skipped_non_dominant,
        "original_split_counts": dict(original_split_counts),
        "filtered_split_counts": dict(split_counts),
        "num_labels": len(dominant_variants),
        "dominant_variants": dominant_info,
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return summary


def main():
    args = parse_args()
    metadata_rows = read_csv(args.metadata)
    video_variants = load_video_variants(args.wlasl_json)
    allowed_labels = load_allowed_labels(args.label_map)
    dominant_variants, variant_counts = choose_dominant_variants(metadata_rows, video_variants)
    filtered_rows, skipped_no_metadata, skipped_non_dominant = enrich_and_filter_rows(
        metadata_rows,
        video_variants,
        dominant_variants,
        allowed_labels=allowed_labels,
    )
    distribution = build_distribution(filtered_rows)

    metadata_fieldnames = list(metadata_rows[0].keys()) + [
        "variation_id",
        "dominant_variation_id",
        "source",
        "signer_id",
    ]
    distribution_fieldnames = ["label", "label_id", "train", "val", "test", "total"]

    write_csv(args.output_metadata, filtered_rows, metadata_fieldnames)
    write_csv(args.output_distribution, distribution, distribution_fieldnames)
    summary = write_summary(
        args.output_summary,
        metadata_rows,
        filtered_rows,
        dominant_variants,
        variant_counts,
        skipped_no_metadata,
        skipped_non_dominant,
    )

    print(f"Wrote: {args.output_metadata}")
    print(f"Wrote: {args.output_distribution}")
    print(f"Wrote: {args.output_summary}")
    if allowed_labels is not None:
        print(f"Fixed label set: {len(allowed_labels)} labels from {args.label_map}")
    print(json.dumps({k: v for k, v in summary.items() if k != "dominant_variants"}, indent=2))


if __name__ == "__main__":
    main()
