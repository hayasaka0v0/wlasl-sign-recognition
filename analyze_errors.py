import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


REPORT_DIR = Path("reports")
DEFAULT_RUN = "wlasl100_regularized_e80_best"
VIDEO_DIR = Path("dataset/WLASL2000")
WLASL_JSON = Path("dataset/WLASL_v0.3.json")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze WLASL prediction errors from evaluation CSV reports.")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--run", type=str, default=DEFAULT_RUN)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--wlasl-json", type=Path, default=WLASL_JSON)
    parser.add_argument("--min-group-samples", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def as_float(row, key):
    return float(row[key])


def as_int(row, key):
    return int(row[key])


def video_path_for(video_id):
    return VIDEO_DIR / f"{video_id}.mp4"


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_cell(value):
    return str(value).replace("|", "<br>")


def load_wlasl_metadata(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    by_video = {}
    variants_by_gloss = defaultdict(set)

    for entry in data:
        gloss = entry["gloss"]

        for instance in entry["instances"]:
            variation_id = instance.get("variation_id")
            variants_by_gloss[gloss].add(variation_id)
            by_video[instance["video_id"]] = {
                "gloss": gloss,
                "variation_id": variation_id,
                "source": instance.get("source"),
                "signer_id": instance.get("signer_id"),
                "split": instance.get("split"),
            }

    return by_video, variants_by_gloss


def enrich_predictions(predictions, by_video, variants_by_gloss):
    enriched = []

    for row in predictions:
        metadata = by_video.get(row["video_id"], {})
        label = row["label"]
        variation_count = len(variants_by_gloss.get(label, []))
        enriched_row = dict(row)
        enriched_row["variation_id"] = metadata.get("variation_id", "unknown")
        enriched_row["source"] = metadata.get("source", "unknown")
        enriched_row["signer_id"] = metadata.get("signer_id", "unknown")
        enriched_row["variant_count_for_label"] = variation_count
        enriched_row["is_multi_variant_label"] = int(variation_count > 1)
        enriched.append(enriched_row)

    return enriched


def aggregate_groups(rows, key_fields, min_samples=1):
    groups = defaultdict(lambda: {"samples": 0, "top1_correct": 0, "top5_correct": 0, "top1_misses": 0, "top5_misses": 0})

    for row in rows:
        key = tuple(row[field] for field in key_fields)
        group = groups[key]
        group["samples"] += 1
        group["top1_correct"] += int(row["correct_top1"])
        group["top5_correct"] += int(row["correct_top5"])
        group["top1_misses"] += int(row["correct_top1"] == "0")
        group["top5_misses"] += int(row["correct_top5"] == "0")

    output = []

    for key, stats in groups.items():
        if stats["samples"] < min_samples:
            continue

        output_row = {field: key[index] for index, field in enumerate(key_fields)}
        output_row.update(stats)
        output_row["top1"] = stats["top1_correct"] / stats["samples"]
        output_row["top5"] = stats["top5_correct"] / stats["samples"]
        output.append(output_row)

    return sorted(output, key=lambda row: (row["top1"], row["top5"], -row["samples"], tuple(str(row[field]) for field in key_fields)))


def write_group_csv(path, rows, key_fields):
    fieldnames = [
        *key_fields,
        "samples",
        "top1_correct",
        "top5_correct",
        "top1_misses",
        "top5_misses",
        "top1",
        "top5",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_group_section(lines, title, rows, key_fields, top_k):
    lines.extend([
        "",
        f"## {title}",
        f"| {' | '.join(key_fields)} | Samples | Top-1 | Top-5 | Top-5 Misses |",
        f"| {' | '.join(['---'] * len(key_fields))} | ---: | ---: | ---: | ---: |",
    ])

    for row in rows[:top_k]:
        key_values = " | ".join(markdown_cell(row[field]) for field in key_fields)
        lines.append(
            f"| {key_values} | {row['samples']} | {row['top1']:.3f} | {row['top5']:.3f} | {row['top5_misses']} |"
        )


def main():
    args = parse_args()
    prefix = f"{args.run}_{args.split}"
    per_class_path = args.report_dir / f"{prefix}_per_class.csv"
    predictions_path = args.report_dir / f"{prefix}_predictions.csv"
    output_path = args.output or args.report_dir / f"{prefix}_error_analysis.md"

    if not per_class_path.exists():
        raise FileNotFoundError(f"Missing per-class report: {per_class_path}")

    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing prediction report: {predictions_path}")

    if not args.wlasl_json.exists():
        raise FileNotFoundError(f"Missing WLASL JSON metadata: {args.wlasl_json}")

    per_class = [row for row in read_csv(per_class_path) if as_int(row, "samples") > 0]
    predictions = read_csv(predictions_path)
    by_video, variants_by_gloss = load_wlasl_metadata(args.wlasl_json)
    predictions = enrich_predictions(predictions, by_video, variants_by_gloss)
    mistakes = [row for row in predictions if row["correct_top1"] == "0"]
    top5_misses = [row for row in predictions if row["correct_top5"] == "0"]

    worst_classes = sorted(per_class, key=lambda row: (as_float(row, "top1"), -as_int(row, "samples"), row["label"]))
    best_classes = sorted(per_class, key=lambda row: (-as_float(row, "top1"), -as_int(row, "samples"), row["label"]))
    confusion_pairs = Counter((row["label"], row["pred_label"]) for row in mistakes)

    total = len(predictions)
    correct_top1 = sum(1 for row in predictions if row["correct_top1"] == "1")
    correct_top5 = sum(1 for row in predictions if row["correct_top5"] == "1")
    variant_rows = aggregate_groups(predictions, ["label", "variation_id"], min_samples=args.min_group_samples)
    source_rows = aggregate_groups(predictions, ["source"], min_samples=args.min_group_samples)
    signer_rows = aggregate_groups(predictions, ["signer_id"], min_samples=args.min_group_samples)
    multi_variant_rows = aggregate_groups(predictions, ["is_multi_variant_label"], min_samples=args.min_group_samples)
    label_variant_rows = aggregate_groups(predictions, ["label", "variant_count_for_label"], min_samples=args.min_group_samples)

    write_group_csv(args.report_dir / f"{prefix}_variant_breakdown.csv", variant_rows, ["label", "variation_id"])
    write_group_csv(args.report_dir / f"{prefix}_source_breakdown.csv", source_rows, ["source"])
    write_group_csv(args.report_dir / f"{prefix}_signer_breakdown.csv", signer_rows, ["signer_id"])
    write_group_csv(args.report_dir / f"{prefix}_multi_variant_breakdown.csv", multi_variant_rows, ["is_multi_variant_label"])
    write_group_csv(args.report_dir / f"{prefix}_label_variant_count_breakdown.csv", label_variant_rows, ["label", "variant_count_for_label"])

    lines = [
        f"# Error Analysis: `{args.run}` `{args.split}`",
        "",
        "## Summary",
        f"- Samples: {total}",
        f"- Top-1 accuracy: {correct_top1 / total:.4f}",
        f"- Top-5 accuracy: {correct_top5 / total:.4f}",
        f"- Top-1 mistakes: {len(mistakes)}",
        f"- Top-5 misses: {len(top5_misses)}",
        f"- Labels with multiple variants in this split: {sum(1 for row in label_variant_rows if int(row['variant_count_for_label']) > 1)}",
        "",
        "## Worst Classes By Top-1",
        "| Label | Samples | Top-1 | Top-5 |",
        "|---|---:|---:|---:|",
    ]

    for row in worst_classes[:args.top_k]:
        lines.append(
            f"| {row['label']} | {row['samples']} | {as_float(row, 'top1'):.3f} | {as_float(row, 'top5'):.3f} |"
        )

    lines.extend([
        "",
        "## Best Classes By Top-1",
        "| Label | Samples | Top-1 | Top-5 |",
        "|---|---:|---:|---:|",
    ])

    for row in best_classes[:args.top_k]:
        lines.append(
            f"| {row['label']} | {row['samples']} | {as_float(row, 'top1'):.3f} | {as_float(row, 'top5'):.3f} |"
        )

    lines.extend([
        "",
        "## Most Common Confusions",
        "| True Label | Predicted Label | Count |",
        "|---|---|---:|",
    ])

    for (label, pred_label), count in confusion_pairs.most_common(args.top_k):
        lines.append(f"| {label} | {pred_label} | {count} |")

    add_group_section(
        lines,
        "Worst Label Variants",
        variant_rows,
        ["label", "variation_id"],
        args.top_k,
    )

    add_group_section(
        lines,
        "Worst Sources",
        source_rows,
        ["source"],
        args.top_k,
    )

    add_group_section(
        lines,
        "Worst Signers",
        signer_rows,
        ["signer_id"],
        args.top_k,
    )

    lines.extend([
        "",
        "## Single-Variant Vs Multi-Variant Labels",
        "`0` means the true label has one variant in WLASL. `1` means the true label has multiple variants.",
        "",
        "| Is Multi-Variant Label | Samples | Top-1 | Top-5 | Top-5 Misses |",
        "|---:|---:|---:|---:|---:|",
    ])

    for row in sorted(multi_variant_rows, key=lambda item: str(item["is_multi_variant_label"])):
        lines.append(
            f"| {row['is_multi_variant_label']} | {row['samples']} | {row['top1']:.3f} | "
            f"{row['top5']:.3f} | {row['top5_misses']} |"
        )

    lines.extend([
        "",
        "## Top-5 Misses To Inspect First",
        "These are the worst mistakes because the correct label was not even in the model's top 5.",
        "",
        "| Video | True Label | Variant | Source | Signer | Predicted Label | Top-5 Labels | Landmark Path | Video Path |",
        "|---|---|---:|---|---:|---|---|---|---|",
    ])

    for row in top5_misses[:args.top_k]:
        video_path = video_path_for(row["video_id"])
        lines.append(
            f"| {row['video_id']} | {row['label']} | {row['variation_id']} | {row['source']} | "
            f"{row['signer_id']} | {row['pred_label']} | {markdown_cell(row['top5_labels'])} | "
            f"`{row['path']}` | `{video_path}` |"
        )

    lines.extend([
        "",
        "## Top-1 Mistakes With Correct Label In Top-5",
        "These are near misses. The model knows the answer is plausible, but does not rank it first.",
        "",
        "| Video | True Label | Variant | Source | Signer | Predicted Label | Top-5 Labels | Landmark Path | Video Path |",
        "|---|---|---:|---|---:|---|---|---|---|",
    ])

    near_misses = [row for row in mistakes if row["correct_top5"] == "1"]

    for row in near_misses[:args.top_k]:
        video_path = video_path_for(row["video_id"])
        lines.append(
            f"| {row['video_id']} | {row['label']} | {row['variation_id']} | {row['source']} | "
            f"{row['signer_id']} | {row['pred_label']} | {markdown_cell(row['top5_labels'])} | "
            f"`{row['path']}` | `{video_path}` |"
        )

    write_lines(output_path, lines)

    print(f"Wrote: {output_path}")
    print(f"Samples: {total}")
    print(f"Top-1 accuracy: {correct_top1 / total:.4f}")
    print(f"Top-5 accuracy: {correct_top5 / total:.4f}")
    print("Worst classes:")

    for row in worst_classes[:5]:
        print(f"  {row['label']}: top1={as_float(row, 'top1'):.3f}, top5={as_float(row, 'top5'):.3f}")

    print("Most common confusions:")

    for (label, pred_label), count in confusion_pairs.most_common(5):
        print(f"  {label} -> {pred_label}: {count}")

    print("Worst variants:")

    for row in variant_rows[:5]:
        print(f"  {row['label']} var={row['variation_id']}: samples={row['samples']} top1={row['top1']:.3f}")

    print("Wrote metadata breakdown CSVs:")
    print(f"  {args.report_dir / f'{prefix}_variant_breakdown.csv'}")
    print(f"  {args.report_dir / f'{prefix}_source_breakdown.csv'}")
    print(f"  {args.report_dir / f'{prefix}_signer_breakdown.csv'}")
    print(f"  {args.report_dir / f'{prefix}_multi_variant_breakdown.csv'}")


if __name__ == "__main__":
    main()
