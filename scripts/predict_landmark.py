import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate_landmark_model import checkpoint_normalize_default, get_model_args, load_checkpoint
from train_landmark_model import INPUT_SHAPE, LandmarkGRU, normalize_landmark_coordinates


DEFAULT_CHECKPOINT = Path("checkpoints/wlasl100_regularized_e80_best.pt")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a sign label from one extracted landmark .npy file.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", type=Path, required=True, help="Path to one (60, 258) landmark .npy file.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--normalize", action="store_true", default=None, help="Force landmark normalization on.")
    parser.add_argument("--no-normalize", action="store_false", dest="normalize", help="Force landmark normalization off.")
    return parser.parse_args()


def load_landmarks(path, normalize):
    landmarks = np.load(path).astype(np.float32)

    if landmarks.shape != INPUT_SHAPE:
        raise ValueError(f"Expected landmark shape {INPUT_SHAPE}, got {landmarks.shape}: {path}")

    if normalize:
        landmarks = normalize_landmark_coordinates(landmarks)

    return torch.from_numpy(landmarks).unsqueeze(0)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    checkpoint_args = get_model_args(checkpoint)
    id_to_label = checkpoint["id_to_label"]
    normalize = checkpoint_normalize_default(checkpoint) if args.normalize is None else args.normalize

    model = LandmarkGRU(
        input_size=INPUT_SHAPE[1],
        hidden_size=checkpoint_args["hidden_size"],
        num_layers=checkpoint_args["num_layers"],
        num_classes=checkpoint_args["num_classes"],
        dropout=checkpoint_args["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    landmarks = load_landmarks(args.input, normalize=normalize).to(device)

    with torch.no_grad():
        logits = model(landmarks)
        probabilities = torch.softmax(logits, dim=1)
        top_k = min(args.top_k, probabilities.shape[1])
        top_probs, top_indices = probabilities.topk(top_k, dim=1)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Input: {args.input}")
    print(f"Normalize landmarks: {normalize}")
    print("Top predictions:")

    for rank, (class_id, probability) in enumerate(zip(top_indices[0].tolist(), top_probs[0].tolist()), start=1):
        label = id_to_label[str(class_id)]
        print(f"{rank}. {label} ({probability:.4f})")


if __name__ == "__main__":
    main()
