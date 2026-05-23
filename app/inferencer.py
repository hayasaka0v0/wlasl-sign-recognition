from __future__ import annotations

import numpy as np
import torch

from train_transformer import (
    ANGLE_DIM,
    INPUT_SIZE,
    LandmarkTransformer,
    extract_features,
    normalize_landmark_coordinates,
)

_MAX_SEQ_LEN = 60


def _rebuild_model(checkpoint: dict, device: torch.device) -> LandmarkTransformer:
    args = checkpoint.get("args", {})
    num_classes = checkpoint["model_state"]["classifier.2.weight"].shape[0]
    input_size = int(checkpoint.get("input_size", INPUT_SIZE))
    model = LandmarkTransformer(
        input_size=input_size,
        d_model=int(args.get("d_model", 256)),
        nhead=int(args.get("nhead", 8)),
        num_layers=int(args.get("num_layers", 4)),
        num_classes=num_classes,
        dropout=0.0,
        dim_feedforward=int(args.get("dim_feedforward", 512)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


class Inferencer:
    def __init__(self, checkpoint_path: str, device: torch.device):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.id_to_label: dict[str, str] = ckpt["id_to_label"]
        self.label_to_id: dict[str, int] = ckpt["label_to_id"]
        stored_input_size = int(ckpt.get("input_size", INPUT_SIZE))
        self.include_angles = stored_input_size != (INPUT_SIZE - ANGLE_DIM)
        self.normalize = not bool(ckpt.get("args", {}).get("no_normalize", False))
        self.model = _rebuild_model(ckpt, device)
        self.device = device

    @property
    def num_classes(self) -> int:
        return len(self.id_to_label)

    def predict(self, landmark_buffer: list[np.ndarray], top_k: int = 5) -> list[tuple[str, float]]:
        """
        landmark_buffer: list of 258-dim raw MediaPipe landmark arrays.
        Returns list of (word, confidence) sorted descending by confidence.
        """
        arr = np.zeros((_MAX_SEQ_LEN, 258), dtype=np.float32)
        n = min(len(landmark_buffer), _MAX_SEQ_LEN)
        arr[:n] = np.array(landmark_buffer[:n])

        if self.normalize:
            arr = normalize_landmark_coordinates(arr)

        features = extract_features(arr, include_angles=self.include_angles)

        nonzero = np.where(np.abs(features).sum(axis=1) > 0)[0]
        true_len = int(nonzero[-1] + 1) if len(nonzero) > 0 else 1

        feat_t = torch.from_numpy(features).unsqueeze(0).to(self.device)
        lengths = torch.tensor([true_len])

        with torch.no_grad():
            logits = self.model(feat_t, lengths)
            probs = torch.softmax(logits, dim=1)[0]

        k = min(top_k, self.num_classes)
        top_probs, top_idx = probs.topk(k)
        return [
            (self.id_to_label[str(i.item())], float(p.item()))
            for i, p in zip(top_idx, top_probs)
        ]
