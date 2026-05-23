
import torch
ckpt = torch.load(
    "checkpoints/wlasl100_regularized_e80_best.pt",
    map_location="cpu",
    weights_only=False,
)
print("Best epoch:", ckpt["epoch"])
print("Input shape:", ckpt["input_shape"])
print("Num classes:", len(ckpt["label_to_id"]))
print("Metrics:", ckpt["metrics"])