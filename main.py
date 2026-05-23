"""
ASL Sign Language Recognition Desktop App
Usage:
  uv run python main.py --checkpoint checkpoints/asl100_transformer_v4_no_weight_best.pt

Set your Gemini API key in a .env file:
  echo "GEMINI_API_KEY=your_key_here" > .env
Or enter it in the app via the "Set Gemini Key" button.
"""
import argparse
import os
import sys
from pathlib import Path

# Load .env before anything else
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from PyQt6.QtWidgets import QApplication

import app  # noqa: F401  — adds scripts/ to sys.path
from app.main_window import MainWindow


def parse_args():
    p = argparse.ArgumentParser(description="ASL Sign Language Recognition Desktop App")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/asl100_transformer_v4_no_weight_best.pt"),
        help="Path to model checkpoint (.pt)",
    )
    p.add_argument("--camera", type=int, default=0, help="Camera device index")
    p.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Minimum confidence to accept a detected sign (0–1)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("ASL Recogniser")
    qt_app.setStyle("Fusion")

    window = MainWindow(
        checkpoint=str(args.checkpoint),
        camera_idx=args.camera,
        confidence_threshold=args.confidence,
    )
    window.show()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
