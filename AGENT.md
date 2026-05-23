# Sign Language Recognition System

## Project Overview

This project implements an American Sign Language (ASL) recognition system. It processes raw sign language videos (from datasets such as WLASL and OpenASL) to extract skeletal landmarks using MediaPipe, and then trains a recurrent neural network (Bi-directional GRU) using PyTorch to classify the signed gestures based on the temporal sequence of landmarks.

## Achievements & Milestones

The project has undergone several key optimizations and refactorings to arrive at a robust processing and training pipeline:

1. **Dataset Integration & Preparation**
   - Successfully set up and preprocessed the **OpenASL** dataset (downloading, trimming, and cropping clips).
   - Structured the **WLASL** dataset, correctly organizing extracted landmark data (`.npy` files) hierarchically under subdirectories for each gloss word to streamline data loading.

2. **Optimized Landmark Extraction Pipeline**
   - Implemented an efficient extraction pipeline using MediaPipe.
   - Boosted performance by switching to `pose_landmarker_lite.task`.
   - Prevented redundant overhead by ensuring MediaPipe models are initialized once and reused across all video processing tasks.

3. **Advanced Temporal Processing**
   - Addressed model overfitting and unrealistic motion representations by replacing older *temporal resampling* methods with a **zero-padding** strategy. This preserves the natural motion velocity of the signs.
   - Updated the data extraction layer to pad all sequences uniformly to a fixed length (e.g., 60 frames) while keeping track of the actual sequence length for training.

4. **Robust PyTorch Training Pipeline (`train_landmark_model_padded_data.py`)**
   - Built a custom **LandmarkGRU** (BiGRU) model capable of learning spatio-temporal features from skeletal landmarks.
   - Upgraded the forward pass to utilize PyTorch's `pack_padded_sequence`, ensuring the recurrent layers correctly ignore zero-padded frames and focus only on the valid sequence data.
   - Introduced comprehensive **data augmentations** on landmarks, including Gaussian noise, random frame masking, and temporal shifting to improve generalization.
   - Handled class imbalance using a `WeightedRandomSampler` and implemented early stopping and learning rate scheduling (`ReduceLROnPlateau`).

## Directory Structure

- **`dataset/`**: Directory containing raw or video-level datasets (e.g., trimmed OpenASL/WLASL videos).
- **`landmarks/`**: Contains extracted `.npy` files containing MediaPipe skeletal tracking coordinates, organized by classes (e.g., `WLASL2000_padded/`). Includes metadata and class distribution files.
- **`models/`**: Houses dependencies or task files, such as MediaPipe lite model instances.
- **`checkpoints/`**: Directory for saving model weights (`.pt`) and experimental logs (`experiments.csv`) during the training loops.
- **`reports/`**: Destination for generated output reports, evaluation metrics, and error analysis.

### Key Python Scripts

- **Extraction & Preparation**
  - `extracted_full_padded.py` & `extracted_full_bak.py`: MediaPipe landmark extraction scripts (handling the transition to the zero-padding logic).
  - `prepare_landmark_dataset.py` & `prepare_dominant_variant_metadata.py`: Data preparation utilities for formatting metadata and labels before training.

- **Training & Modeling**
  - `train_landmark_model_padded_data.py`: The main, modernized training pipeline utilizing PyTorch, padding, and advanced sequence packing.
  - `train_landmark_model_bak_old_unpadded_data.py`: Legacy training script (kept for reference or backward compatibility).

- **Evaluation & Inference**
  - `evaluate_landmark_model.py`: Script to generate evaluation metrics (Top-1, Top-5 accuracy) on validation/test sets.
  - `analyze_errors.py`: Used to deeply analyze classification errors, identify faulty videos, and track failure modes.
  - `predict_landmark.py`: Inference script to run the model on new landmarks.
  - `check.py`: Quick sanity checks and utility debugging.
