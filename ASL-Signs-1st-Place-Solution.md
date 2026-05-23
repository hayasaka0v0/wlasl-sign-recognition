# 1st Place Solution: Google - Isolated Sign Language Recognition

This document provides a comprehensive overview of the 1st place solution by Kaggle user **hoyso48** (Hoyeol Sohn) for the **Google - Isolated Sign Language Recognition** competition. 

The core of the winning strategy revolves around a hybrid model that elegantly combines a 1D Convolutional Neural Network (CNN) with a Transformer architecture, trained completely from scratch using only the provided competition data.

---

## 1. Core Hypothesis: 1D CNN vs. Transformer

The primary hypothesis driving this architecture is that when modeling sequential data with strong inter-frame correlations (such as sign language videos), **1D CNNs are fundamentally more efficient than Transformers.** In early experiments, a pure 1D CNN easily outperformed a pure Transformer, eventually achieving a public Leaderboard (LB) score of `0.80` on its own. However, Transformers still held value. By stacking Transformer blocks on top of the 1D CNN, the CNN effectively acts as a highly efficient **trainable tokenizer**, extracting local temporal features before passing them to the Transformer for global context understanding.

---

## 2. Model Architecture

The model blends modern architectural trends seen in CoAtNet, Conformer, and MaxViT (combining convolutions and attention).

* **Structure (Standard Model):** * Features a dimension of `192d`.
  * The topology is structured as a `(3 + 1) x 2` conv-transformer:
    * 3x `Conv1DBlock`
    * 1x `TransformerBlock`
    * 3x `Conv1DBlock`
    * 1x `TransformerBlock`
  * This hybrid combination yielded a `+0.01` improvement in both CV and LB scores compared to an 8-layer pure 1D CNN.
* **Convolution Details:** The 1D CNN utilizes **depthwise convolution** with **causal padding** and a kernel size of 17.
* **Transformer Details:** The Transformer block uses **BatchNorm + Swish** instead of the traditional LayerNorm + GELU. This modification was made because it resulted in slightly lighter and faster inference with negligible impact on accuracy.
* **Parameter Count:** The single model is remarkably lightweight, containing only about **1.85M parameters**.

---

## 3. Masking & Variable-Length Input Handling

Properly handling the variable lengths of sign language video sequences was crucial for ensuring **train-test consistency** and maintaining high inference speeds.

* **Training Phase:** Sequences were capped at `max_len = 384`. The data was processed using both padding and truncation.
* **Inference Phase:** Only truncation was applied. Padding was avoided during inference to ensure speed and efficiency.
* **Implementation:** Masking was implemented natively using `tf.keras.layers.Masking` at the input layer. 
* **The "Causal Padding" Trick:** Standard `Conv1D` layers with padding="same" leak padded tokens into the calculation of neighboring frames. By using **causal padding**, the model prevents kernels from seeing future frames and effectively preserves the masked index positions without requiring complex manual masking logic throughout the network. It was vital to ensure masking was accurately propagated through operations like Batch Normalization and Global Average Pooling.

---

## 4. Preprocessing & Feature Engineering

Preprocessing heavily relied on extracting specific landmarks and computing motion differentials.

* **Landmarks Selected:** Left/Right hands, eyes, nose, and lips.
* **Spatial Normalization:** The 17th landmark (located on the nose) was used as the anchor/reference point because it naturally resides close to the center of the frame `[0.5, 0.5]`.
* **Motion Features:** The model incorporates temporal differences (lag features) to capture movement:
  * **Lag 1:** `x[:1] - x[1:]` (Frame-to-frame velocity)
  * **Lag 2:** `x[:2] - x[2:]` (Frame-to-frame acceleration over 2 steps)
  * *Note: Lags greater than 2 did not provide additional performance gains.*

---

## 5. Data Augmentation

Robust augmentation was vital to generalize from the dataset and avoid overfitting.

### Temporal Augmentation
* **Random Resample:** Stretching or squashing the sequence length from `0.5x` to `1.5x` of the original length.
* **Random Masking:** Dropping out random time frames.

### Spatial Augmentation
* **Horizontal Flip (hflip)**
* **Random Affine Transformations:** Scale, shift, rotate, and shear.
* **Random Cutout:** Spatially masking out specific landmarks or body parts.

---

## 6. Training & Regularization

Because the 1.85M parameter model was trained from scratch for many epochs, extreme regularization was required to prevent overfitting.

* **Regularization Techniques:**
  1. **Stochastic Depth (Drop Path):** `p = 0.2`, applied after every block.
  2. **Heavy Late Dropout:** `p = 0.8`, applied immediately after Global Average Pooling (GAP).
  3. **AWP (Adversarial Weight Perturbation):** `lambda = 0.2`, activated after Epoch 15.
  * *Impact:* Removing any single one of these three methods led to a noticeable drop in performance.

* **Hyperparameters & Setup:**
  * **Epochs:** 400 (Long training regime)
  * **Hardware:** Colab TPU (tpuv2-8), taking ~4 hours per run.
  * **Optimizer:** RAdam with Lookahead (Found to be superior to AdamW).
  * **Learning Rate:** `5e-4 * num_replicas = 4e-3`.
  * **LR Schedule:** CosineDecay with no warmup.
  * **Loss Function:** Categorical Cross-Entropy (CCE) with Label Smoothing = 0.1 (or plain CCE).

### Ensembling Strategy
The final submission utilized a **4x Seed Ensemble**. A single model achieved a CV of ~`0.80` (on a 5-fold participant split). Averaging the predictions across 4 different random seeds (42, 43, 44, 45) boosted the final Public LB to `0.81` and Private LB to `0.88`.

---

## 7. Approaches That Didn't Work

The author also noted several popular techniques that failed to yield improvements:
* **GCNs (Graph Convolutional Networks):** Did not outperform the 1D CNN approach.
* **Complex Augmentations:** Distance/angle-based features and spatial/temporal grid distortions proved ineffective.
* **MixUp / CutMix:** Failed because it was too difficult to dynamically define accurate new labels when mixing two variable-length input sequences.
* **Knowledge Distillation:** Tried distilling a massive 4x sized ensemble into a single model, but couldn't get it working before the deadline.

---

## Summary
Hoyeol Sohn's solution proves that combining the inductive biases of **1D CNNs** (for local sequential correlation) with **Transformers** (for global context) provides a fast, lightweight, and highly accurate architecture for isolated sign language recognition. By carefully managing variable sequence lengths using Causal Padding and applying massive regularization to withstand 400 training epochs, the model secured 1st place on the private leaderboard.
