# Graph Report - .  (2026-06-14)

## Corpus Check
- 51 files · ~61,470 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 463 nodes · 818 edges · 23 communities (17 shown, 6 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 68 edges (avg confidence: 0.72)
- Token cost: 12,000 input · 2,200 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Desktop App Core|Desktop App Core]]
- [[_COMMUNITY_Conv1D & Competition Techniques|Conv1D & Competition Techniques]]
- [[_COMMUNITY_Transformer Training & Architecture|Transformer Training & Architecture]]
- [[_COMMUNITY_Dataset Preparation Pipeline|Dataset Preparation Pipeline]]
- [[_COMMUNITY_Feature Engineering Base|Feature Engineering Base]]
- [[_COMMUNITY_Transformer Evaluation & Checkpoints|Transformer Evaluation & Checkpoints]]
- [[_COMMUNITY_BiGRU Baseline & Evaluation|BiGRU Baseline & Evaluation]]
- [[_COMMUNITY_Landmark Extraction (Legacy)|Landmark Extraction (Legacy)]]
- [[_COMMUNITY_Real-time Inference Flow|Real-time Inference Flow]]
- [[_COMMUNITY_Old BiGRU Training (Unpadded)|Old BiGRU Training (Unpadded)]]
- [[_COMMUNITY_Sign Boundary Detection|Sign Boundary Detection]]
- [[_COMMUNITY_Dominant Variant Selection|Dominant Variant Selection]]
- [[_COMMUNITY_Error Analysis Tools|Error Analysis Tools]]
- [[_COMMUNITY_LLM Sentence Generation|LLM Sentence Generation]]
- [[_COMMUNITY_ASL-100 Checkpoint Labels|ASL-100 Checkpoint Labels]]
- [[_COMMUNITY_ASL-300 Checkpoint Labels|ASL-300 Checkpoint Labels]]
- [[_COMMUNITY_Dominant Variant Checkpoints|Dominant Variant Checkpoints]]
- [[_COMMUNITY_Prediction Row Widget|Prediction Row Widget]]
- [[_COMMUNITY_Main Window UI Build|Main Window UI Build]]
- [[_COMMUNITY_Conv1D Checkpoint Labels|Conv1D Checkpoint Labels]]
- [[_COMMUNITY_Conv1D AWP Checkpoint Labels|Conv1D AWP Checkpoint Labels]]
- [[_COMMUNITY_Smoke Test Checkpoint|Smoke Test Checkpoint]]

## God Nodes (most connected - your core abstractions)
1. `MainWindow` - 42 edges
2. `Inferencer` - 23 edges
3. `CameraThread` - 21 edges
4. `LLMThread` - 15 edges
5. `main()` - 14 edges
6. `main()` - 13 edges
7. `QFrame` - 13 edges
8. `SignSegmenter` - 13 edges
9. `main()` - 12 edges
10. `main()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `ndarray` --uses--> `LandmarkTransformer`  [INFERRED]
  app/inferencer.py → scripts/train_transformer.py
- `ASL Signs 1st Place Solution — GISLR Competition Winner by hoyso48` --references--> `AWP — Adversarial Weight Perturbation Regularization`  [EXTRACTED]
  ASL-Signs-1st-Place-Solution.md → scripts/train_conv1d_transformer.py
- `ASL Signs 1st Place Solution — GISLR Competition Winner by hoyso48` --references--> `DropPath — Stochastic Depth Regularization`  [EXTRACTED]
  ASL-Signs-1st-Place-Solution.md → scripts/train_conv1d_transformer.py
- `note_faulty_video.txt — Manual Annotation of Faulty/Variant Videos` --conceptually_related_to--> `Dominant Variant Selection — Training on Most Frequent WLASL Video Variant per Class`  [INFERRED]
  note_faulty_video.txt → scripts/prepare_dominant_variant_metadata.py
- `LandmarkTransformer` --uses--> `LandmarkTransformer`  [INFERRED]
  app/inferencer.py → scripts/train_transformer.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Real-time ASL Inference Pipeline** — app_camera_thread_camerathread, app_inferencer_inferencer, app_segmenter_signsegmenter, app_main_window_mainwindow [INFERRED 0.95]
- **LLM Sentence Generation Flow** — app_main_window_mainwindow__generate_sentence, app_llm_client_llmthread, app_llm_client__call_gemini, app_llm_client__call_openai_compat [EXTRACTED 1.00]
- **ASL-100 Checkpoint Label Family** — checkpoints_asl100_transformer_v1_labels, checkpoints_asl100_transformer_v2_labels, checkpoints_asl100_transformer_v3_labels, checkpoints_asl100_transformer_v4_no_weight_labels, checkpoints_asl100_transformer_v4_weighted_labels, checkpoints_asl100_transformer_v4_repro_labels, checkpoints_asl100_augmented_labels, checkpoints_asl100_small_labels [INFERRED 0.90]
- **Landmark Extraction Pipeline: MediaPipe → 258-dim array → .npy files** — scripts_extracted_full_padded, scripts_extracted_full_bak, scripts_live_demo, landmark_258dim_concept [INFERRED 0.90]
- **Model Evaluation Pipeline: checkpoint → EvalDataset → metrics → reports/** — scripts_evaluate_landmark_model, scripts_evaluate_transformer, eval_landmark_dataset, eval_dataset, compute_f1_scores [INFERRED 0.85]
- **Checkpoint Label Maps: label_to_id / id_to_label JSON sidecars** — checkpoints_wlasl5_bigru_labels, checkpoints_wlasl100_bigru_labels, checkpoints_wlasl300_bigru_labels, checkpoints_wlasl100_regularized_labels, checkpoints_wlasl100_regularized_e80_labels, checkpoints_asl300_transformer_v5_labels, checkpoints_wlasl2000_regularized_e80_labels, checkpoints_wlasl2000_regularized_e100_labels [INFERRED 0.85]
- **WLASL Training Pipeline — Metadata -> Dataset -> Model Training** — scripts_prepare_landmark_dataset, metadata_csv, class_distribution_csv, scripts_train_transformer, landmark_transformer_model [EXTRACTED 0.95]
- **GISLR 1st Place Technique Bundle — AWP + DropPath + Heavy Dropout + Causal Conv** — awp_adversarial_weight_perturbation, stochastic_depth_drop_path, conv1d_block, scripts_train_conv1d_transformer [EXTRACTED 0.95]
- **Landmark Preprocessing Chain — Normalize -> Extract Features -> Dataset** — shoulder_centered_normalization, feature_engineering_756dim, landmark_dataset_class, landmark_transformer_model [INFERRED 0.90]

## Communities (23 total, 6 thin omitted)

### Community 0 - "Desktop App Core"
Cohesion: 0.06
Nodes (30): app.__init__ (sys.path injection), CameraThread, Start a COUNTDOWN_FRAMES recording. No-op if one is already running., Hot-swap the model. Safe to call from the main thread at any time., app.inferencer._rebuild_model, Inferencer, LLMThread, _btn() (+22 more)

### Community 1 - "Conv1D & Competition Techniques"
Cohesion: 0.05
Nodes (47): ASL Signs 1st Place Solution — GISLR Competition Winner by hoyso48, AWP — Adversarial Weight Perturbation Regularization, Causal Padding — Prevents Future Frame Leakage in Conv1D and Preserves Masking, Conv1DBlock — Depthwise Separable Causal Conv1D Building Block, Conv1DTransformer — Hybrid Conv1D+Transformer Model (GISLR 1st Place Architecture), Feature Engineering — 909-dim per Frame (coords + dists + angles + lag1 + lag2 motion), Google Isolated Sign Language Recognition (GISLR) Kaggle Competition, Module (+39 more)

### Community 2 - "Transformer Training & Architecture"
Cohesion: 0.07
Nodes (39): _rebuild_model(), device, Feature Engineering — 756-dim per Frame (coords + pairwise dists + angles + motion), LandmarkDataset — PyTorch Dataset for Padded .npy Landmark Files, LandmarkTransformer, MixUp — Feature-Space Interpolation Augmentation, append_experiment_log(), apply_noise_and_masking() (+31 more)

### Community 3 - "Dataset Preparation Pipeline"
Cohesion: 0.09
Nodes (33): class_distribution.csv — Per-Class Train/Val/Test Sample Counts, Dataset, metadata.csv — Per-Sample Split/Label/Path/Validity Index, pack_padded_sequence — PyTorch Efficient Padded Sequence Handling for GRU, README — Project Overview and Usage, build_label_map(), collect_landmark_files(), main() (+25 more)

### Community 4 - "Feature Engineering Base"
Cohesion: 0.10
Nodes (27): LandmarkTransformer — Transformer Encoder Classifier for Landmark Features, append_experiment_log(), apply_noise_and_masking(), balanced_limit(), build_weighted_sampler(), compute_cross_hand_distances(), compute_joint_angles(), extract_features() (+19 more)

### Community 5 - "Transformer Evaluation & Checkpoints"
Cohesion: 0.10
Nodes (23): asl300_transformer_v5 Label Map (300 classes), wlasl100_regularized_e80 Label Map (100 classes), wlasl100_regularized Label Map (100 classes), wlasl2000_regularized_e100 Label Map (2000 classes), wlasl2000_regularized_e80 Label Map (2000 classes), compute_f1_scores - Per-class, macro, weighted F1 from confusion matrix, EvalDataset - Transformer evaluation dataset class, main() (+15 more)

### Community 6 - "BiGRU Baseline & Evaluation"
Cohesion: 0.13
Nodes (21): wlasl100_bigru Label Map (100 classes, BiGRU), wlasl300_bigru Label Map (300 classes, BiGRU), wlasl5_bigru Label Map (5 classes: book/chair/computer/drink/go), EvalLandmarkDataset - BiGRU evaluation dataset class, LandmarkGRU — Bidirectional GRU Classifier for Landmark Sequences, append_summary(), build_confusion_and_per_class(), checkpoint_normalize_default() (+13 more)

### Community 7 - "Landmark Extraction (Legacy)"
Cohesion: 0.14
Nodes (24): 258-dim Landmark Vector Layout (33 pose×4 + 21 left×3 + 21 right×3), Sequence Normalization Strategy: Downsample vs Zero-pad, ensure_model_file(), extract_video_landmarks(), is_valid_landmark_file(), landmark_list_to_array(), load_wlasl_metadata(), main() (+16 more)

### Community 8 - "Real-time Inference Flow"
Cohesion: 0.14
Nodes (21): CameraThread._infer, ndarray, landmark_buffer: list of 258-dim raw MediaPipe landmark arrays.         Returns, Label-to-ID / ID-to-Label Mapping (checkpoint), buffer_to_array(), create_landmarker(), draw_hand(), draw_landmarks() (+13 more)

### Community 9 - "Old BiGRU Training (Unpadded)"
Cohesion: 0.14
Nodes (19): append_experiment_log(), augment_landmarks(), balanced_limit(), build_weighted_sampler(), LandmarkDataset, LandmarkGRU, load_split_rows(), main() (+11 more)

### Community 10 - "Sign Boundary Detection"
Cohesion: 0.13
Nodes (10): ndarray, Detects individual sign boundaries from a stream of 258-dim landmark vectors., Feed the latest landmark vector. Returns completed sign buffer when a         si, Call when Space is pressed., Call when Space is released. Returns buffer if long enough., SignSegmenter, SignSegmenter._flush, SignSegmenter._hand_motion (+2 more)

### Community 11 - "Dominant Variant Selection"
Cohesion: 0.23
Nodes (14): Dominant Variant Selection — Training on Most Frequent WLASL Video Variant per Class, note_faulty_video.txt — Manual Annotation of Faulty/Variant Videos, build_distribution(), choose_dominant_variants(), enrich_and_filter_rows(), load_allowed_labels(), load_video_variants(), main() (+6 more)

### Community 12 - "Error Analysis Tools"
Cohesion: 0.29
Nodes (13): add_group_section(), aggregate_groups(), as_float(), as_int(), enrich_predictions(), load_wlasl_metadata(), main(), markdown_cell() (+5 more)

### Community 13 - "LLM Sentence Generation"
Cohesion: 0.32
Nodes (6): app.llm_client._call_gemini, app.llm_client._call_openai_compat, _call_gemini(), _call_openai_compat(), app.llm_client.PROVIDERS, MainWindow._on_llm_error

### Community 14 - "ASL-100 Checkpoint Labels"
Cohesion: 0.25
Nodes (8): Checkpoint Labels: asl100_augmented, Checkpoint Labels: asl100_small, Checkpoint Labels: asl100_transformer_v1, Checkpoint Labels: asl100_transformer_v2, Checkpoint Labels: asl100_transformer_v3, Checkpoint Labels: asl100_transformer_v4_no_weight, Checkpoint Labels: asl100_transformer_v4_repro, Checkpoint Labels: asl100_transformer_v4_weighted

### Community 15 - "ASL-300 Checkpoint Labels"
Cohesion: 0.50
Nodes (4): Checkpoint Labels: asl300_no_angles, Checkpoint Labels: asl300_transformer_regularized, Checkpoint Labels: asl300_transformer_v1, Checkpoint Labels: asl300_transformer_v4

## Knowledge Gaps
- **44 isolated node(s):** `Module`, `app.__init__ (sys.path injection)`, `app.inferencer._rebuild_model`, `MainWindow._build_ui`, `MainWindow._generate_sentence` (+39 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `LandmarkTransformer` connect `Transformer Training & Architecture` to `Desktop App Core`, `Real-time Inference Flow`, `Transformer Evaluation & Checkpoints`?**
  _High betweenness centrality (0.317) - this node is a cross-community bridge._
- **Why does `Inferencer` connect `Desktop App Core` to `Real-time Inference Flow`, `Transformer Training & Architecture`, `ASL-100 Checkpoint Labels`?**
  _High betweenness centrality (0.281) - this node is a cross-community bridge._
- **Why does `EvalDataset` connect `Transformer Evaluation & Checkpoints` to `Transformer Training & Architecture`, `Dataset Preparation Pipeline`?**
  _High betweenness centrality (0.205) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `MainWindow` (e.g. with `CameraThread` and `Inferencer`) actually correct?**
  _`MainWindow` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Are the 13 inferred relationships involving `Inferencer` (e.g. with `app.__init__ (sys.path injection)` and `CameraThread`) actually correct?**
  _`Inferencer` has 13 INFERRED edges - model-reasoned connections that need verification._
- **Are the 9 inferred relationships involving `CameraThread` (e.g. with `Inferencer` and `MainWindow`) actually correct?**
  _`CameraThread` has 9 INFERRED edges - model-reasoned connections that need verification._
- **Are the 8 inferred relationships involving `LLMThread` (e.g. with `MainWindow` and `_PredRow`) actually correct?**
  _`LLMThread` has 8 INFERRED edges - model-reasoned connections that need verification._