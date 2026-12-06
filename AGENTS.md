# AGENTS.md — PulmoGraph-X

## 1. Project Identity & Clinical Safety Boundary
- **Title:** PulmoGraph-X: A Radiomics-Guided Hybrid Graph Attention and Deep Learning Framework for Explainable Pulmonary Nodule Malignancy Prediction.
- **Purpose:** Research and clinical decision-support prototype for thoracic CT pulmonary nodule malignancy assessment (targeting LIDC-IDRI and LUNA16 workflows).
- **Safety Guardrail:** This software is a decision-support and triage aid ONLY—never an autonomous medical diagnosis system. Every UI screen, report, and README must display a clear clinical decision-support disclaimer.
- **Target Environment:** Python 3.10 or 3.11 (`conda` or `venv`), PyTorch, `torch-geometric` (PyG), `timm` / `torchvision`, `pyradiomics`, `SimpleITK`, `nibabel`, `pydicom`, `numpy`, `pandas`, `scikit-image`, `opencv-python`, `scikit-learn`, `shap`, `matplotlib`, `seaborn`, `streamlit`, `pytest`, and optional `wandb` / `mlflow` with local JSON/CSV metric logging as the default fallback.

---

## 2. Core Research Objectives & Literature-Driven Innovations
Every design decision in this repository must directly address gaps identified in recent IEEE and Springer pulmonary nodule studies:
1. **Multi-Modal Deep + Radiomics Integration (No Information Washout):**
   - Extract spatial visual embeddings via a regularized 2D / 2.5D / 3D CNN backbone (`src/models/cnn_encoder.py`) and quantitative ROI descriptors (shape, first-order intensity, GLCM, GLRLM, GLSZM, GLDM, NGTDM) via PyRadiomics (`src/radiomics/extractor.py`).
   - Fuse both modalities via gated and/or residual skip connections (`src/models/fusion.py`) so tabular radiomic cues are preserved rather than drowned out by deep embeddings.
2. **Leakage-Free Radiomics Noise & Redundancy Reduction:**
   - Perform strict **patient-grouped** train/validation/test splits (`src/datasets/splits.py`) BEFORE any preprocessing statistics, feature selection, scaling, or graph construction.
   - Fit variance filtering, collinearity pruning, LASSO and/or mRMR feature selection, and feature scalers (`src/radiomics/selector.py`) strictly on the training fold.
3. **Radiomics-Guided Graph Attention Network (GAT):**
   - Unlike fixed-weight GCNs that degrade when scaling node count or naively merging spatial and feature graphs, build PyG `Data` / `Batch` graphs (`src/models/graph_builder.py`) whose edge weights combine **radiomics feature similarity** and **spatial/feature proximity**.
   - Train a multi-head `GAT` / `GATv2` classifier (`src/models/gat_classifier.py`) with dropout, normalization, and class-imbalance-aware loss (Focal Loss and class-weighted cross-entropy in `src/training/losses.py`), exposing learned attention weights for case-level inspection.
   - Support clean ablation switches (`radiomics_only`, `cnn_only`, `hybrid_gat`) inside `src/models/pulmograph_x.py`.
4. **Segmentation Noise & Borderline-Nodule (`Malignancy ~ 3`) Stress Testing:**
   - Most prior work ignores segmentation boundary drift or drops ambiguous `malignancy == 3` nodules.
   - Implement automated **mask erosion and dilation perturbation** tests (`src/utils/perturbations.py` + `scripts/run_stress_tests.py`) comparing `radiomics_only`, `cnn_only`, and `hybrid_gat` under boundary noise.
   - Implement dedicated evaluation on **borderline/ambiguous nodules** (`malignancy_rating` around `3`, plus subsolid/hard mimics when metadata is present) alongside clear benign (`< 3`) vs. malignant (`> 3`) cohorts.
5. **Unified Multi-Modal Explainability + Predictive Uncertainty Flagging:**
   - Visual saliency alone can attend to adjacent blood vessels on difficult cases, while uncertainty without explanation leaves clinicians guessing why doubt occurred.
   - Pair **(a) Grad-CAM / Grad-CAM++** heatmaps on CT nodule patches (`src/explainability/gradcam.py`), **(b) SHAP** local and global attributions on selected radiomics features (`src/explainability/shap_explainer.py`), **(c) GAT neighbor attention** summaries (`src/explainability/graph_attention.py`), and **(d) predictive uncertainty** (MC-dropout / ensemble predictive entropy in `src/explainability/uncertainty.py`) to assign clear `"High Confidence"` vs. `"Review Recommended — High Uncertainty"` flags.

---

## 3. Repository Architecture (Maintain Exact Structure)
```text
PulmoGraph-X/
├── AGENTS.md
├── README.md
├── requirements.txt
├── configs/
│   ├── dataset_lidc.yaml          # Dataset paths, HU windowing, voxel spacing, patch size, split seed
│   ├── radiomics.yaml             # PyRadiomics feature classes, binWidth, LASSO/mRMR params
│   └── model_gat.yaml             # CNN backbone, hidden dims, GAT heads, dropout, Focal Loss, uncertainty
├── data/
│   ├── raw/                       # Raw CT scans / annotations (gitignored)
│   ├── processed/                 # Normalized patches, masks, patient-level split CSVs
│   └── radiomics/                 # Extracted & selected radiomics feature tables
├── outputs/
│   ├── checkpoints/               # Saved model weights
│   ├── metrics/                   # Ablation tables, stress-test CSV/JSON reports, ROC/calibration plots
│   └── explanations/              # Sample Grad-CAM, SHAP, and GAT attention artifacts
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── seed.py                # Deterministic seeding across Python, NumPy, PyTorch, PyG
│   │   ├── metrics.py             # ROC-AUC, Accuracy, Sensitivity/Recall, Specificity, F1, ECE, Entropy
│   │   └── perturbations.py       # Mask erosion/dilation & borderline (malignancy ~ 3) subset helpers
│   ├── datasets/
│   │   ├── ct_loader.py           # HU conversion, windowing, resampling, patch/mask loader + synthetic mode
│   │   └── splits.py              # Patient-grouped train/val/test split generator (zero leakage)
│   ├── radiomics/
│   │   ├── extractor.py           # PyRadiomics batch extraction + lightweight fallback descriptors
│   │   └── selector.py            # Variance/correlation filter, LASSO / mRMR selection, scaler
│   ├── models/
│   │   ├── cnn_encoder.py         # Regularized 2D / 2.5D / 3D CNN feature extractor
│   │   ├── fusion.py              # Radiomics + deep visual gated/residual fusion module
│   │   ├── graph_builder.py       # PyG Data/Batch graph builder with radiomics-guided edge weights
│   │   ├── gat_classifier.py      # Multi-head GAT / GATv2 classifier returning optional attention weights
│   │   └── pulmograph_x.py        # Unified model supporting radiomics_only, cnn_only, hybrid_gat
│   ├── training/
│   │   ├── losses.py              # Focal Loss & class-weighted cross-entropy
│   │   ├── train.py               # Training/validation loop, early stopping, checkpointing, metric logging
│   │   └── evaluate.py            # Test metrics, high-certainty vs. uncertain breakdown, ablation runner
│   └── explainability/
│       ├── gradcam.py             # Grad-CAM / Grad-CAM++ overlay generator for CT nodule patches
│       ├── shap_explainer.py      # SHAP feature attribution for selected radiomics features
│       ├── graph_attention.py     # Top-k GAT neighbor attention extractor & summary formatter
│       └── uncertainty.py         # Predictive entropy / MC-dropout uncertainty & review flagging
├── scripts/
│   ├── prepare_data.py            # CLI: preprocess CT patches or generate synthetic dataset + splits
│   ├── extract_radiomics.py       # CLI: extract & select radiomics features (train-fit only)
│   ├── run_training.py            # CLI: train & compare radiomics_only, cnn_only, hybrid_gat
│   └── run_stress_tests.py        # CLI: run mask erosion/dilation & borderline nodule evaluations
├── app/
│   └── streamlit_app.py           # Interactive clinical triage prototype
└── tests/
    ├── test_splits.py             # Verifies zero patient overlap across train/val/test
    ├── test_graph_builder.py      # Verifies PyG graph shapes, edge weights & attention output
    └── test_pipeline_smoke.py     # End-to-end synthetic smoke test (train -> eval -> explain)