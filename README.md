# PulmoGraph-X: A Radiomics-Guided Hybrid Graph Attention and Deep Learning Framework for Explainable Pulmonary Nodule Malignancy Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP-URL.streamlit.app)
[![CI](https://github.com/div2909/PulmoGraph-X/actions/workflows/ci.yml/badge.svg)](https://github.com/div2909/PulmoGraph-X/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c)

**PulmoGraph-X** is an explainable multimodal lung nodule malignancy triage framework fusing **2.5D ResNet-18 CT embeddings**, **train-only selected PyRadiomics**, and an **inductive GATv2 reference-bank branch** with a **CORAL 1–5 ordinal risk head** and **MC-Dropout selective deferral**.

> **Research Disclaimer:** Academic clinical decision-support prototype only—not a clinically validated or autonomous diagnostic tool.

![PulmoGraph-X Architecture](outputs/ieee_figures/fig01_pulmographx_methodology.png)

---

## Key Results (400 LIDC-IDRI Scans, N = 735 Nodules)

### 1. Five-Fold Patient-Grouped Cross-Validation (Fixed Threshold = 0.50)

| Model | Accuracy | Recall (Sens.) | F1-Score | ROC-AUC | Brier | McNemar *p* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PulmoGraph-X (Proposed)** | `0.863 ± 0.029` | **`0.840 ± 0.051`** | **`0.841 ± 0.036`** | `0.938 ± 0.021` | `0.100 ± 0.015` | — |
| CNN + Radiomics (Fusion) | `0.860 ± 0.024` | `0.815 ± 0.063` | `0.834 ± 0.028` | **`0.941 ± 0.011`** | **`0.099 ± 0.009`** | `0.8830` |
| Calibrated RBF-SVM | **`0.864 ± 0.043`** | `0.812 ± 0.059` | `0.838 ± 0.051` | `0.925 ± 0.027` | `0.104 ± 0.020` | `1.0000` |
| Radiomics-only (MLP) | `0.856 ± 0.032` | `0.825 ± 0.065` | `0.832 ± 0.039` | `0.928 ± 0.027` | `0.105 ± 0.020` | `0.6445` |
| Random Forest | `0.837 ± 0.026` | `0.787 ± 0.037` | `0.807 ± 0.030` | `0.927 ± 0.022` | `0.107 ± 0.015` | `0.0319` |
| XGBoost | `0.834 ± 0.021` | `0.784 ± 0.038` | `0.804 ± 0.017` | `0.924 ± 0.018` | `0.118 ± 0.022` | `0.0354` |
| RGGA-Net-inspired | `0.826 ± 0.040` | `0.734 ± 0.170` | `0.776 ± 0.089` | `0.927 ± 0.018` | `0.119 ± 0.022` | `0.0055` |
| CNN-only (ResNet-18) | `0.783 ± 0.047` | `0.771 ± 0.068` | `0.756 ± 0.040` | `0.845 ± 0.032` | `0.162 ± 0.028` | `< 0.0001` |

### 2. Clinical Translation, Selective Triage & Faithfulness

| Validation Axis | Cohort | Headline Result |
| :--- | :--- | :--- |
| **Zero-Leakage TCIA Pathology (5-Fold OOF)** | *N* = 53 unseen patients (12 Ben / 41 Mal) | **ROC-AUC `0.724`** `[0.563, 0.872]`, **PR-AUC `0.902`**, **F1 `0.805`**, **Precision `0.861`** |
| **CORAL 1–5 Ordinal Risk Grading** | *N* = 735 OOF nodules | **MAE `0.444`**, **Spearman ρ `0.822`**, **Within-±1 Grade Acc `96.7%`** |
| **MC-Dropout Selective Triage** | *N* = 101 held-out test nodules | **Error-Detection AUROC `0.800`**; retained acc rises **`80.2% → 91.6%`** at 70% coverage |
| **Grad-CAM++ Visual Faithfulness** | *N* = 101 held-out test nodules | **`12.1%` ROI+rim energy** vs. `4.8%` random baseline (**`2.41×`** enrichment) |
| **Inductive Graph Topology Stability** | *k* ∈ {2, 4, 6, 8, 12} | ROC-AUC delta **≤ `0.0016`** (`0.900 – 0.901`) |

---

## Multimodal Explainability

![Grad-CAM++ and SHAP](outputs/ieee_figures/fig10_gradcam_and_shap.png)

* **Spatial Saliency:** Grad-CAM++ overlays on 2.5D CT crops (`z-1, z, z+1`) with active ROI contours.
* **Tabular Attribution:** Calibrated local KernelSHAP contributions across train-only selected PyRadiomics features.
* **Relational Reasoning:** Inductive GATv2 attention ego-networks retrieving similar training reference nodules without transductive test-set leakage.

---

## Quickstart

```bash
git clone [https://github.com/div2909/PulmoGraph-X.git](https://github.com/div2909/PulmoGraph-X.git)
cd PulmoGraph-X
python -m venv .venv && source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt                    # Full local PyRadiomics: requirements-local.txt
streamlit run app/streamlit_app.py
