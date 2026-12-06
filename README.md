# PulmoGraph-X

**A Radiomics-Guided Hybrid Graph Attention and Deep Learning Framework for Explainable Pulmonary Nodule Malignancy Prediction**

> **Clinical Safety Disclaimer:** PulmoGraph-X is a research and clinical decision-support / triage prototype **ONLY**—never an autonomous medical diagnosis system. Outputs must always be reviewed by qualified clinicians alongside standard diagnostic guidelines.

---

## System Pipeline

```text
+-----------------------+       +----------------------------------------+
| CT Patch (2D / 2.5D)  |------>| Regularized CNN Encoder (ResNet18/VGG) |----+
+-----------------------+       +----------------------------------------+    |
                                                                              v
                                                                 +-------------------------+
+-----------------------+       +----------------------------+   |  Gated Residual Fusion  |
| ROI Segmentation Mask |------>| PyRadiomics + Train-Only   |-->| (Preserves Radiomics)   |
+-----------------------+       | LASSO/mRMR Selection       |   +-------------------------+
                                +----------------------------+                |
                                               |                              v
                                               |                 +-------------------------+
                                               +---Edge Weight-->| Radiomics-Guided PyG    |
                                               (Sim_rad + Prox)  | Graph + Multi-Head GATv2|
                                                                 +-------------------------+
                                                                              |
                +-------------------------------------------------------------+
                v                                                             v
+-------------------------------+                             +-------------------------------+
| Prediction + MC-Dropout       |                             | Multi-Modal Explanations      |
| Entropy -> Triage Flag        |                             | Grad-CAM++ | SHAP | GAT Attn  |
+-------------------------------+                             +-------------------------------+