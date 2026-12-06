from pathlib import Path
from typing import List, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch


class RadiomicsSHAPExplainer:
    """
    SHAP feature attribution explainer for selected radiomics features across
    both `radiomics_only` and `hybrid_gat` PulmoGraph-X models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        feature_names: List[str],
        background_radiomics: np.ndarray,
        device: Optional[torch.device] = None,
        max_background: int = 30,
    ):
        if model.mode == "cnn_only":
            raise RuntimeError("Radiomics SHAP is not applicable to mode='cnn_only'.")

        self.model = model
        self.feature_names = list(feature_names)
        self.device = device or next(model.parameters()).device

        bg = np.asarray(background_radiomics, dtype=np.float32)
        if len(bg) > max_background:
            idx = np.linspace(0, len(bg) - 1, max_background, dtype=int)
            bg = bg[idx]
        self.background = bg

    @torch.no_grad()
    def _build_local_predict_fn(
        self,
        patches: torch.Tensor,
        cohort_radiomics: torch.Tensor,
        coords: Optional[torch.Tensor],
        target_idx: int,
    ):
        """
        Build a fast tabular prediction wrapper f(X_rad) -> P(malignant) for nodule `target_idx`.
        For hybrid_gat, precomputes CNN embeddings once so KernelExplainer runs rapidly on CPU.
        """
        self.model.eval()
        rad_base = cohort_radiomics.to(self.device)
        coords_d = coords.to(self.device) if coords is not None else None

        if self.model.mode == "radiomics_only":
            def predict_rad_only(x_np: np.ndarray) -> np.ndarray:
                x_t = torch.tensor(x_np, dtype=torch.float32, device=self.device)
                logits = self.model(None, x_t, None, return_details=False)["logits"]
                return torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

            return predict_rad_only

        # Precompute visual embeddings once for the fixed CT cohort
        cnn_emb = self.model.cnn_encoder(patches.to(self.device))
        spatial_feat = torch.cat([coords_d.float(), cnn_emb.detach()], dim=-1) if coords_d is not None else cnn_emb.detach()

        def predict_hybrid(x_np: np.ndarray) -> np.ndarray:
            probs_out = []
            for row in x_np:
                rad_mod = rad_base.clone()
                rad_mod[target_idx] = torch.tensor(row, dtype=torch.float32, device=self.device)
                fused_x, _ = self.model.fusion(cnn_emb, rad_mod)
                graph = self.model.graph_builder.build(
                    node_features=fused_x,
                    radiomics_features=rad_mod,
                    spatial_features=spatial_feat,
                )
                logits, _ = self.model.gat(
                    graph.x,
                    graph.edge_index,
                    graph.edge_attr,
                    return_attention_weights=False,
                )
                p_mal = torch.softmax(logits[target_idx], dim=-1)[1].item()
                probs_out.append(p_mal)
            return np.asarray(probs_out, dtype=np.float64)

        return predict_hybrid

    def explain_local(
        self,
        patches: torch.Tensor,
        cohort_radiomics: torch.Tensor,
        coords: Optional[torch.Tensor],
        target_idx: int,
        nsamples: int = 80,
    ) -> Tuple[pd.DataFrame, float]:
        """
        Compute local SHAP attributions for `target_idx`.
        Returns (DataFrame sorted by |shap_value|, expected_base_value).
        """
        predict_fn = self._build_local_predict_fn(patches, cohort_radiomics, coords, target_idx)
        explainer = shap.KernelExplainer(predict_fn, self.background)

        x_target = cohort_radiomics[target_idx : target_idx + 1].cpu().numpy()
        shap_vals = explainer.shap_values(x_target, nsamples=nsamples, silent=True)
        shap_arr = np.asarray(shap_vals).reshape(-1)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "scaled_value": x_target.reshape(-1),
                "shap_value": shap_arr,
                "abs_shap": np.abs(shap_arr),
            }
        ).sort_values("abs_shap", ascending=False).reset_index(drop=True)
        return df, base_val

    def explain_global(
        self,
        patches: torch.Tensor,
        cohort_radiomics: torch.Tensor,
        coords: Optional[torch.Tensor],
        max_samples: int = 12,
        nsamples: int = 60,
    ) -> pd.DataFrame:
        """Aggregate mean(|SHAP|) across up to `max_samples` cohort nodules."""
        n = min(len(cohort_radiomics), max_samples)
        indices = np.linspace(0, len(cohort_radiomics) - 1, n, dtype=int)

        all_abs = []
        for idx in indices:
            local_df, _ = self.explain_local(patches, cohort_radiomics, coords, int(idx), nsamples=nsamples)
            local_df = local_df.set_index("feature").loc[self.feature_names]
            all_abs.append(local_df["abs_shap"].values)

        mean_abs = np.mean(np.stack(all_abs, axis=0), axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )


def save_local_shap_plot(
    shap_df: pd.DataFrame,
    output_path: Path,
    top_k: int = 10,
    title: str = "Local SHAP Radiomics Attributions",
) -> None:
    """Save horizontal bar chart of top-k positive (malignant) / negative (benign) SHAP drivers."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_df = shap_df.head(top_k).iloc[::-1]
    colors = ["#d9534f" if v >= 0 else "#2b7bba" for v in top_df["shap_value"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top_df["feature"], top_df["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP Contribution to P(Malignant)  [Red: ↑ Risk | Blue: ↓ Risk]")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)