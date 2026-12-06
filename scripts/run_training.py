import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.evaluate import plot_ablation_curves
from src.training.train import train_and_evaluate_mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare PulmoGraph-X ablation modes.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["radiomics_only", "cnn_only", "hybrid_gat"],
        choices=["radiomics_only", "cnn_only", "hybrid_gat"],
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for training epochs.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    full_reports = {}
    mode_preds = {}

    for mode in args.modes:
        result = train_and_evaluate_mode(
            ds_cfg=ds_cfg,
            model_cfg=model_cfg,
            mode=mode,
            epochs_override=args.epochs,
            batch_size=args.batch_size,
        )
        rep = result["report"]
        ov = rep["overall"]
        hc = rep["high_confidence"]
        bl = rep.get("borderline", {})

        summary_rows.append(
            {
                "mode": mode,
                "best_epoch": result["best_epoch"],
                "test_roc_auc": ov["roc_auc"],
                "test_accuracy": ov["accuracy"],
                "test_sensitivity": ov["sensitivity"],
                "test_specificity": ov["specificity"],
                "test_f1": ov["f1"],
                "test_ece": ov["ece"],
                "mean_entropy": ov["mean_entropy"],
                "uncertain_frac": rep["uncertain_fraction"],
                "high_conf_acc": hc["accuracy"],
                "borderline_acc": bl.get("accuracy", float("nan")),
            }
        )
        full_reports[mode] = rep
        mode_preds[mode] = result["predictions"]

    ablation_df = pd.DataFrame(summary_rows)
    ablation_df.to_csv(metrics_dir / "ablation_results.csv", index=False)
    with open(metrics_dir / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(full_reports, f, indent=2)

    plot_ablation_curves(mode_preds, metrics_dir / "ablation_roc_calibration.png")

    print("\n================ ABLATION SUMMARY (TEST SET) ================")
    print(ablation_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved metrics & plots to: {metrics_dir.resolve()}")


if __name__ == "__main__":
    main()