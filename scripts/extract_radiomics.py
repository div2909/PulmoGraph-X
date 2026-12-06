import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract radiomics & fit train-only feature selector.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--radiomics-config", type=str, default="configs/radiomics.yaml")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.radiomics_config, "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)

    seed_everything(int(ds_cfg["splits"]["seed"]))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_dir = Path(ds_cfg["dataset"]["radiomics_dir"])
    radiomics_dir.mkdir(parents=True, exist_ok=True)

    splits_df = pd.read_csv(processed_dir / "splits_all.csv")

    # 1. Extract raw radiomics per nodule
    extractor = RadiomicsExtractor(rad_cfg)
    raw_feats_df = extractor.extract_dataset(splits_df, processed_dir)
    raw_feats_df.to_csv(radiomics_dir / "radiomics_raw.csv", index=False)

    # Merge split + label metadata for train-only fitting
    merged = splits_df[["nodule_id", "patient_id", "split", "label"]].merge(
        raw_feats_df, on=["nodule_id", "patient_id"], how="inner"
    )
    feature_cols = [c for c in raw_feats_df.columns if c not in ("nodule_id", "patient_id")]

    train_mask = merged["split"] == "train"
    X_train = merged.loc[train_mask, feature_cols]
    y_train = merged.loc[train_mask, "label"].values

    # 2. Fit selector STRICTLY on train split
    selector = RadiomicsFeatureSelector(rad_cfg)
    selector.fit(X_train, y_train)
    selector.save(radiomics_dir / "radiomics_selector.joblib")

    # 3. Transform all splits using frozen train statistics
    selected_scaled = selector.transform(merged[feature_cols])
    out_df = pd.concat(
        [merged[["nodule_id", "patient_id", "split", "label"]].reset_index(drop=True), selected_scaled.reset_index(drop=True)],
        axis=1,
    )
    out_df.to_csv(radiomics_dir / "radiomics_selected.csv", index=False)

    summary = {
        "backend": extractor.backend,
        "raw_feature_count": len(feature_cols),
        "selected_feature_count": len(selector.selected_features_),
        "selected_features": selector.selected_features_,
        "feature_scores": selector.feature_scores_,
    }
    with open(radiomics_dir / "radiomics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[extract_radiomics] Backend={extractor.backend} | "
        f"Raw features={len(feature_cols)} -> Selected={len(selector.selected_features_)}"
    )
    print(f"[extract_radiomics] Top 5 selected: {selector.selected_features_[:5]}")


if __name__ == "__main__":
    main()