from pathlib import Path
from typing import Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import RobustScaler, StandardScaler


class RadiomicsFeatureSelector:
    """
    Leakage-free radiomics preprocessing and feature selection pipeline.
    Strictly fit on training split ONLY; transform applied to val/test/inference.
    """

    def __init__(self, cfg: Dict):
        sel_cfg = cfg.get("selection", cfg)
        self.variance_threshold = float(sel_cfg.get("variance_threshold", 1e-5))
        self.correlation_threshold = float(sel_cfg.get("correlation_threshold", 0.92))
        self.method = str(sel_cfg.get("method", "lasso_mrmr")).lower()
        self.max_features = int(sel_cfg.get("max_features", 24))
        self.lasso_cv = int(sel_cfg.get("lasso_cv", 5))
        self.lasso_max_iter = int(sel_cfg.get("lasso_max_iter", 5000))
        self.scaler_type = str(sel_cfg.get("scaler", "robust")).lower()
        self.random_state = int(sel_cfg.get("random_state", 42))

        self.input_columns_: List[str] = []
        self.medians_: Optional[pd.Series] = None
        self.selected_features_: List[str] = []
        self.scaler_ = None
        self.feature_scores_: Dict[str, float] = {}

    def _clean_frame(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = df.copy().replace([np.inf, -np.inf], np.nan)
        if fit:
            self.input_columns_ = list(X.columns)
            self.medians_ = X.median().fillna(0.0)
        else:
            X = X.reindex(columns=self.input_columns_)
        return X.fillna(self.medians_).astype(np.float64)

    def _prune_collinear(self, X: pd.DataFrame, mi_scores: np.ndarray) -> List[str]:
        """Drop highly correlated redundant features, retaining higher-MI features."""
        cols = list(X.columns)
        if len(cols) <= 1:
            return cols

        corr = X.corr().abs().fillna(0.0).values
        mi_map = {col: float(score) for col, score in zip(cols, mi_scores)}
        # Sort columns from highest MI to lowest so stronger predictors are kept first
        ordered_idx = sorted(range(len(cols)), key=lambda i: mi_map[cols[i]], reverse=True)

        kept_idx: List[int] = []
        for idx in ordered_idx:
            is_redundant = any(corr[idx, k] > self.correlation_threshold for k in kept_idx)
            if not is_redundant:
                kept_idx.append(idx)

        return [cols[i] for i in kept_idx]

    def _mrmr_select(self, X: pd.DataFrame, y: np.ndarray, k: int) -> List[str]:
        """Greedy Maximum Relevance - Minimum Redundancy (mRMR) feature selection."""
        cols = list(X.columns)
        k = min(k, len(cols))
        if k == 0:
            return []

        mi = mutual_info_classif(X.values, y, random_state=self.random_state)
        corr = X.corr().abs().fillna(0.0)

        selected: List[str] = []
        remaining = list(cols)
        mi_series = pd.Series(mi, index=cols)

        # First feature: highest mutual information with target
        first = mi_series.idxmax()
        selected.append(first)
        remaining.remove(first)

        while len(selected) < k and remaining:
            best_feat = None
            best_score = -np.inf
            for feat in remaining:
                relevance = float(mi_series[feat])
                redundancy = float(corr.loc[feat, selected].mean())
                score = relevance - redundancy
                if score > best_score:
                    best_score = score
                    best_feat = feat
            selected.append(best_feat)
            remaining.remove(best_feat)

        return selected

    def _lasso_scores(self, X_scaled: np.ndarray, y: np.ndarray, cols: List[str]) -> pd.Series:
        """Fit L1-penalized logistic regression (LASSO) and return |coef| importance."""
        n_min_class = int(np.min(np.bincount(y.astype(int))))
        cv_folds = max(2, min(self.lasso_cv, n_min_class))
        clf = LogisticRegressionCV(
            Cs=10,
            cv=cv_folds,
            l1_ratios=(1,),
            solver="liblinear",
            max_iter=self.lasso_max_iter,
            random_state=self.random_state,
            scoring="roc_auc",
            use_legacy_attributes=True,
        )
        clf.fit(X_scaled, y)
        coefs = np.abs(clf.coef_.ravel())
        return pd.Series(coefs, index=cols)

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "RadiomicsFeatureSelector":
        y = np.asarray(y_train, dtype=np.int64)
        X = self._clean_frame(X_train, fit=True)

        # 1. Variance filter
        vt = VarianceThreshold(threshold=self.variance_threshold)
        vt.fit(X.values)
        var_cols = [c for c, keep in zip(X.columns, vt.get_support()) if keep]
        if not var_cols:
            var_cols = list(X.columns)
        X = X[var_cols]

        # 2. Collinearity pruning guided by train-only Mutual Information
        mi_scores = mutual_info_classif(X.values, y, random_state=self.random_state)
        pruned_cols = self._prune_collinear(X, mi_scores)
        X = X[pruned_cols]

        # 3. Temporary scaling on pruned candidate set for LASSO
        temp_scaler = RobustScaler() if self.scaler_type == "robust" else StandardScaler()
        X_scaled = temp_scaler.fit_transform(X.values)
        k = min(self.max_features, X.shape[1])

        if self.method == "lasso":
            l1 = self._lasso_scores(X_scaled, y, pruned_cols)
            non_zero = l1[l1 > 1e-6].sort_values(ascending=False)
            selected = list(non_zero.index[:k])
            if len(selected) < min(8, k):
                # Fallback top-k by MI if L1 over-shrank on small dataset
                mi_rank = pd.Series(
                    mutual_info_classif(X.values, y, random_state=self.random_state),
                    index=pruned_cols,
                ).sort_values(ascending=False)
                for c in mi_rank.index:
                    if c not in selected:
                        selected.append(c)
                    if len(selected) >= k:
                        break
            self.feature_scores_ = {c: float(l1.get(c, 0.0)) for c in selected}

        elif self.method == "mrmr":
            selected = self._mrmr_select(X, y, k=k)
            mi_map = pd.Series(
                mutual_info_classif(X[selected].values, y, random_state=self.random_state),
                index=selected,
            )
            self.feature_scores_ = {c: float(mi_map[c]) for c in selected}

        else:  # "lasso_mrmr" hybrid: keep L1-relevant pool, then rank via mRMR
            l1 = self._lasso_scores(X_scaled, y, pruned_cols)
            mrmr_ranked = self._mrmr_select(X, y, k=min(len(pruned_cols), max(k * 2, k)))
            mi_all = pd.Series(
                mutual_info_classif(X.values, y, random_state=self.random_state),
                index=pruned_cols,
            )
            # Combine normalized L1 magnitude and mRMR order
            l1_norm = l1 / max(float(l1.max()), 1e-8)
            mrmr_bonus = {c: 1.0 - (idx / max(len(mrmr_ranked), 1)) for idx, c in enumerate(mrmr_ranked)}
            combined = {
                c: 0.55 * float(l1_norm.get(c, 0.0)) + 0.45 * float(mrmr_bonus.get(c, 0.0)) + 0.05 * float(mi_all[c])
                for c in pruned_cols
            }
            selected = sorted(pruned_cols, key=lambda c: combined[c], reverse=True)[:k]
            self.feature_scores_ = {c: float(combined[c]) for c in selected}

        self.selected_features_ = selected

        # 4. Fit final scaler strictly on the selected training features
        self.scaler_ = RobustScaler() if self.scaler_type == "robust" else StandardScaler()
        self.scaler_.fit(X[self.selected_features_].values)
        return self

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_features_ or self.scaler_ is None:
            raise RuntimeError("Selector must be fitted before calling transform().")
        X = self._clean_frame(X_df, fit=False)
        scaled = self.scaler_.transform(X[self.selected_features_].values)
        return pd.DataFrame(scaled, columns=self.selected_features_, index=X_df.index)

    def fit_transform(self, X_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
        self.fit(X_train, y_train)
        return self.transform(X_train)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "RadiomicsFeatureSelector":
        return joblib.load(path)