#!/usr/bin/env python3
"""
Leakage-free employee attrition pipeline with robust theory-driven features,
imbalance-aware modelling, calibration, ablation, explainability, and fairness checks.

Example:
    python revised_leakage_free_turnover_pipeline.py --data RawDataset.csv --out outputs
    python revised_leakage_free_turnover_pipeline.py --data RawDataset.csv --out outputs --quick

Primary design choices:
    - Uses PR-AUC / average precision for model selection.
    - Uses class weighting as the primary imbalance-aware training strategy.
    - Treats SMOTE-Tomek and SMOTENC as robustness comparisons, not as defaults.
    - Computes role/pay/education peer statistics only inside fit(), so they are fold-safe.
    - Selects thresholds using out-of-fold training probabilities, not test labels.
    - Calibrates probabilities and reports Brier score and expected calibration error.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FactorAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
except Exception:  # pragma: no cover
    BalancedRandomForestClassifier = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover
    CatBoostClassifier = None

warnings.filterwarnings("ignore")

TARGET_COL = "Attrition"
RANDOM_STATE = 42
N_REPEATS = 10
N_BOOTSTRAP = 1000
OUTPUT_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# Command-line interface and output helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-free employee attrition pipeline with robust composites."
    )
    parser.add_argument("--data", type=str, default="RawDataset.csv", help="Path to input CSV file")
    parser.add_argument("--out", type=str, default="outputs", help="Directory for outputs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--quick", action="store_true", help="Run a shorter version for testing")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP outputs")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation study")
    parser.add_argument("--skip-imbalance", action="store_true", help="Skip imbalance strategy comparison")
    parser.add_argument("--skip-ensemble", action="store_true", help="Skip the soft-voting ensemble (LR + SVM + CatBoost)")
    parser.add_argument(
        "--final-model",
        type=str,
        default="LR",
        help="Model for calibration-based, explanation, risk-band and subgroup analyses: a model name (default LR, "
             "designated as the interpretable final model) or 'auto' for the single model with the highest CV PR-AUC",
    )
    parser.add_argument(
        "--feature-mode",
        type=str,
        default="substitution",
        choices=["raw", "pruned", "additive", "substitution", "robust", "engineered_only", "constituent_removed"],
        help="Feature regime used for the main model comparison",
    )
    return parser.parse_args()


def set_runtime_globals(args: argparse.Namespace) -> None:
    global RANDOM_STATE, N_REPEATS, N_BOOTSTRAP, OUTPUT_DIR
    RANDOM_STATE = int(args.seed)
    N_REPEATS = 2 if args.quick else 10
    N_BOOTSTRAP = 200 if args.quick else 1000
    OUTPUT_DIR = Path(args.out)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, filename: str, index: bool = False) -> None:
    df.to_csv(OUTPUT_DIR / filename, index=index)


def save_fig(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: Iterable[int], y_prob: Iterable[float], n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower = bins[i]
        upper = bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)
        if not np.any(mask):
            continue
        bin_accuracy = np.mean(y_true[mask])
        bin_confidence = np.mean(y_prob[mask])
        bin_weight = np.sum(mask) / len(y_true)
        ece += bin_weight * abs(bin_accuracy - bin_confidence)
    return float(ece)


def metric_row(model_name: str, y_true: Iterable[int], y_prob: Iterable[float], threshold: float = 0.50) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "Model": model_name,
        "Threshold": float(threshold),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "ROC_AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Brier_Score": brier_score_loss(y_true, y_prob),
        "ECE": expected_calibration_error(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


def decision_curve_net_benefit(y_true: Iterable[int], y_prob: Iterable[float], thresholds: Iterable[float]) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)
    prevalence = float(np.mean(y_true))
    rows = []

    for pt in thresholds:
        if pt <= 0 or pt >= 1:
            continue
        y_pred = (y_prob >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        net_benefit = (tp / n) - (fp / n) * (pt / (1 - pt))
        rows.append({
            "Threshold": pt,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Flagged_Share": (tp + fp) / n,
            "Leavers_Captured": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
            "Net_Benefit": net_benefit,
            # Reference strategies: flag every employee, or flag none (net benefit = 0).
            "Net_Benefit_Treat_All": prevalence - (1 - prevalence) * (pt / (1 - pt)),
            "Net_Benefit_Treat_None": 0.0,
        })
    return pd.DataFrame(rows)


def wilson_interval(successes: float, n: float, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0 or pd.isna(successes):
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def corrected_resampled_ttest(diffs: Iterable[float], test_train_ratio: float) -> Tuple[float, float]:
    """Nadeau and Bengio (2003) corrected repeated-CV t-test for paired fold-level differences."""
    t_stat, p_value, _, _ = corrected_resampled_test_ci(diffs, test_train_ratio)
    return t_stat, p_value


def corrected_resampled_test_ci(diffs: Iterable[float], test_train_ratio: float, level: float = 0.95) -> Tuple[float, float, float, float]:
    """Corrected resampled t statistic, p value, and confidence interval for the mean paired difference."""
    from scipy import stats

    diffs = np.asarray(list(diffs), dtype=float)
    k = len(diffs)
    if k < 2 or np.var(diffs, ddof=1) == 0:
        return np.nan, np.nan, np.nan, np.nan
    se = np.sqrt((1.0 / k + test_train_ratio) * np.var(diffs, ddof=1))
    t_stat = float(np.mean(diffs) / se)
    half = float(stats.t.ppf(0.5 + level / 2, df=k - 1) * se)
    return t_stat, float(2 * stats.t.sf(abs(t_stat), df=k - 1)), float(np.mean(diffs) - half), float(np.mean(diffs) + half)


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def cronbach_alpha(df_items: pd.DataFrame) -> float:
    items = df_items.dropna().astype(float)
    k = items.shape[1]
    if k < 2 or len(items) < 3:
        return np.nan
    item_var = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return float((k / (k - 1)) * (1 - item_var / total_var))


def mcdonald_omega_approx(df_items: pd.DataFrame) -> float:
    items = df_items.dropna().astype(float)
    if items.shape[1] < 2 or len(items) < 3:
        return np.nan
    scaled = StandardScaler().fit_transform(items)
    fa = FactorAnalysis(n_components=1, random_state=RANDOM_STATE)
    fa.fit(scaled)
    loadings = fa.components_[0]
    uniqueness = fa.noise_variance_
    numerator = np.square(np.sum(loadings))
    denominator = numerator + np.sum(uniqueness)
    return float(numerator / denominator) if denominator > 0 else np.nan


def bootstrap_metric_ci(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    metric_fn,
    n_bootstrap: Optional[int] = None,
    random_state: Optional[int] = None,
) -> Tuple[float, float, float]:
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP
    if random_state is None:
        random_state = RANDOM_STATE

    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    values = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(metric_fn(y_true[idx], y_prob[idx]))

    if not values:
        return np.nan, np.nan, np.nan
    arr = np.asarray(values)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def paired_bootstrap_diff(
    y_true: Iterable[int],
    y_prob_a: Iterable[float],
    y_prob_b: Iterable[float],
    metric_fn,
    n_bootstrap: Optional[int] = None,
    random_state: Optional[int] = None,
) -> Dict[str, float]:
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP
    if random_state is None:
        random_state = RANDOM_STATE

    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true).astype(int)
    y_prob_a = np.asarray(y_prob_a).astype(float)
    y_prob_b = np.asarray(y_prob_b).astype(float)
    diffs = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric_fn(y_true[idx], y_prob_a[idx]) - metric_fn(y_true[idx], y_prob_b[idx]))

    if not diffs:
        return {"Mean_Diff": np.nan, "CI_Low": np.nan, "CI_High": np.nan, "Approx_P": np.nan}
    arr = np.asarray(diffs)
    p_value = 2 * min(np.mean(arr <= 0), np.mean(arr >= 0))
    return {
        "Mean_Diff": float(np.mean(arr)),
        "CI_Low": float(np.percentile(arr, 2.5)),
        "CI_High": float(np.percentile(arr, 97.5)),
        "Approx_P": float(min(p_value, 1.0)),
    }


# DeLong implementation for paired ROC-AUC testing.
def compute_midrank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    order = np.argsort(x)
    sorted_x = x[order]
    midranks = np.zeros(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x), dtype=float)
    out[order] = midranks
    return out


def fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, np.atleast_2d(delong_cov)


def delong_roc_test(y_true: Iterable[int], pred_a: Iterable[float], pred_b: Iterable[float]) -> Tuple[float, float, float]:
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(float)
    pred_b = np.asarray(pred_b).astype(float)

    order = np.argsort(-y_true)
    label_1_count = int(np.sum(y_true))
    if label_1_count == 0 or label_1_count == len(y_true):
        return np.nan, np.nan, np.nan

    predictions = np.vstack((pred_a, pred_b))[:, order]
    aucs, covariance = fast_delong(predictions, label_1_count)
    diff = aucs[0] - aucs[1]
    variance = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
    if variance <= 0:
        return float(diff), np.nan, np.nan

    z_score = diff / np.sqrt(variance)
    p_value = math.erfc(abs(z_score) / np.sqrt(2.0))
    return float(diff), float(z_score), float(p_value)


# ---------------------------------------------------------------------------
# Robust leakage-free theory-driven feature engineering
# ---------------------------------------------------------------------------

class CompositeFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-safe feature engineering.

    Group statistics such as role-level education and income medians are learned only
    in fit(). Therefore, when this transformer is inside GridSearchCV or cross-validation,
    those statistics are learned from the training fold only.

    Supported modes:
        raw: adds then removes composites, keeping original variables.
        pruned: same as raw after low-information columns are removed in load_clean_data().
        additive: keeps originals and adds composites.
        substitution: adds composites and removes constituent raw variables.
        robust: same as substitution with winsorisation when robust=True.
        engineered_only: keeps composites plus essential controls.
        constituent_removed: removes constituent raw variables and removes composites.
    """

    def __init__(
        self,
        mode: str = "substitution",
        robust: bool = True,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
        pay_variant: str = "median_ratio",  # median_ratio, mad_z, quantile_rank
        satisfaction_variant: str = "average",  # average, factor
        min_group_size: int = 5,
    ):
        self.mode = mode
        self.robust = robust
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.pay_variant = pay_variant
        self.satisfaction_variant = satisfaction_variant
        self.min_group_size = min_group_size

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        X = X.copy()

        self.composite_cols_ = self._composite_cols()
        self.numeric_composite_cols_ = [
            "EducationRoleFitDeviation",
            "JobMobilityRate",
            "EarlyCareer",
            "RolePayFit",
            "PromotionStagnation",
            "TooEarlyForPlateau",
            "SatisfactionIndex",
        ]

        self.global_education_median_ = 0.0
        self.global_income_median_ = 1.0
        self.global_income_mad_ = 1.0
        self.global_income_values_ = np.array([1.0])

        self.education_median_by_role_level_ = None
        self.education_median_by_role_ = None
        self.education_group_size_by_role_level_ = None

        self.income_median_by_role_level_ = None
        self.income_median_by_role_ = None
        self.income_mad_by_role_level_ = None
        self.income_values_by_role_level_ = {}
        self.income_values_by_role_ = {}
        self.income_group_size_by_role_level_ = None

        self.satisfaction_cols_ = [
            c for c in [
                "EnvironmentSatisfaction",
                "JobSatisfaction",
                "RelationshipSatisfaction",
            ] if c in X.columns
        ]
        self.satisfaction_medians_ = pd.Series(dtype=float)
        self.satisfaction_scaler_ = None
        self.satisfaction_factor_ = None

        if {"Education", "JobRole", "JobLevel"}.issubset(X.columns):
            self.global_education_median_ = float(X["Education"].median())
            self.education_median_by_role_level_ = X.groupby(["JobRole", "JobLevel"])["Education"].median()
            self.education_median_by_role_ = X.groupby("JobRole")["Education"].median()
            self.education_group_size_by_role_level_ = X.groupby(["JobRole", "JobLevel"])["Education"].size()

        if {"MonthlyIncome", "JobRole", "JobLevel"}.issubset(X.columns):
            income_grouped = X.groupby(["JobRole", "JobLevel"])["MonthlyIncome"]
            role_grouped = X.groupby("JobRole")["MonthlyIncome"]
            self.income_median_by_role_level_ = income_grouped.median()
            self.income_median_by_role_ = role_grouped.median()
            self.income_mad_by_role_level_ = income_grouped.apply(self._mad)
            self.income_group_size_by_role_level_ = income_grouped.size()
            self.global_income_median_ = float(X["MonthlyIncome"].median())
            self.global_income_mad_ = self._mad(X["MonthlyIncome"])
            self.global_income_values_ = np.sort(X["MonthlyIncome"].dropna().to_numpy(dtype=float))
            if len(self.global_income_values_) == 0:
                self.global_income_values_ = np.array([self.global_income_median_])
            self.income_values_by_role_level_ = {
                key: np.sort(values.dropna().to_numpy(dtype=float))
                for key, values in income_grouped
            }
            self.income_values_by_role_ = {
                key: np.sort(values.dropna().to_numpy(dtype=float))
                for key, values in role_grouped
            }

        if len(self.satisfaction_cols_) > 0:
            sat = X[self.satisfaction_cols_].astype(float)
            self.satisfaction_medians_ = sat.median()

        if self.satisfaction_variant == "factor" and len(self.satisfaction_cols_) >= 2:
            sat = X[self.satisfaction_cols_].astype(float).fillna(self.satisfaction_medians_)
            self.satisfaction_scaler_ = StandardScaler()
            sat_scaled = self.satisfaction_scaler_.fit_transform(sat)
            self.satisfaction_factor_ = FactorAnalysis(n_components=1, random_state=RANDOM_STATE)
            self.satisfaction_factor_.fit(sat_scaled)

        preview = self._add_composites(X)
        self.clip_bounds_ = {}
        if self.robust:
            for col in self.numeric_composite_cols_:
                if col in preview.columns and pd.api.types.is_numeric_dtype(preview[col]):
                    self.clip_bounds_[col] = (
                        float(preview[col].quantile(self.lower_q)),
                        float(preview[col].quantile(self.upper_q)),
                    )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._add_composites(X.copy())

        if self.robust:
            for col, (lower, upper) in self.clip_bounds_.items():
                if col in X.columns:
                    X[col] = X[col].clip(lower, upper)

        if self.mode in {"substitution", "robust"}:
            X = self._drop_constituents(X)

        elif self.mode == "engineered_only":
            essential_controls = [
                "Age", "Gender", "Department", "JobRole", "MaritalStatus",
                "EducationField", "BusinessTravel", "OverTime",
            ]
            keep_cols = [c for c in self.composite_cols_ + essential_controls if c in X.columns]
            X = X[keep_cols]

        elif self.mode in {"raw", "pruned"}:
            X = X.drop(columns=[c for c in self.composite_cols_ if c in X.columns])

        elif self.mode == "constituent_removed":
            X = self._drop_constituents(X)
            X = X.drop(columns=[c for c in self.composite_cols_ if c in X.columns])

        elif self.mode == "additive":
            pass

        else:
            raise ValueError(f"Unknown feature mode: {self.mode}")

        return X

    @staticmethod
    def _composite_cols() -> List[str]:
        return [
            "EducationRoleFitDeviation",
            "JobMobilityRate",
            "EarlyCareer",
            "RolePayFit",
            "PromotionStagnation",
            "PromotionPlateauGroup",
            "TooEarlyForPlateau",
            "SatisfactionIndex",
        ]

    @staticmethod
    def _mad(values: Iterable[float]) -> float:
        arr = pd.Series(np.asarray(list(values), dtype=float)).dropna()
        if arr.empty:
            return 1.0
        med = arr.median()
        mad = np.median(np.abs(arr - med))
        return float(mad) if mad > 0 else 1.0

    @staticmethod
    def _drop_constituents(X: pd.DataFrame) -> pd.DataFrame:
        constituent_cols = [
            "Education",
            "JobLevel",
            "NumCompaniesWorked",
            "TotalWorkingYears",
            "MonthlyIncome",
            "YearsSinceLastPromotion",
            "YearsAtCompany",
            "EnvironmentSatisfaction",
            "JobSatisfaction",
            "RelationshipSatisfaction",
        ]
        return X.drop(columns=[c for c in constituent_cols if c in X.columns])

    def _map_group_median(
        self,
        X: pd.DataFrame,
        medians: Optional[pd.Series],
        fallback: float,
        group_sizes: Optional[pd.Series] = None,
        role_medians: Optional[pd.Series] = None,
    ) -> pd.Series:
        if medians is None or not {"JobRole", "JobLevel"}.issubset(X.columns):
            return pd.Series(float(fallback), index=X.index)

        keys = list(zip(X["JobRole"], X["JobLevel"]))
        mapped = pd.Series(keys, index=X.index).map(medians.to_dict()).astype("float64")

        if group_sizes is not None:
            sizes = pd.Series(keys, index=X.index).map(group_sizes.to_dict()).fillna(0)
            mapped = mapped.where(sizes >= self.min_group_size, np.nan)

        if role_medians is not None and "JobRole" in X.columns:
            role_fallback = X["JobRole"].map(role_medians.to_dict()).astype("float64")
            mapped = mapped.fillna(role_fallback)

        return mapped.fillna(float(fallback))

    def _map_group_mad(self, X: pd.DataFrame) -> pd.Series:
        if self.income_mad_by_role_level_ is None or not {"JobRole", "JobLevel"}.issubset(X.columns):
            return pd.Series(float(self.global_income_mad_), index=X.index)
        keys = list(zip(X["JobRole"], X["JobLevel"]))
        mapped = pd.Series(keys, index=X.index).map(self.income_mad_by_role_level_.to_dict()).astype("float64")
        return mapped.fillna(float(self.global_income_mad_)).replace({0: 1.0})

    def _income_quantile_rank(self, X: pd.DataFrame) -> pd.Series:
        ranks = []
        for _, row in X.iterrows():
            role = row.get("JobRole")
            level = row.get("JobLevel")
            income = row.get("MonthlyIncome", np.nan)
            values = self.income_values_by_role_level_.get((role, level))
            if values is None or len(values) < self.min_group_size:
                values = self.income_values_by_role_.get(role, self.global_income_values_)
            if values is None or len(values) == 0 or pd.isna(income):
                ranks.append(0.5)
            else:
                ranks.append(np.searchsorted(values, income, side="right") / max(len(values), 1))
        return pd.Series(ranks, index=X.index, dtype="float64")

    def _satisfaction_index(self, X: pd.DataFrame) -> pd.Series:
        if len(self.satisfaction_cols_) == 0:
            return pd.Series(0.0, index=X.index)

        sat = X[self.satisfaction_cols_].astype(float).copy()
        sat = sat.fillna(self.satisfaction_medians_)

        if self.satisfaction_variant == "factor" and self.satisfaction_factor_ is not None and self.satisfaction_scaler_ is not None:
            sat_scaled = self.satisfaction_scaler_.transform(sat)
            factor_score = self.satisfaction_factor_.transform(sat_scaled).ravel()
            return pd.Series(factor_score, index=X.index, dtype="float64")

        return sat.mean(axis=1)

    def _add_composites(self, X: pd.DataFrame) -> pd.DataFrame:
        # EF1: Education-role fit deviation. Avoids ratio of ordinal variables.
        if {"Education", "JobRole", "JobLevel"}.issubset(X.columns) and self.education_median_by_role_level_ is not None:
            med_education = self._map_group_median(
                X,
                self.education_median_by_role_level_,
                self.global_education_median_,
                group_sizes=self.education_group_size_by_role_level_,
                role_medians=self.education_median_by_role_,
            )
            X["EducationRoleFitDeviation"] = X["Education"].astype(float) - med_education
        else:
            X["EducationRoleFitDeviation"] = 0.0

        # EF2: Smoothed job mobility rate plus early-career flag.
        if {"NumCompaniesWorked", "TotalWorkingYears"}.issubset(X.columns):
            total_years = X["TotalWorkingYears"].astype(float).clip(lower=0)
            num_companies = X["NumCompaniesWorked"].astype(float).clip(lower=0)
            X["JobMobilityRate"] = (num_companies + 0.5) / (total_years + 1.0)
            X["EarlyCareer"] = (total_years <= 2).astype(int)
        else:
            X["JobMobilityRate"] = 0.0
            X["EarlyCareer"] = 0

        # EF3: Robust role pay fit. Group statistics are fit-fold only.
        if {"MonthlyIncome", "JobRole", "JobLevel"}.issubset(X.columns) and self.income_median_by_role_level_ is not None:
            med_income = self._map_group_median(
                X,
                self.income_median_by_role_level_,
                self.global_income_median_,
                group_sizes=self.income_group_size_by_role_level_,
                role_medians=self.income_median_by_role_,
            ).replace({0: np.nan})
            monthly_income = X["MonthlyIncome"].astype(float)
            if self.pay_variant == "mad_z":
                mad_income = self._map_group_mad(X)
                X["RolePayFit"] = (monthly_income - med_income) / mad_income
            elif self.pay_variant == "quantile_rank":
                X["RolePayFit"] = self._income_quantile_rank(X)
            else:
                X["RolePayFit"] = monthly_income / med_income
        else:
            X["RolePayFit"] = 0.0

        # EF4: Bounded promotion stagnation plus plateau categorisation.
        if {"YearsSinceLastPromotion", "YearsAtCompany"}.issubset(X.columns):
            yslp = X["YearsSinceLastPromotion"].astype(float).clip(lower=0)
            yac = X["YearsAtCompany"].astype(float).clip(lower=0)
            X["PromotionStagnation"] = (yslp / (yac + 1.0)).clip(lower=0.0, upper=1.0)
            X["TooEarlyForPlateau"] = (yac < 2).astype(int)

            plateau = pd.cut(
                yslp,
                bins=[-0.1, 0.0, 3.0, np.inf],
                labels=["recent_promotion", "moderate_stagnation", "high_stagnation"],
            ).astype(str)
            plateau = plateau.where(X["TooEarlyForPlateau"] == 0, "too_early")
            X["PromotionPlateauGroup"] = plateau.fillna("unknown")
        else:
            X["PromotionStagnation"] = 0.0
            X["TooEarlyForPlateau"] = 0
            X["PromotionPlateauGroup"] = "unknown"

        # EF5: Satisfaction construct. Average or one-factor score.
        X["SatisfactionIndex"] = self._satisfaction_index(X)

        for col in self.numeric_composite_cols_:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if "PromotionPlateauGroup" in X.columns:
            X["PromotionPlateauGroup"] = X["PromotionPlateauGroup"].astype(str).replace("nan", "unknown")

        return X


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------

def load_clean_data(file_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(file_path)

    low_info_cols = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
    df = df.drop(columns=[c for c in low_info_cols if c in df.columns])

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' was not found in the dataset.")

    # Handle both object and string dtype (StringDtype from recent pandas)
    if df[TARGET_COL].dtype in ["object", "string"] or str(df[TARGET_COL].dtype) == "str":
        # Handle "Yes"/"No" strings with strip and case-insensitive comparison
        df[TARGET_COL] = df[TARGET_COL].apply(
            lambda x: 1 if str(x).strip().lower() == "yes" else (0 if str(x).strip().lower() == "no" else np.nan)
        )
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).astype(int)

    fairness_cols = [
        "Gender", "Age", "JobLevel", "Department", "EducationField", "MaritalStatus", "JobRole",
    ]
    available_fairness_cols = [c for c in fairness_cols if c in df.columns]
    fairness_meta = df[available_fairness_cols].copy()

    if "Age" in fairness_meta.columns:
        fairness_meta["AgeBand"] = pd.cut(
            fairness_meta["Age"],
            bins=[17, 29, 39, 49, 65],
            labels=["18-29", "30-39", "40-49", "50+"],
        )

    return df, fairness_meta


def _numeric_selector(X: pd.DataFrame) -> List[str]:
    return X.select_dtypes(include=["number"]).columns.tolist()


def _categorical_selector(X: pd.DataFrame) -> List[str]:
    return X.select_dtypes(include=["object", "category", "string"]).columns.tolist()


def make_preprocess(needs_scaler: bool = False) -> ColumnTransformer:
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:  # older sklearn
        onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaler:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = SkPipeline(numeric_steps)
    categorical_transformer = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", onehot),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, _numeric_selector),
            ("cat", categorical_transformer, _categorical_selector),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(
    estimator,
    needs_scaler: bool = False,
    feature_mode: str = "substitution",
    robust: bool = True,
    sampler: bool = False,
    pay_variant: str = "median_ratio",
    satisfaction_variant: str = "average",
    min_group_size: int = 5,
):
    steps = [
        (
            "features",
            CompositeFeatureEngineer(
                mode=feature_mode,
                robust=robust,
                pay_variant=pay_variant,
                satisfaction_variant=satisfaction_variant,
                min_group_size=min_group_size,
            ),
        ),
        ("preprocess", make_preprocess(needs_scaler=needs_scaler)),
    ]

    if sampler:
        steps.append(("sampler", SMOTETomek(random_state=RANDOM_STATE)))

    steps.append(("clf", estimator))
    return Pipeline(steps)


def get_scale_pos_weight(y: pd.Series) -> float:
    y = pd.Series(y).astype(int)
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    return neg / pos


def get_model_configs(
    y_train: pd.Series,
    feature_mode: str = "substitution",
    robust: bool = True,
    sampler: bool = False,
    pay_variant: str = "median_ratio",
    satisfaction_variant: str = "average",
    use_class_weights: bool = True,
) -> Dict[str, Tuple[Pipeline, Dict[str, List]]]:
    configs = {}

    lr_class_weight = "balanced" if use_class_weights else None
    svm_class_weight = "balanced" if use_class_weights else None
    tree_class_weight = "balanced" if use_class_weights else None

    configs["LR"] = (
        make_pipeline(
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, class_weight=lr_class_weight),
            needs_scaler=True,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]},
    )

    configs["SVM"] = (
        make_pipeline(
            SVC(probability=True, random_state=RANDOM_STATE, class_weight=svm_class_weight),
            needs_scaler=True,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__C": [0.01, 0.1, 1, 10], "clf__kernel": ["linear", "rbf"], "clf__gamma": ["scale"],
         "clf__class_weight": [None, "balanced"]},
    )

    configs["KNN"] = (
        make_pipeline(
            KNeighborsClassifier(),
            needs_scaler=True,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__n_neighbors": [3, 5, 7, 9, 11, 13], "clf__weights": ["uniform", "distance"], "clf__metric": ["minkowski", "manhattan"]},
    )

    configs["RF"] = (
        make_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight=tree_class_weight),
            needs_scaler=False,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [5, 10, 15, None]},
    )

    configs["GB"] = (
        make_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            needs_scaler=False,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.01, 0.05, 0.1]},
    )

    configs["DT"] = (
        make_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=tree_class_weight),
            needs_scaler=False,
            feature_mode=feature_mode,
            robust=robust,
            sampler=sampler,
            pay_variant=pay_variant,
            satisfaction_variant=satisfaction_variant,
        ),
        {"clf__criterion": ["gini", "entropy", "log_loss"], "clf__max_depth": [None, 5, 10, 15]},
    )

    if XGBClassifier is not None:
        spw = get_scale_pos_weight(y_train) if use_class_weights else 1.0
        configs["XGB"] = (
            make_pipeline(
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    scale_pos_weight=spw,
                ),
                needs_scaler=False,
                feature_mode=feature_mode,
                robust=robust,
                sampler=sampler,
                pay_variant=pay_variant,
                satisfaction_variant=satisfaction_variant,
            ),
            {"clf__n_estimators": [200, 400], "clf__learning_rate": [0.01, 0.1], "clf__max_depth": [3, 5]},
        )

    if CatBoostClassifier is not None:
        cb_kwargs = {"verbose": 0, "random_state": RANDOM_STATE, "allow_writing_files": False}
        if use_class_weights:
            cb_kwargs["auto_class_weights"] = "Balanced"
        configs["CatBoost"] = (
            make_pipeline(
                CatBoostClassifier(**cb_kwargs),
                needs_scaler=False,
                feature_mode=feature_mode,
                robust=robust,
                sampler=sampler,
                pay_variant=pay_variant,
                satisfaction_variant=satisfaction_variant,
            ),
            {"clf__iterations": [300, 600], "clf__learning_rate": [0.01, 0.1]},
        )

    return configs


# ---------------------------------------------------------------------------
# Prediction utilities and calibration
# ---------------------------------------------------------------------------

def get_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    preds = np.asarray(model.predict(X), dtype=float)
    return preds


def make_calibrator(estimator, method: str = "isotonic", cv: int = 3):
    try:
        return CalibratedClassifierCV(estimator=estimator, method=method, cv=cv)
    except TypeError:  # older sklearn
        return CalibratedClassifierCV(base_estimator=estimator, method=method, cv=cv)


def oof_probabilities(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, calibration: str = "Uncalibrated") -> np.ndarray:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    y_array = np.asarray(y).astype(int)
    oof_prob = np.full(len(y_array), np.nan, dtype=float)

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr = y.iloc[train_idx]
        if calibration == "Uncalibrated":
            model_cv = clone(model)
        else:
            model_cv = make_calibrator(clone(model), method=calibration, cv=2)
        model_cv.fit(X_tr, y_tr)
        oof_prob[val_idx] = get_probabilities(model_cv, X_val)

    return oof_prob


def threshold_strategies_from_predictions(y_true: Iterable[int], y_prob: Iterable[float]) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    precision_arr, recall_arr, threshold_arr = precision_recall_curve(y_true, y_prob)
    if len(threshold_arr) == 0:
        return {"Default_0.50": 0.50}

    precision_t = precision_arr[:-1]
    recall_t = recall_arr[:-1]
    f1_arr = 2 * precision_t * recall_t / (precision_t + recall_t + 1e-10)

    strategies = {"Default_0.50": 0.50}
    strategies["F1_Optimised"] = float(threshold_arr[np.argmax(f1_arr)])

    recall_candidates = np.where(recall_t >= 0.80)[0]
    if len(recall_candidates) > 0:
        strategies["Recall_Constrained_0.80"] = float(threshold_arr[recall_candidates[-1]])

    precision_candidates = np.where(precision_t >= 0.50)[0]
    if len(precision_candidates) > 0:
        strategies["Precision_Constrained_0.50"] = float(threshold_arr[precision_candidates[0]])

    costs = []
    for th in threshold_arr:
        y_pred_th = (y_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_th, labels=[0, 1]).ravel()
        costs.append(5 * fn + fp)  # Example: false negative cost is 5x false positive cost.
    strategies["Cost_Sensitive_FN5_FP1"] = float(threshold_arr[int(np.argmin(costs))])

    return strategies


# ---------------------------------------------------------------------------
# Core analyses
# ---------------------------------------------------------------------------

def descriptive_outputs(df: pd.DataFrame) -> None:
    attrition_dist = df[TARGET_COL].value_counts().rename_axis("Attrition").reset_index(name="Count")
    attrition_dist["Percent"] = (attrition_dist["Count"] / attrition_dist["Count"].sum() * 100).round(2)
    print("\n============= Attrition Distribution =============")
    print(attrition_dist)
    save_csv(attrition_dist, "LeakageFree_Attrition_Distribution.csv")

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
    predictor_summary = df[numeric_cols].describe().T
    predictor_summary["skewness"] = df[numeric_cols].skew()
    save_csv(predictor_summary.reset_index().rename(columns={"index": "Feature"}), "LeakageFree_Predictor_Summary.csv")


def construct_validity_outputs(df: pd.DataFrame) -> pd.DataFrame:
    satisfaction_cols = [
        c for c in ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction"] if c in df.columns
    ]
    rows = []

    if len(satisfaction_cols) >= 2:
        sat = df[satisfaction_cols].astype(float)
        alpha = cronbach_alpha(sat)
        omega = mcdonald_omega_approx(sat)
        scaled = StandardScaler().fit_transform(sat.fillna(sat.median()))
        fa = FactorAnalysis(n_components=1, random_state=RANDOM_STATE)
        fa.fit(scaled)
        for col, loading in zip(satisfaction_cols, fa.components_[0]):
            rows.append({
                "Construct": "SatisfactionIndex",
                "Item": col,
                "Cronbach_Alpha": alpha,
                "Omega_Approx": omega,
                "One_Factor_Loading": loading,
            })

    df_reliability = pd.DataFrame(rows)
    print("\n============= Construct Validity: Satisfaction =============")
    print(df_reliability if not df_reliability.empty else "Satisfaction items not available.")
    save_csv(df_reliability, "LeakageFree_Satisfaction_Construct_Validity.csv")
    return df_reliability


def composite_diagnostics(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    engineer = CompositeFeatureEngineer(mode="additive", robust=True, pay_variant="median_ratio", satisfaction_variant="average")
    engineer.fit(X_train)
    train_eng = engineer.transform(X_train)
    test_eng = engineer.transform(X_test)

    rows = []
    for split_name, df_eng in [("train", train_eng), ("test", test_eng)]:
        for col in [c for c in engineer.composite_cols_ if c in df_eng.columns]:
            if pd.api.types.is_numeric_dtype(df_eng[col]):
                vals = pd.to_numeric(df_eng[col], errors="coerce")
                rows.append({
                    "Split": split_name,
                    "Composite": col,
                    "Type": "numeric",
                    "N": len(vals),
                    "Missing": vals.isna().sum(),
                    "Inf": np.isinf(vals.replace([np.inf, -np.inf], np.nan)).sum(),
                    "Mean": vals.mean(),
                    "SD": vals.std(),
                    "Min": vals.min(),
                    "P01": vals.quantile(0.01),
                    "Median": vals.median(),
                    "P99": vals.quantile(0.99),
                    "Max": vals.max(),
                })
            else:
                rows.append({
                    "Split": split_name,
                    "Composite": col,
                    "Type": "categorical",
                    "N": len(df_eng[col]),
                    "Missing": df_eng[col].isna().sum(),
                    "Unique_Values": df_eng[col].nunique(),
                    "Most_Common": df_eng[col].mode().iloc[0] if not df_eng[col].mode().empty else np.nan,
                })
    df_diag = pd.DataFrame(rows)
    save_csv(df_diag, "LeakageFree_Composite_Diagnostics.csv")
    return df_diag


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_mode: str = "substitution",
    robust: bool = True,
    sampler: bool = False,
    pay_variant: str = "median_ratio",
    satisfaction_variant: str = "average",
    use_class_weights: bool = True,
) -> Tuple[Dict[str, Pipeline], pd.DataFrame]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = get_model_configs(
        y_train=y_train,
        feature_mode=feature_mode,
        robust=robust,
        sampler=sampler,
        pay_variant=pay_variant,
        satisfaction_variant=satisfaction_variant,
        use_class_weights=use_class_weights,
    )

    results = []
    best_models = {}

    for name, (estimator, param_grid) in models.items():
        print(f"\n================== Main model: {name} ==================")
        t0 = time.time()
        grid = GridSearchCV(
            estimator,
            param_grid,
            cv=cv,
            scoring="average_precision",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        train_time = time.time() - t0

        best_model = grid.best_estimator_
        best_models[name] = best_model
        y_prob = get_probabilities(best_model, X_test)
        row = metric_row(name, y_test, y_prob, threshold=0.50)
        row["Train_Time"] = train_time
        row["Best_Params"] = str(grid.best_params_)
        row["CV_Best_PR_AUC"] = grid.best_score_
        row["Feature_Mode"] = feature_mode
        row["Robust"] = robust
        row["Primary_Imbalance_Strategy"] = "class_weights_PR_AUC_tuning" if use_class_weights and not sampler else "sampler_or_unweighted"
        results.append(row)
        print(pd.Series(row).drop(labels=["Best_Params"], errors="ignore"))

    df_results = pd.DataFrame(results).sort_values(
        by=["CV_Best_PR_AUC", "PR_AUC", "Recall", "F1"], ascending=False
    ).reset_index(drop=True)
    print("\n============= Final Main Model Comparison =============")
    print(df_results.drop(columns=["Best_Params"], errors="ignore"))
    save_csv(df_results, "LeakageFree_Model_Comparison.csv")
    return best_models, df_results


ENSEMBLE_NAME = "Ensemble"
ENSEMBLE_MEMBERS = ("LR", "SVM", "CatBoost")


def add_soft_voting_ensemble(
    best_models: Dict[str, Pipeline],
    df_results: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    members: Iterable[str] = ENSEMBLE_MEMBERS,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Equal-weight soft-voting ensemble of the grid-tuned member pipelines.

    Each member keeps its own leakage-safe feature engineering and preprocessing. The cross-validated
    PR-AUC reuses member hyperparameters tuned on the same training data, so it is slightly optimistic
    relative to the members' GridSearchCV scores; the nested analysis gives the unbiased comparison.
    """
    members = [m for m in members if m in best_models]
    if len(members) < 2:
        return best_models, df_results

    print(f"\n================== Main model: {ENSEMBLE_NAME} ({' + '.join(members)}) ==================")
    ensemble = VotingClassifier(estimators=[(m, clone(best_models[m])) for m in members], voting="soft")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    t0 = time.time()
    cv_scores = cross_val_score(clone(ensemble), X_train, y_train, cv=cv, scoring="average_precision")
    ensemble.fit(X_train, y_train)
    train_time = time.time() - t0

    row = metric_row(ENSEMBLE_NAME, y_test, get_probabilities(ensemble, X_test), threshold=0.50)
    row["Train_Time"] = train_time
    row["Best_Params"] = f"soft voting, equal weights: {', '.join(members)} (grid-tuned members)"
    row["CV_Best_PR_AUC"] = float(np.mean(cv_scores))
    row["Feature_Mode"] = df_results["Feature_Mode"].iloc[0]
    row["Robust"] = df_results["Robust"].iloc[0]
    row["Primary_Imbalance_Strategy"] = df_results["Primary_Imbalance_Strategy"].iloc[0]
    print(pd.Series(row).drop(labels=["Best_Params"], errors="ignore"))

    best_models = {**best_models, ENSEMBLE_NAME: ensemble}
    df_results = pd.concat([df_results, pd.DataFrame([row])], ignore_index=True).sort_values(
        by=["CV_Best_PR_AUC", "PR_AUC", "Recall", "F1"], ascending=False
    ).reset_index(drop=True)
    save_csv(df_results, "LeakageFree_Model_Comparison.csv")
    return best_models, df_results


def calibration_method_cv_scores(model, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    methods = ["Uncalibrated", "sigmoid", "isotonic"]
    rows = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    for method in methods:
        fold_probs = np.full(len(y_train), np.nan, dtype=float)
        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            if method == "Uncalibrated":
                model_cv = clone(model)
            else:
                model_cv = make_calibrator(clone(model), method=method, cv=2)
            model_cv.fit(X_tr, y_tr)
            fold_probs[val_idx] = get_probabilities(model_cv, X_val)

        rows.append({
            "Calibration": method,
            "Train_CV_PR_AUC": average_precision_score(y_train, fold_probs),
            "Train_CV_ROC_AUC": roc_auc_score(y_train, fold_probs),
            "Train_CV_Brier_Score": brier_score_loss(y_train, fold_probs),
            "Train_CV_ECE": expected_calibration_error(y_train, fold_probs),
        })

    return pd.DataFrame(rows).sort_values(["Train_CV_Brier_Score", "Train_CV_ECE"]).reset_index(drop=True)


def calibration_analysis(
    best_models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object], Dict[str, str]]:
    rows = []
    curve_rows = []
    selection_rows = []
    calibrated_models = {}
    selected_methods = {}

    for name, model in best_models.items():
        print(f"\nSelecting calibration method for {name} using training CV...")
        cv_selection = calibration_method_cv_scores(model, X_train, y_train)
        cv_selection["Model"] = name
        selection_rows.append(cv_selection)
        best_calibration = str(cv_selection.iloc[0]["Calibration"])
        selected_methods[name] = best_calibration

        for method in ["Uncalibrated", "sigmoid", "isotonic"]:
            if method == "Uncalibrated":
                fitted = clone(model)
            else:
                fitted = make_calibrator(clone(model), method=method, cv=3)
            fitted.fit(X_train, y_train)
            y_prob = get_probabilities(fitted, X_test)

            if method == best_calibration:
                calibrated_models[name] = fitted

            rows.append({
                "Model": name,
                "Calibration": method,
                "Selected_By_Train_CV": method == best_calibration,
                "PR_AUC": average_precision_score(y_test, y_prob),
                "ROC_AUC": roc_auc_score(y_test, y_prob),
                "Brier_Score": brier_score_loss(y_test, y_prob),
                "ECE": expected_calibration_error(y_test, y_prob),
            })

            frac_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
            for i, (mp, fp) in enumerate(zip(mean_pred, frac_pos), start=1):
                curve_rows.append({
                    "Model": name,
                    "Calibration": method,
                    "Bin": i,
                    "Mean_Predicted": mp,
                    "Fraction_Positive": fp,
                })

    df_cal = pd.DataFrame(rows)
    df_curves = pd.DataFrame(curve_rows)
    df_selection = pd.concat(selection_rows, ignore_index=True)

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    selected = df_cal[df_cal["Selected_By_Train_CV"]]
    for _, row in selected.iterrows():
        temp = df_curves[(df_curves["Model"] == row["Model"]) & (df_curves["Calibration"] == row["Calibration"])]
        if not temp.empty:
            plt.plot(temp["Mean_Predicted"], temp["Fraction_Positive"], marker="o", label=f"{row['Model']} {row['Calibration']}")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed attrition fraction")
    plt.title("Calibration Curves: Selected Calibration per Model")
    plt.legend(fontsize=8)
    save_fig("LeakageFree_Calibration_Curves.png")

    save_csv(df_cal, "LeakageFree_Calibration_Comparison.csv")
    save_csv(df_curves, "LeakageFree_Calibration_Curves.csv")
    save_csv(df_selection, "LeakageFree_Calibration_Method_Selection_TrainCV.csv")
    print("\n============= Calibration Analysis =============")
    print(df_cal.sort_values(["Brier_Score", "ECE"]))
    return df_cal, df_curves, df_selection, calibrated_models, selected_methods


def calibrated_threshold_analysis(
    best_models: Dict[str, Pipeline],
    calibrated_models: Dict[str, object],
    selected_methods: Dict[str, str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    rows = []

    for name, base_model in best_models.items():
        calibration = selected_methods.get(name, "Uncalibrated")
        print(f"Selecting thresholds for {name} using OOF probabilities with calibration={calibration}...")
        y_prob_train_oof = oof_probabilities(base_model, X_train, y_train, n_splits=5, calibration=calibration)
        strategies = threshold_strategies_from_predictions(y_train, y_prob_train_oof)
        fitted_predictor = calibrated_models.get(name, base_model)
        y_prob_test = get_probabilities(fitted_predictor, X_test)

        for strategy_name, threshold in strategies.items():
            row = metric_row(name, y_test, y_prob_test, threshold=threshold)
            row["Threshold_Strategy"] = strategy_name
            row["Threshold_Source"] = "Train_OOF_calibrated" if calibration != "Uncalibrated" else "Train_OOF_uncalibrated"
            row["Calibration"] = calibration
            rows.append(row)

    df_thresholds = pd.DataFrame(rows).sort_values(["Model", "Threshold_Strategy"]).reset_index(drop=True)
    print("\n============= Calibrated Threshold Analysis =============")
    print(df_thresholds)
    save_csv(df_thresholds, "LeakageFree_Threshold_Analysis.csv")
    return df_thresholds


def decision_curve_analysis(predictors: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    rows = []
    thresholds = np.arange(0.05, 0.51, 0.05)

    for name, model in predictors.items():
        y_prob = get_probabilities(model, X_test)
        dca = decision_curve_net_benefit(y_test, y_prob, thresholds)
        dca["Model"] = name
        rows.append(dca)

    df_decision = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not df_decision.empty:
        plt.figure(figsize=(7, 5))
        for model_name in df_decision["Model"].unique():
            temp = df_decision[df_decision["Model"] == model_name]
            plt.plot(temp["Threshold"], temp["Net_Benefit"], marker="o", label=model_name)
        reference = df_decision.drop_duplicates("Threshold")
        plt.plot(reference["Threshold"], reference["Net_Benefit_Treat_All"], linestyle="--", color="grey", label="Flag all")
        plt.axhline(0, linestyle=":", color="black", label="Flag none")
        plt.ylim(bottom=min(-0.05, df_decision["Net_Benefit"].min()))
        plt.xlabel("Threshold probability")
        plt.ylabel("Net benefit")
        plt.title("Decision Curve Analysis")
        plt.legend(fontsize=8)
        save_fig("LeakageFree_Decision_Curve.png")
    save_csv(df_decision, "LeakageFree_Decision_Curve.csv")
    return df_decision


def risk_stratification_analysis(predictor_model, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Describe how predicted risk is distributed and how many leavers each risk tier captures."""
    y_true = np.asarray(y_test).astype(int)
    y_prob = get_probabilities(predictor_model, X_test)
    n = len(y_true)
    n_leavers = max(int(y_true.sum()), 1)
    prevalence = y_true.mean()

    band_edges = [0.0, 0.10, 0.20, 0.40, 1.0000001]
    band_labels = ["Low (<0.10)", "Moderate (0.10-0.20)", "Elevated (0.20-0.40)", "High (>=0.40)"]
    bands = pd.cut(y_prob, bins=band_edges, labels=band_labels, right=False)
    band_rows = []
    for label in band_labels:
        mask = np.asarray(bands == label)
        band_rows.append({
            "Risk_Band": label,
            "N": int(mask.sum()),
            "Share_of_Employees": mask.mean(),
            "Leavers": int(y_true[mask].sum()),
            "Share_of_All_Leavers": y_true[mask].sum() / n_leavers,
            "Observed_Attrition_Rate": y_true[mask].mean() if mask.any() else np.nan,
            "Observed_CI_Low": wilson_interval(y_true[mask].sum(), mask.sum())[0],
            "Observed_CI_High": wilson_interval(y_true[mask].sum(), mask.sum())[1],
            "Mean_Predicted_Risk": y_prob[mask].mean() if mask.any() else np.nan,
        })
    df_bands = pd.DataFrame(band_rows)

    order = np.argsort(-y_prob, kind="mergesort")
    gain_rows = []
    for share in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        k = int(round(share * n))
        top = y_true[order[:k]]
        precision = top.mean() if k > 0 else np.nan
        gain_rows.append({
            "Top_Share_Flagged": share,
            "N_Flagged": k,
            "Leavers_Captured": int(top.sum()),
            "Capture_Rate": top.sum() / n_leavers,
            "Precision": precision,
            "Lift": precision / prevalence if prevalence > 0 else np.nan,
        })
    df_gain = pd.DataFrame(gain_rows)

    cumulative = np.concatenate([[0.0], np.cumsum(y_true[order]) / n_leavers])
    plt.figure(figsize=(6, 5))
    plt.plot(np.arange(n + 1) / n, cumulative, label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random flagging")
    plt.xlabel("Share of employees flagged (highest predicted risk first)")
    plt.ylabel("Share of leavers captured")
    plt.title("Cumulative Gains: Attrition Risk Ranking")
    plt.legend(fontsize=8)
    save_fig("LeakageFree_Cumulative_Gains.png")

    save_csv(df_bands, "LeakageFree_Risk_Bands.csv")
    save_csv(df_gain, "LeakageFree_Risk_Gains.csv")
    print("\n============= Risk Stratification =============")
    print(df_bands)
    print(df_gain)
    return df_bands, df_gain


def risk_space_surface(
    best_model: Pipeline,
    predictor_model,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    pairs: Optional[List[Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Mean predicted risk across joint tertiles of two composites, split by OverTime."""
    if pairs is None:
        pairs = [("JobMobilityRate", "SatisfactionIndex"), ("PromotionStagnation", "RolePayFit")]
    feature_engineer = best_model.named_steps["features"]
    engineered = feature_engineer.transform(X_eval)
    y_prob = get_probabilities(predictor_model, X_eval)
    overtime = X_eval["OverTime"].astype(str) if "OverTime" in X_eval.columns else pd.Series("All", index=X_eval.index)
    tertile_labels = ["Low", "Mid", "High"]
    rows = []

    for feat_a, feat_b in pairs:
        if feat_a not in engineered.columns or feat_b not in engineered.columns:
            continue
        data = pd.DataFrame({
            "A": engineered[feat_a].astype(float),
            "B": engineered[feat_b].astype(float),
            "OverTime": overtime.values,
            "Predicted_Risk": y_prob,
            "Observed": np.asarray(y_eval).astype(int),
        }, index=X_eval.index)
        # Rank before cutting so tied discrete values still give three ordered groups.
        data["A_Tertile"] = pd.qcut(data["A"].rank(method="first"), 3, labels=tertile_labels)
        data["B_Tertile"] = pd.qcut(data["B"].rank(method="first"), 3, labels=tertile_labels)
        grouped = data.groupby(["OverTime", "A_Tertile", "B_Tertile"], observed=False).agg(
            N=("Predicted_Risk", "size"),
            Mean_Predicted_Risk=("Predicted_Risk", "mean"),
            Observed_Attrition_Rate=("Observed", "mean"),
        ).reset_index()
        grouped["Feature_A"] = feat_a
        grouped["Feature_B"] = feat_b
        rows.append(grouped)

        groups = sorted(data["OverTime"].unique())
        fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.2), squeeze=False)
        vmax = float(grouped["Mean_Predicted_Risk"].max())
        for panel, (ax, group) in enumerate(zip(axes[0], groups)):
            temp = grouped[grouped["OverTime"] == group]
            grid = temp.pivot(index="A_Tertile", columns="B_Tertile", values="Mean_Predicted_Risk").reindex(index=tertile_labels, columns=tertile_labels)
            counts = temp.pivot(index="A_Tertile", columns="B_Tertile", values="N").reindex(index=tertile_labels, columns=tertile_labels)
            im = ax.imshow(grid.values, origin="lower", vmin=0, vmax=vmax, cmap="Reds")
            for i in range(3):
                for j in range(3):
                    val = grid.values[i, j]
                    if not np.isnan(val):
                        text_colour = "white" if val > 0.6 * vmax else "black"
                        ax.text(j, i, f"{val:.2f}\n(n={int(counts.values[i, j])})", ha="center", va="center", fontsize=8, color=text_colour)
            ax.set_xticks(range(3), tertile_labels)
            ax.set_yticks(range(3), tertile_labels)
            ax.set_xlabel(f"{feat_b} tertile")
            if panel == 0:
                ax.set_ylabel(f"{feat_a} tertile")
            ax.set_title(f"OverTime = {group}")
        fig.colorbar(im, ax=axes[0].tolist(), label="Mean predicted attrition risk")
        fig.suptitle(f"Predicted risk space: {feat_a} x {feat_b}")
        plt.savefig(OUTPUT_DIR / f"LeakageFree_Risk_Space_{feat_a}_x_{feat_b}.png", dpi=300, bbox_inches="tight")
        plt.close()

    df_surface = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    save_csv(df_surface, "LeakageFree_Risk_Space_Surface.csv")
    return df_surface


def bootstrap_uncertainty(
    predictors: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series, reference: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metric_fns = {
        "PR_AUC": average_precision_score,
        "ROC_AUC": roc_auc_score,
        "Brier_Score": brier_score_loss,
    }
    rows = []
    probs = {}

    for name, model in predictors.items():
        probs[name] = get_probabilities(model, X_test)
        for metric_name, metric_fn in metric_fns.items():
            mean, low, high = bootstrap_metric_ci(y_test, probs[name], metric_fn)
            rows.append({
                "Model": name,
                "Metric": metric_name,
                "Bootstrap_Mean": mean,
                "CI_95_Low": low,
                "CI_95_High": high,
            })

    df_ci = pd.DataFrame(rows)
    save_csv(df_ci, "LeakageFree_Bootstrap_95CI.csv")

    ranked = pd.DataFrame({
        "Model": list(probs.keys()),
        "PR_AUC": [average_precision_score(y_test, p) for p in probs.values()],
    }).sort_values("PR_AUC", ascending=False).reset_index(drop=True)

    diff_rows = []
    if len(ranked) >= 2:
        # Compare against the model chosen by training cross-validation, not the test-set winner.
        best_name = reference if reference in probs else ranked.loc[0, "Model"]
        for compare_name in [m for m in ranked["Model"] if m != best_name]:
            diff = paired_bootstrap_diff(y_test, probs[best_name], probs[compare_name], average_precision_score)
            diff["Metric"] = "PR_AUC"
            diff["Model_A"] = best_name
            diff["Model_B"] = compare_name
            diff_rows.append(diff)

    df_diff = pd.DataFrame(diff_rows)
    save_csv(df_diff, "LeakageFree_Paired_Bootstrap_Model_Diffs.csv")
    return df_ci, df_diff


def delong_model_comparison(
    predictors: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series, reference: Optional[str] = None
) -> pd.DataFrame:
    probs = {name: get_probabilities(model, X_test) for name, model in predictors.items()}
    ranked = pd.DataFrame({
        "Model": list(probs.keys()),
        "ROC_AUC": [roc_auc_score(y_test, p) for p in probs.values()],
    }).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

    rows = []
    if len(ranked) >= 2:
        best_name = reference if reference in probs else ranked.loc[0, "Model"]
        for compare_name in [m for m in ranked["Model"] if m != best_name]:
            diff, z_score, p_value = delong_roc_test(y_test, probs[best_name], probs[compare_name])
            rows.append({
                "Model_A": best_name,
                "Model_B": compare_name,
                "ROC_AUC_A": roc_auc_score(y_test, probs[best_name]),
                "ROC_AUC_B": roc_auc_score(y_test, probs[compare_name]),
                "AUC_Diff_A_minus_B": diff,
                "DeLong_Z": z_score,
                "DeLong_P": p_value,
            })
    df_delong = pd.DataFrame(rows)
    save_csv(df_delong, "LeakageFree_DeLong_ROCAUC_Tests.csv")
    return df_delong


# ---------------------------------------------------------------------------
# Feature importance, explainability, response curves, and fairness
# ---------------------------------------------------------------------------

def transformed_feature_names(model: Pipeline) -> np.ndarray:
    return model.named_steps["preprocess"].get_feature_names_out()


def transformed_X(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    features = model.named_steps["features"].transform(X)
    arr = model.named_steps["preprocess"].transform(features)
    return pd.DataFrame(arr, columns=transformed_feature_names(model), index=X.index)


def feature_importance_outputs(best_models: Dict[str, Pipeline], X_eval: pd.DataFrame, y_eval: pd.Series, top_k: int = 30) -> Tuple[pd.DataFrame, pd.DataFrame]:
    perm_mean_dict = {}
    fi_dict = {}

    for name, model in best_models.items():
        print(f"Computing raw-column permutation importance for {name}...")
        perm_result = permutation_importance(
            model,
            X_eval,
            y_eval,
            n_repeats=10,
            random_state=RANDOM_STATE,
            scoring="average_precision",
            n_jobs=-1,
        )
        importances_mean = np.asarray(perm_result["importances_mean"], dtype=float)
        perm_mean_dict[name] = pd.Series(importances_mean, index=X_eval.columns)

        names = transformed_feature_names(model)
        final_clf = model.named_steps["clf"]
        if hasattr(final_clf, "feature_importances_"):
            fi = final_clf.feature_importances_
        elif hasattr(final_clf, "coef_"):
            fi = np.abs(final_clf.coef_).ravel()
        else:
            fi = np.zeros(len(names))
        fi_dict[name] = pd.Series(fi, index=names)

    perm_df = pd.DataFrame(perm_mean_dict).fillna(0)
    fi_df = pd.DataFrame(fi_dict).fillna(0)
    save_csv(perm_df.reset_index().rename(columns={"index": "Feature"}), "LeakageFree_Permutation_Importance.csv")
    save_csv(fi_df.reset_index().rename(columns={"index": "Feature"}), "LeakageFree_ModelBased_Feature_Importance.csv")

    for df_imp, filename, title in [
        (perm_df, "LeakageFree_Permutation_Heatmap_AllModels.png", "Permutation importance by raw input column"),
        (fi_df, "LeakageFree_Feature_Importance_Heatmap_ModelBased.png", "Model-based importance after preprocessing"),
    ]:
        top_features = df_imp.mean(axis=1).sort_values(ascending=False).head(top_k).index
        top = df_imp.loc[top_features].copy()
        norm = top.copy()
        for col in norm.columns:
            col_min = norm[col].min()
            col_max = norm[col].max()
            norm[col] = (norm[col] - col_min) / (col_max - col_min) if col_max > col_min else 0.0
        norm = norm.loc[norm.mean(axis=1).sort_values(ascending=False).index]
        plt.figure(figsize=(10, 8))
        plt.imshow(norm.values, aspect="auto")
        plt.yticks(range(len(norm.index)), norm.index)
        plt.xticks(range(len(norm.columns)), norm.columns, rotation=45, ha="right")
        plt.colorbar(label="Normalised importance")
        plt.title(title)
        save_fig(filename)

    return perm_df, fi_df


def composite_permutation_importance(best_model: Pipeline, X_eval: pd.DataFrame, y_eval: pd.Series, n_repeats: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    feature_engineer = best_model.named_steps["features"]
    preprocess = best_model.named_steps["preprocess"]
    clf = best_model.named_steps["clf"]

    X_eng = feature_engineer.transform(X_eval)
    baseline_prob = clf.predict_proba(preprocess.transform(X_eng))[:, 1]
    baseline_score = average_precision_score(y_eval, baseline_prob)

    composite_cols = [c for c in feature_engineer.composite_cols_ if c in X_eng.columns]
    rows = []

    for col in composite_cols:
        drops = []
        for _ in range(n_repeats):
            X_perm = X_eng.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            prob = clf.predict_proba(preprocess.transform(X_perm))[:, 1]
            score = average_precision_score(y_eval, prob)
            drops.append(baseline_score - score)
        rows.append({
            "Composite": col,
            "Baseline_PR_AUC": baseline_score,
            "Mean_PR_AUC_Drop": float(np.mean(drops)),
            "SD_PR_AUC_Drop": float(np.std(drops)),
        })

    df_comp = pd.DataFrame(rows).sort_values("Mean_PR_AUC_Drop", ascending=False).reset_index(drop=True)
    save_csv(df_comp, "LeakageFree_Composite_Permutation_Importance.csv")
    return df_comp


def anova_train_only(best_model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    Xtr_df = transformed_X(best_model, X_train)
    f_values, p_values = f_classif(Xtr_df, y_train)
    anova_df = pd.DataFrame({"Feature": Xtr_df.columns, "F_score": f_values, "p_value": p_values})
    anova_df = anova_df.replace([np.inf, -np.inf], np.nan).fillna(0).sort_values("F_score", ascending=False).reset_index(drop=True)
    save_csv(anova_df, "LeakageFree_ANOVA_TrainOnly.csv")

    top = anova_df.head(20).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(top["Feature"], top["F_score"])
    plt.xlabel("F-score")
    plt.ylabel("Feature")
    plt.title("Top 20 Features by ANOVA F-score (training set only)")
    save_fig("LeakageFree_ANOVA_TrainOnly.png")
    return anova_df


def foldwise_feature_importance_stability(model: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, top_k: int = 30) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    importance_rows = []

    for fold_id, (train_idx, val_idx) in enumerate(rskf.split(X, y), start=1):
        print(f"Computing fold-wise permutation importance for fold {fold_id}...")
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model_cv = clone(model)
        model_cv.fit(X_tr, y_tr)
        perm = permutation_importance(
            model_cv,
            X_val,
            y_val,
            n_repeats=5,
            random_state=RANDOM_STATE + fold_id,
            scoring="average_precision",
            n_jobs=-1,
        )
        for feature, importance in zip(X.columns, perm.importances_mean):
            importance_rows.append({"Fold": fold_id, "Feature": feature, "Permutation_Importance": importance})

    df_importance = pd.DataFrame(importance_rows)
    wide = df_importance.pivot(index="Feature", columns="Fold", values="Permutation_Importance").fillna(0)
    rank_wide = wide.rank(axis=0, ascending=False, method="average")
    corr = rank_wide.corr(method="spearman")

    corr_rows = []
    folds = corr.columns.tolist()
    for i, fold_a in enumerate(folds):
        for fold_b in folds[i + 1:]:
            corr_rows.append({"Fold_A": fold_a, "Fold_B": fold_b, "Spearman_Rank_Correlation": corr.loc[fold_a, fold_b]})
    df_corr = pd.DataFrame(corr_rows)

    summary = df_importance.groupby("Feature")["Permutation_Importance"].agg(["mean", "std"]).reset_index()
    summary = summary.rename(columns={"mean": "Mean_Importance", "std": "SD_Importance"})
    summary = summary.sort_values("Mean_Importance", ascending=False).reset_index(drop=True)
    summary["Coefficient_of_Variation"] = summary["SD_Importance"] / summary["Mean_Importance"].abs().replace(0, np.nan)

    save_csv(df_importance, "LeakageFree_Foldwise_Permutation_Importance_All.csv")
    save_csv(df_corr, "LeakageFree_Foldwise_Importance_Rank_Correlations.csv")
    save_csv(summary, "LeakageFree_Foldwise_Importance_Stability_Summary.csv")

    top = summary.head(top_k).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.errorbar(top["Mean_Importance"], top["Feature"], xerr=top["SD_Importance"], fmt="o")
    plt.xlabel("Mean permutation importance +/- SD across folds")
    plt.ylabel("Feature")
    plt.title("Fold-wise Feature Importance Stability")
    save_fig("LeakageFree_Foldwise_Importance_Stability_TopFeatures.png")
    return df_importance, df_corr, summary


def composite_response_curves(best_model: Pipeline, predictor_model, X_eval: pd.DataFrame) -> pd.DataFrame:
    feature_engineer = best_model.named_steps["features"]
    engineered = feature_engineer.transform(X_eval)
    y_prob = get_probabilities(predictor_model, X_eval)
    rows = []

    for col in [c for c in feature_engineer.composite_cols_ if c in engineered.columns]:
        temp = pd.DataFrame({"Feature_Value": engineered[col], "Predicted_Risk": y_prob}).replace([np.inf, -np.inf], np.nan).dropna()
        if temp.empty:
            continue

        if pd.api.types.is_numeric_dtype(temp["Feature_Value"]):
            if temp["Feature_Value"].nunique() < 2:
                continue
            q = min(10, temp["Feature_Value"].nunique())
            temp["Bin"] = pd.qcut(temp["Feature_Value"], q=q, duplicates="drop")
            grouped = temp.groupby("Bin", observed=False).agg(
                Mean_Feature_Value=("Feature_Value", "mean"),
                Mean_Predicted_Risk=("Predicted_Risk", "mean"),
                N=("Predicted_Risk", "size"),
            ).reset_index()
            grouped["Composite"] = col
            rows.append(grouped)
            plt.figure(figsize=(6, 4))
            plt.plot(grouped["Mean_Feature_Value"], grouped["Mean_Predicted_Risk"], marker="o")
            plt.xlabel(col)
            plt.ylabel("Mean predicted attrition risk")
            plt.title(f"Response Curve: {col}")
            save_fig(f"LeakageFree_Response_Curve_{col}.png")
        else:
            grouped = temp.groupby("Feature_Value", observed=False).agg(
                Mean_Predicted_Risk=("Predicted_Risk", "mean"),
                N=("Predicted_Risk", "size"),
            ).reset_index().rename(columns={"Feature_Value": "Category"})
            grouped["Composite"] = col
            rows.append(grouped)
            plt.figure(figsize=(7, 4))
            plt.bar(grouped["Category"].astype(str), grouped["Mean_Predicted_Risk"])
            plt.xticks(rotation=45, ha="right")
            plt.xlabel(col)
            plt.ylabel("Mean predicted attrition risk")
            plt.title(f"Response Curve: {col}")
            save_fig(f"LeakageFree_Response_Curve_{col}.png")

    df_response = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    save_csv(df_response, "LeakageFree_Composite_Response_Curves.csv")
    return df_response


def approximate_ale_plots(best_model: Pipeline, X_eval: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    X_trans = transformed_X(best_model, X_eval)
    final_clf = best_model.named_steps["clf"]
    numeric_composites = ["EducationRoleFitDeviation", "JobMobilityRate", "RolePayFit", "PromotionStagnation", "SatisfactionIndex"]
    composite_cols = [c for c in X_trans.columns if c in numeric_composites]
    rows = []

    if not hasattr(final_clf, "predict_proba"):
        return pd.DataFrame()

    for col in composite_cols:
        values = X_trans[col].to_numpy(dtype=float)
        if len(np.unique(values)) < 3:
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue

        effects = []
        centers = []
        counts = []
        for b, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            last = b == len(edges) - 2
            mask = (values >= low) & ((values <= high) if last else (values < high))
            counts.append(int(mask.sum()))
            if not np.any(mask):
                effects.append(0.0)
                centers.append((low + high) / 2)
                continue
            X_low = X_trans.loc[mask].copy()
            X_high = X_trans.loc[mask].copy()
            X_low[col] = low
            X_high[col] = high
            p_low = final_clf.predict_proba(X_low)[:, 1]
            p_high = final_clf.predict_proba(X_high)[:, 1]
            effects.append(float(np.mean(p_high - p_low)))
            centers.append((low + high) / 2)

        ale = np.cumsum(effects)
        # Centre so that the count-weighted mean effect over the data is zero.
        ale = ale - np.average(ale, weights=np.maximum(np.asarray(counts, dtype=float), 1e-12))
        temp = pd.DataFrame({"Feature": col, "Bin_Center_Preprocessed": centers, "ALE": ale})
        rows.append(temp)
        plt.figure(figsize=(6, 4))
        plt.plot(temp["Bin_Center_Preprocessed"], temp["ALE"], marker="o")
        plt.axhline(0, linewidth=1, linestyle="--")
        plt.xlabel(f"{col} after preprocessing")
        plt.ylabel("Accumulated local effect")
        plt.title(f"Approximate ALE: {col}")
        save_fig(f"LeakageFree_ALE_{col}.png")

    df_ale = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    save_csv(df_ale, "LeakageFree_Approx_ALE.csv")
    return df_ale


def lr_coefficient_bootstrap(model: Pipeline, X: pd.DataFrame, y: pd.Series, n_bootstrap: Optional[int] = None) -> pd.DataFrame:
    """Coefficients of the tuned LR pipeline (numeric inputs standardised) with bootstrap 95% intervals.

    The whole pipeline, including feature engineering and scaling, is refitted on each bootstrap sample.
    """
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP
    fitted = clone(model).fit(X, y)
    names = transformed_feature_names(fitted)
    point = pd.Series(fitted.named_steps["clf"].coef_.ravel(), index=names)
    rng = np.random.default_rng(RANDOM_STATE)
    draws = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        boot = clone(model).fit(X.iloc[idx], y.iloc[idx])
        draws.append(pd.Series(boot.named_steps["clf"].coef_.ravel(), index=transformed_feature_names(boot)))
    draws = pd.DataFrame(draws).reindex(columns=names)
    numeric = set(_numeric_selector(fitted.named_steps["features"].transform(X)))
    df = pd.DataFrame({
        "Feature": names,
        "Coefficient": point.values,
        "CI_95_Low": draws.quantile(0.025).values,
        "CI_95_High": draws.quantile(0.975).values,
        "Scale": ["standardised numeric" if n in numeric else "one-hot indicator" for n in names],
    }).sort_values("Coefficient", key=np.abs, ascending=False).reset_index(drop=True)
    save_csv(df, "LeakageFree_LR_Coefficients_Bootstrap.csv")
    return df


def select_best_tree_model(best_models: Dict[str, Pipeline], df_results: pd.DataFrame) -> Tuple[Optional[str], Optional[Pipeline]]:
    tree_models = ["CatBoost", "RF", "XGB", "GB", "DT"]
    ranked = df_results[df_results["Model"].isin(tree_models)].copy()
    if ranked.empty:
        return None, None
    model_name = ranked.iloc[0]["Model"]
    return model_name, best_models[model_name]


def shap_outputs(best_model: Pipeline, X_eval: pd.DataFrame, max_rows: int = 300):
    try:
        import shap
    except Exception as exc:  # pragma: no cover
        print(f"\nSHAP skipped: {exc}")
        return None

    final_clf = best_model.named_steps["clf"]
    if not hasattr(final_clf, "feature_importances_"):
        print("\nSHAP skipped: selected tree model does not expose feature_importances_.")
        return None

    X_trans_full = transformed_X(best_model, X_eval)
    X_trans = X_trans_full.sample(n=min(max_rows, len(X_trans_full)), random_state=RANDOM_STATE)

    try:
        explainer = shap.TreeExplainer(final_clf)
        shap_values = explainer.shap_values(X_trans)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        mean_abs = np.abs(shap_values).mean(axis=0)
        df_shap = pd.DataFrame({"Feature": X_trans.columns, "MeanAbsSHAP": mean_abs}).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
        save_csv(df_shap, "LeakageFree_SHAP_Global_Importance.csv")

        top = df_shap.head(20).iloc[::-1]
        plt.figure(figsize=(8, 6))
        plt.barh(top["Feature"], top["MeanAbsSHAP"])
        plt.xlabel("Mean absolute SHAP value")
        plt.ylabel("Feature")
        plt.title("SHAP Global Importance")
        save_fig("LeakageFree_SHAP_Global_Importance.png")

        full_prob = final_clf.predict_proba(X_trans_full)[:, 1]
        selected_positions = sorted(set([
            int(np.argmax(full_prob)),
            int(np.argsort(full_prob)[len(full_prob) // 2]),
            int(np.argmin(full_prob)),
        ]))
        local_X = X_trans_full.iloc[selected_positions]
        local_probs = full_prob[selected_positions]
        local_shap_values = explainer.shap_values(local_X)
        if isinstance(local_shap_values, list):
            local_shap_values = local_shap_values[-1]

        local_rows = []
        for case_number, (row_position, prob, shap_row) in enumerate(zip(selected_positions, local_probs, local_shap_values), start=1):
            case_df = pd.DataFrame({
                "Feature": local_X.columns,
                "Feature_Value": local_X.iloc[case_number - 1].to_numpy(),
                "SHAP_Value": shap_row,
                "Abs_SHAP_Value": np.abs(shap_row),
            }).sort_values("Abs_SHAP_Value", ascending=False).head(15).reset_index(drop=True)
            case_df["Case"] = case_number
            case_df["Original_Index"] = local_X.index[case_number - 1]
            case_df["Predicted_Risk"] = prob
            local_rows.append(case_df)

            signed = case_df.sort_values("SHAP_Value")
            plt.figure(figsize=(8, 6))
            plt.barh(signed["Feature"], signed["SHAP_Value"])
            plt.axvline(0, linewidth=1)
            plt.xlabel("SHAP value")
            plt.ylabel("Feature")
            plt.title(f"Local SHAP Explanation Case {case_number} Risk={prob:.3f}")
            save_fig(f"LeakageFree_Local_SHAP_Case_{case_number}.png")

        df_local = pd.concat(local_rows, ignore_index=True) if local_rows else pd.DataFrame()
        save_csv(df_local, "LeakageFree_Local_SHAP_Explanations.csv")
        return df_shap
    except Exception as exc:  # pragma: no cover
        print(f"\nSHAP failed and was skipped: {exc}")
        return None


MIN_GROUP_N = 30
MIN_GROUP_LEAVERS = 5
NOMINAL_SUBGROUPS = ["Department", "EducationField", "JobRole"]


def pool_small_subgroups(fairness_test: pd.DataFrame) -> pd.DataFrame:
    """Pool sparse subgroup categories so reported groups have at least MIN_GROUP_N employees.

    Nominal categories below the threshold are pooled into "Other (pooled)"; job levels 3-5 are merged.
    """
    data = fairness_test.copy()
    for col in NOMINAL_SUBGROUPS:
        if col in data.columns:
            counts = data[col].value_counts()
            small = counts[counts < MIN_GROUP_N].index
            data[col] = data[col].astype(str).where(~data[col].isin(small), "Other (pooled)")
    if "JobLevel" in data.columns:
        data["JobLevel"] = data["JobLevel"].map(lambda v: "3-5" if v >= 3 else str(v))
    return data


def fairness_analysis(
    predictor_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fairness_test: pd.DataFrame,
    threshold: float = 0.50,
    filename: str = "LeakageFree_Fairness_Subgroup_Analysis.csv",
) -> pd.DataFrame:
    y_prob = get_probabilities(predictor_model, X_test)
    y_pred = (y_prob >= threshold).astype(int)

    data = fairness_test.copy()
    data["y_true"] = np.asarray(y_test).astype(int)
    data["y_pred"] = y_pred
    data["y_prob"] = y_prob

    subgroup_cols = [c for c in ["Gender", "AgeBand", "JobLevel", "Department", "EducationField", "MaritalStatus", "JobRole"] if c in data.columns]
    rows = []

    for subgroup in subgroup_cols:
        for group_value, group_df in data.groupby(subgroup, observed=False):
            if len(group_df) < MIN_GROUP_N:
                continue
            y_true_g = group_df["y_true"].to_numpy()
            y_pred_g = group_df["y_pred"].to_numpy()
            y_prob_g = group_df["y_prob"].to_numpy()
            tn, fp, fn, tp = confusion_matrix(y_true_g, y_pred_g, labels=[0, 1]).ravel()
            leavers = int(tp + fn)
            # Error rates are reported only where the group contains enough leavers to estimate them.
            enough = leavers >= MIN_GROUP_LEAVERS
            fnr_ci = wilson_interval(fn, leavers) if enough else (np.nan, np.nan)
            fpr_ci = wilson_interval(fp, fp + tn) if enough else (np.nan, np.nan)
            rows.append({
                "Subgroup_Variable": subgroup,
                "Group": group_value,
                "N": len(group_df),
                "Leavers": leavers,
                "Positive_Rate_Actual": np.mean(y_true_g),
                "Mean_Predicted_Risk": np.mean(y_prob_g),
                "PR_AUC": average_precision_score(y_true_g, y_prob_g) if enough else np.nan,
                "Recall": recall_score(y_true_g, y_pred_g, zero_division=0) if enough else np.nan,
                "False_Positive_Rate": fp / (fp + tn) if enough and (fp + tn) > 0 else np.nan,
                "FPR_CI_Low": fpr_ci[0],
                "FPR_CI_High": fpr_ci[1],
                "False_Negative_Rate": fn / leavers if enough else np.nan,
                "FNR_CI_Low": fnr_ci[0],
                "FNR_CI_High": fnr_ci[1],
                "Brier_Score": brier_score_loss(y_true_g, y_prob_g),
                "ECE": expected_calibration_error(y_true_g, y_prob_g),
            })

    df_fairness = pd.DataFrame(rows)
    df_fairness.insert(0, "Threshold", threshold)
    save_csv(df_fairness, filename)
    print(f"\n============= Fairness and Bias Analysis (threshold = {threshold:.3f}) =============")
    print(df_fairness)
    return df_fairness


def composite_fairness_amplification(base_model: Pipeline, predictor_model, X_test: pd.DataFrame, fairness_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_engineer = base_model.named_steps["features"]
    engineered = feature_engineer.transform(X_test)
    y_prob = get_probabilities(predictor_model, X_test)

    composite_cols = [c for c in feature_engineer.composite_cols_ if c in engineered.columns]
    subgroup_cols = [c for c in ["Gender", "AgeBand", "JobLevel", "Department", "EducationField", "MaritalStatus", "JobRole"] if c in fairness_test.columns]

    data = fairness_test.copy()
    data["Predicted_Risk"] = y_prob
    for col in composite_cols:
        data[col] = engineered[col]

    rows = []
    for subgroup in subgroup_cols:
        for group_value, group_df in data.groupby(subgroup, observed=False):
            if len(group_df) < MIN_GROUP_N:
                continue
            for composite in composite_cols:
                if pd.api.types.is_numeric_dtype(group_df[composite]):
                    corr = group_df[[composite, "Predicted_Risk"]].corr().iloc[0, 1]
                    rows.append({
                        "Subgroup_Variable": subgroup,
                        "Group": group_value,
                        "Composite": composite,
                        "N": len(group_df),
                        "Mean_Composite": group_df[composite].mean(),
                        "SD_Composite": group_df[composite].std(),
                        "Mean_Predicted_Risk": group_df["Predicted_Risk"].mean(),
                        "Composite_Risk_Correlation": corr,
                    })

    df_amp = pd.DataFrame(rows)
    if not df_amp.empty:
        spread_rows = []
        for (subgroup, composite), temp in df_amp.groupby(["Subgroup_Variable", "Composite"]):
            spread_rows.append({
                "Subgroup_Variable": subgroup,
                "Composite": composite,
                "Max_Group_Mean": temp["Mean_Composite"].max(),
                "Min_Group_Mean": temp["Mean_Composite"].min(),
                "Group_Mean_Spread": temp["Mean_Composite"].max() - temp["Mean_Composite"].min(),
                "Risk_Spread": temp["Mean_Predicted_Risk"].max() - temp["Mean_Predicted_Risk"].min(),
                "N_Groups": temp["Group"].nunique(),
                "Min_Group_N": int(temp["N"].min()),
            })
        df_spread = pd.DataFrame(spread_rows)
    else:
        df_spread = pd.DataFrame()

    save_csv(df_amp, "LeakageFree_Composite_Fairness_ByGroup.csv")
    save_csv(df_spread, "LeakageFree_Composite_Fairness_Spread.csv")
    return df_amp, df_spread


DEMOGRAPHIC_INPUTS = ["Age", "Gender", "MaritalStatus"]


def demographic_exclusion_sensitivity(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fairness_test: pd.DataFrame,
    feature_mode: str = "additive",
    calibration: str = "isotonic",
) -> pd.DataFrame:
    """Refit the tuned LR pipeline with and without protected/demographic inputs.

    Subgroup risk spreads use calibrated probabilities (the final model's calibration method), matching Table 10.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    subgroup_rows = []
    for label, drop_cols in [("With demographic inputs", []), ("Without Age, Gender, MaritalStatus", DEMOGRAPHIC_INPUTS)]:
        Xtr = X_train.drop(columns=[c for c in drop_cols if c in X_train.columns])
        Xte = X_test.drop(columns=[c for c in drop_cols if c in X_test.columns])
        pipe = make_pipeline(
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, class_weight="balanced"),
            needs_scaler=True, feature_mode=feature_mode, robust=True,
        )
        grid = GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]},
                            cv=cv, scoring="average_precision", n_jobs=-1)
        grid.fit(Xtr, y_train)
        prob = get_probabilities(grid.best_estimator_, Xte)
        if calibration != "Uncalibrated":
            calibrated = make_calibrator(clone(grid.best_estimator_), method=calibration, cv=3).fit(Xtr, y_train)
            prob_cal = get_probabilities(calibrated, Xte)
        else:
            prob_cal = prob
        row = metric_row("LR", y_test, prob, threshold=0.50)
        row["Specification"] = label
        row["CV_Best_PR_AUC"] = grid.best_score_
        row["Best_C"] = grid.best_params_["clf__C"]
        row["Best_Class_Weight"] = str(grid.best_params_["clf__class_weight"])
        row["Calibrated_PR_AUC"] = average_precision_score(y_test, prob_cal)
        row["Calibrated_ROC_AUC"] = roc_auc_score(y_test, prob_cal)
        row["Calibrated_Brier"] = brier_score_loss(y_test, prob_cal)
        row["Calibration"] = calibration
        rows.append(row)
        temp = fairness_test.copy()
        temp["Predicted_Risk"] = prob_cal
        for var in ["Gender", "AgeBand", "MaritalStatus"]:
            if var in temp.columns:
                means = temp.groupby(var, observed=False)["Predicted_Risk"].mean()
                subgroup_rows.append({"Specification": label, "Subgroup_Variable": var,
                                      "Risk_Spread": float(means.max() - means.min()),
                                      **{f"Mean_{k}": float(v) for k, v in means.items()}})
    df = pd.DataFrame(rows)
    save_csv(df, "LeakageFree_Demographic_Exclusion_Sensitivity.csv")
    save_csv(pd.DataFrame(subgroup_rows), "LeakageFree_Demographic_Exclusion_Subgroup_Risk.csv")
    print("\n============= Demographic-exclusion sensitivity =============")
    print(df[["Specification", "CV_Best_PR_AUC", "PR_AUC", "ROC_AUC", "Brier_Score"]])
    return df


# ---------------------------------------------------------------------------
# Ablation and imbalance-strategy comparisons
# ---------------------------------------------------------------------------

def evaluate_cv_regime(
    X: pd.DataFrame,
    y: pd.Series,
    regime_name: str,
    feature_mode: str = "substitution",
    robust: bool = True,
    sampler: bool = False,
    pay_variant: str = "median_ratio",
    satisfaction_variant: str = "average",
    use_class_weights: bool = True,
    estimator_name: str = "CatBoost",
    lr_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    needs_scaler = False
    if estimator_name == "LR":
        # Same configuration as the grid-selected main-analysis model; use_class_weights=False reverses its weighting.
        lr_params = lr_params or {"C": 1.0, "class_weight": "balanced"}
        selected_cw = lr_params.get("class_weight")
        reversed_cw = None if selected_cw == "balanced" else "balanced"
        estimator = LogisticRegression(
            C=float(lr_params.get("C", 1.0)), max_iter=3000, random_state=RANDOM_STATE,
            class_weight=selected_cw if use_class_weights else reversed_cw,
        )
        needs_scaler = True
    elif CatBoostClassifier is not None:
        cb_kwargs: Dict[str, Any] = {"verbose": 0, "random_state": RANDOM_STATE, "allow_writing_files": False}
        if use_class_weights:
            cb_kwargs["auto_class_weights"] = "Balanced"
        estimator = CatBoostClassifier(**cb_kwargs)
    else:
        estimator_name = "RF"
        estimator = RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced" if use_class_weights else None)

    model = make_pipeline(
        estimator,
        needs_scaler=needs_scaler,
        feature_mode=feature_mode,
        robust=robust,
        sampler=sampler,
        pay_variant=pay_variant,
        satisfaction_variant=satisfaction_variant,
    )

    rows = []
    for fold_id, (train_idx, val_idx) in enumerate(rskf.split(X, y), start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model_cv = clone(model)
        model_cv.fit(X_tr, y_tr)
        y_prob = get_probabilities(model_cv, X_val)
        row = metric_row(estimator_name, y_val, y_prob, threshold=0.50)
        row["Feature_Regime"] = regime_name
        row["Fold"] = fold_id
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_significance(df_all: pd.DataFrame, test_train_ratio: float = 0.25) -> pd.DataFrame:
    """Paired corrected resampled t-tests (Holm-adjusted within model and metric).

    Every regime is compared with the raw baseline, and additive with substitution composites.
    """
    rows = []
    for model_name, temp in df_all.groupby("Model"):
        for metric in ["PR_AUC", "ROC_AUC"]:
            wide = temp.pivot(index="Fold", columns="Feature_Regime", values=metric)
            pairs = [(r, "Raw baseline") for r in wide.columns if r != "Raw baseline"]
            if {"Additive composites", "Substitution composites"}.issubset(wide.columns):
                pairs.append(("Additive composites", "Substitution composites"))
            block = []
            for a, b in pairs:
                diffs = (wide[a] - wide[b]).dropna()
                t_stat, p_value, ci_low, ci_high = corrected_resampled_test_ci(diffs, test_train_ratio)
                block.append({
                    "Model": model_name, "Metric": metric, "Regime_A": a, "Regime_B": b,
                    "Mean_Diff": float(diffs.mean()), "SD_Diff": float(diffs.std(ddof=1)),
                    "CI_95_Low": ci_low, "CI_95_High": ci_high,
                    "Corrected_t": t_stat, "P_Value": p_value,
                })
            adjusted = holm_adjust([r["P_Value"] for r in block])
            for r, p_adj in zip(block, adjusted):
                r["P_Holm"] = float(p_adj)
            rows.extend(block)
    df_tests = pd.DataFrame(rows)
    save_csv(df_tests, "LeakageFree_Ablation_Significance.csv")
    print("\n============= Ablation significance (corrected resampled t-test, Holm) =============")
    print(df_tests)
    return df_tests


def ablation_study(
    X: pd.DataFrame,
    y: pd.Series,
    estimators: Iterable[str] = ("CatBoost", "LR"),
    lr_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    regimes = [
        ("Raw baseline", "raw", False, "median_ratio", "average", False, True),
        ("Additive composites", "additive", True, "median_ratio", "average", False, True),
        ("Substitution composites", "substitution", False, "median_ratio", "average", False, True),
        ("Engineered-only", "engineered_only", True, "median_ratio", "average", False, True),
        ("Robust composites winsorized", "substitution", True, "median_ratio", "average", False, True),
        ("Robust pay MAD-z", "substitution", True, "mad_z", "average", False, True),
        ("Robust pay quantile-rank", "substitution", True, "quantile_rank", "average", False, True),
        ("Factor-score satisfaction", "substitution", True, "median_ratio", "factor", False, True),
        ("Constituent-removed control", "constituent_removed", False, "median_ratio", "average", False, True),
        ("Raw baseline, reversed class weighting", "raw", False, "median_ratio", "average", False, False),
    ]

    results = []
    for estimator_name in estimators:
        for regime_name, feature_mode, robust, pay_variant, satisfaction_variant, sampler, use_class_weights in regimes:
            print(f"\nRunning ablation regime: {regime_name} ({estimator_name})")
            results.append(evaluate_cv_regime(
                X,
                y,
                regime_name=regime_name,
                feature_mode=feature_mode,
                robust=robust,
                sampler=sampler,
                pay_variant=pay_variant,
                satisfaction_variant=satisfaction_variant,
                use_class_weights=use_class_weights,
                estimator_name=estimator_name,
                lr_params=lr_params,
            ))

    df_all = pd.concat(results, ignore_index=True)
    ablation_significance(df_all)
    df_summary = df_all.groupby(["Model", "Feature_Regime"]).agg({
        "PR_AUC": ["mean", "std"],
        "ROC_AUC": ["mean", "std"],
        "Recall": ["mean", "std"],
        "Precision": ["mean", "std"],
        "F1": ["mean", "std"],
        "Balanced_Accuracy": ["mean", "std"],
        "MCC": ["mean", "std"],
        "Brier_Score": ["mean", "std"],
        "ECE": ["mean", "std"],
    })

    save_csv(df_all, "LeakageFree_Ablation_All_Folds.csv")
    df_summary.to_csv(OUTPUT_DIR / "LeakageFree_Ablation_Mean_SD.csv")
    print("\n============= Ablation Study: Mean +/- SD =============")
    print(df_summary)
    return df_all, df_summary


def evaluate_imbalance_strategy(X: pd.DataFrame, y: pd.Series, strategy_name: str, feature_mode: str = "additive") -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    rows = []

    for fold_id, (train_idx, val_idx) in enumerate(rskf.split(X, y), start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        if CatBoostClassifier is not None:
            base_estimator = CatBoostClassifier(verbose=0, random_state=RANDOM_STATE, allow_writing_files=False)
            weighted_estimator = CatBoostClassifier(verbose=0, random_state=RANDOM_STATE, auto_class_weights="Balanced", allow_writing_files=False)
        else:
            base_estimator = RandomForestClassifier(random_state=RANDOM_STATE)
            weighted_estimator = RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")

        threshold = 0.50

        if strategy_name == "No resampling":
            model = make_pipeline(base_estimator, feature_mode=feature_mode, robust=True, sampler=False)
            model.fit(X_tr, y_tr)
            y_prob = get_probabilities(model, X_val)
            model_label = "CatBoost" if CatBoostClassifier is not None else "RF"

        elif strategy_name == "Class weights":
            model = make_pipeline(weighted_estimator, feature_mode=feature_mode, robust=True, sampler=False)
            model.fit(X_tr, y_tr)
            y_prob = get_probabilities(model, X_val)
            model_label = "CatBoost" if CatBoostClassifier is not None else "RF"

        elif strategy_name == "SMOTE-Tomek":
            model = make_pipeline(base_estimator, feature_mode=feature_mode, robust=True, sampler=True)
            model.fit(X_tr, y_tr)
            y_prob = get_probabilities(model, X_val)
            model_label = "CatBoost" if CatBoostClassifier is not None else "RF"

        elif strategy_name == "SMOTENC":
            feature_engineer = CompositeFeatureEngineer(mode=feature_mode, robust=True)
            X_tr_fe = feature_engineer.fit_transform(X_tr)
            X_val_fe = feature_engineer.transform(X_val)
            categorical_cols = X_tr_fe.select_dtypes(include=["object", "category"]).columns.tolist()
            categorical_indices = [X_tr_fe.columns.get_loc(c) for c in categorical_cols]
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            if categorical_cols:
                X_tr_fe[categorical_cols] = encoder.fit_transform(X_tr_fe[categorical_cols])
                X_val_fe[categorical_cols] = encoder.transform(X_val_fe[categorical_cols])
            sampler = SMOTENC(categorical_features=categorical_indices, random_state=RANDOM_STATE)
            X_res, y_res = sampler.fit_resample(X_tr_fe, y_tr)
            model = clone(base_estimator)
            model.fit(X_res, y_res)
            y_prob = model.predict_proba(X_val_fe)[:, 1]
            model_label = "CatBoost" if CatBoostClassifier is not None else "RF"

        elif strategy_name == "Threshold tuning":
            base_model = make_pipeline(weighted_estimator, feature_mode=feature_mode, robust=True, sampler=False)
            y_prob_train = oof_probabilities(base_model, X_tr, y_tr, n_splits=3, calibration="sigmoid")
            strategies = threshold_strategies_from_predictions(y_tr, y_prob_train)
            threshold = strategies.get("F1_Optimised", 0.50)
            model = make_calibrator(clone(base_model), method="sigmoid", cv=3)
            model.fit(X_tr, y_tr)
            y_prob = get_probabilities(model, X_val)
            model_label = "CatBoost" if CatBoostClassifier is not None else "RF"

        elif strategy_name == "Balanced Random Forest":
            if BalancedRandomForestClassifier is None:
                continue
            model = make_pipeline(
                BalancedRandomForestClassifier(random_state=RANDOM_STATE),
                feature_mode=feature_mode,
                robust=True,
                sampler=False,
            )
            model.fit(X_tr, y_tr)
            y_prob = get_probabilities(model, X_val)
            model_label = "BalancedRandomForest"

        else:
            raise ValueError(f"Unknown imbalance strategy: {strategy_name}")

        row = metric_row(model_label, y_val, y_prob, threshold=threshold)
        row["Imbalance_Strategy"] = strategy_name
        row["Fold"] = fold_id
        rows.append(row)

    return pd.DataFrame(rows)


def imbalance_strategy_comparison(X: pd.DataFrame, y: pd.Series, feature_mode: str = "additive") -> Tuple[pd.DataFrame, pd.DataFrame]:
    strategies = [
        "No resampling",
        "Class weights",
        "Balanced Random Forest",
        "SMOTE-Tomek",
        "SMOTENC",
        "Threshold tuning",
    ]

    results = []
    status_rows = []
    for strategy in strategies:
        print(f"\nRunning imbalance strategy: {strategy}")
        result = evaluate_imbalance_strategy(X, y, strategy, feature_mode=feature_mode)
        if result.empty:
            status_rows.append({
                "Imbalance_Strategy": strategy,
                "Status": "Skipped",
                "Reason": "BalancedRandomForestClassifier unavailable" if strategy == "Balanced Random Forest" else "No valid folds returned",
            })
        else:
            status_rows.append({"Imbalance_Strategy": strategy, "Status": "Executed", "Reason": ""})
            results.append(result)

    df_status = pd.DataFrame(status_rows)
    save_csv(df_status, "LeakageFree_Imbalance_Strategy_Status.csv")

    if not results:
        return pd.DataFrame(), pd.DataFrame()

    df_all = pd.concat(results, ignore_index=True)
    df_summary = df_all.groupby("Imbalance_Strategy").agg({
        "PR_AUC": ["mean", "std"],
        "ROC_AUC": ["mean", "std"],
        "Recall": ["mean", "std"],
        "Precision": ["mean", "std"],
        "F1": ["mean", "std"],
        "Balanced_Accuracy": ["mean", "std"],
        "MCC": ["mean", "std"],
        "Brier_Score": ["mean", "std"],
        "ECE": ["mean", "std"],
    })

    save_csv(df_all, "LeakageFree_Imbalance_Strategy_All_Folds.csv")
    df_summary.to_csv(OUTPUT_DIR / "LeakageFree_Imbalance_Strategy_Mean_SD.csv")
    print("\n============= Imbalance Strategy Comparison: Mean +/- SD =============")
    print(df_summary)
    return df_all, df_summary


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_runtime_globals(args)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Input file not found: {data_path}")

    df, fairness_meta = load_clean_data(data_path)
    descriptive_outputs(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=0.8,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    fairness_test = pool_small_subgroups(fairness_meta.loc[X_test.index].copy())

    construct_validity_outputs(X_train)
    composite_diagnostics(X_train, X_test)

    # Primary main-model design: robust composite features (regime set by --feature-mode),
    # class weighting, PR-AUC tuning, no synthetic oversampling by default.
    best_models, df_results = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        feature_mode=args.feature_mode,
        robust=True,
        sampler=False,
        pay_variant="median_ratio",
        satisfaction_variant="average",
        use_class_weights=True,
    )

    if not args.skip_ensemble:
        best_models, df_results = add_soft_voting_ensemble(best_models, df_results, X_train, X_test, y_train, y_test)

    # The final model is the best single pipeline: the explanation analyses below need its
    # feature-engineering and preprocessing steps, which the ensemble does not expose as one pipeline.
    single_results = df_results[df_results["Model"] != ENSEMBLE_NAME]
    cv_best_name = single_results.iloc[0]["Model"]
    if args.final_model == "auto" or args.final_model not in best_models:
        best_model_name = cv_best_name
    else:
        best_model_name = args.final_model
    if best_model_name != cv_best_name:
        print(f"\nFinal model pre-specified as {best_model_name}; highest CV PR-AUC among single models: {cv_best_name}")
    best_base_model = best_models[best_model_name]
    single_models = {name: model for name, model in best_models.items() if name != ENSEMBLE_NAME}
    print(f"\nFinal model: {best_model_name}")

    df_cal, df_curves, df_selection, calibrated_models, selected_methods = calibration_analysis(
        best_models, X_train, X_test, y_train, y_test
    )
    df_thresholds = calibrated_threshold_analysis(best_models, calibrated_models, selected_methods, X_train, y_train, X_test, y_test)
    decision_curve_analysis(calibrated_models, X_test, y_test)
    bootstrap_uncertainty(calibrated_models, X_test, y_test, reference=best_model_name)
    delong_model_comparison(calibrated_models, X_test, y_test, reference=best_model_name)

    feature_importance_outputs(single_models, X_test, y_test)
    composite_permutation_importance(best_base_model, X_test, y_test)
    foldwise_feature_importance_stability(best_base_model, X_train, y_train)
    anova_train_only(best_base_model, X_train, y_train)

    best_predictor = calibrated_models.get(best_model_name, best_base_model)
    risk_stratification_analysis(best_predictor, X_test, y_test)
    composite_response_curves(best_base_model, best_predictor, X_train)
    approximate_ale_plots(best_base_model, X_train)
    if best_model_name == "LR":
        lr_coefficient_bootstrap(best_base_model, X_train, y_train)
    risk_space_surface(best_base_model, best_predictor, X_train, y_train)

    if not args.skip_shap:
        tree_model_name, tree_model = select_best_tree_model(best_models, df_results)
        if tree_model is not None:
            print(f"\nRunning SHAP on best tree model by PR-AUC: {tree_model_name}")
            shap_outputs(tree_model, X_test)

    # Use the selected calibrated predictor for prediction-based fairness metrics.
    fairness_analysis(best_predictor, X_test, y_test, fairness_test, threshold=0.50)
    # Repeat at the operational threshold chosen from out-of-fold training predictions (F1-optimised).
    operational = df_thresholds[
        (df_thresholds["Model"] == best_model_name) & (df_thresholds["Threshold_Strategy"] == "F1_Optimised")
    ]
    if not operational.empty:
        fairness_analysis(
            best_predictor, X_test, y_test, fairness_test,
            threshold=float(operational["Threshold"].iloc[0]),
            filename="LeakageFree_Fairness_Subgroup_Analysis_F1Threshold.csv",
        )
    composite_fairness_amplification(best_base_model, best_predictor, X_test, fairness_test)

    demographic_exclusion_sensitivity(
        X_train, X_test, y_train, y_test, fairness_test, feature_mode=args.feature_mode,
        calibration=selected_methods.get("LR", "isotonic"),
    )

    # Ablation and imbalance comparisons use the training split only, so the test set plays no part
    # in choosing the feature regime or the imbalance strategy. LR uses the grid-selected configuration.
    lr_selected = best_models["LR"].named_steps["clf"].get_params() if "LR" in best_models else {}
    if not args.skip_ablation:
        ablation_study(X_train, y_train, lr_params={"C": lr_selected.get("C", 1.0), "class_weight": lr_selected.get("class_weight")})

    if not args.skip_imbalance:
        imbalance_strategy_comparison(X_train, y_train, feature_mode=args.feature_mode)

    print(f"\nAll outputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
