#!/usr/bin/env python3
"""
Hyperparameter-optimisation sensitivity analysis for the revised attrition manuscript.

Compares, under nested repeated cross-validation, three tuning levels for each model family:
    Default  - library defaults (plus the class weighting used in the main pipeline)
    Grid     - the GridSearchCV search spaces reported in Appendix A, Table A1
    Bayesian - Optuna TPE search over wider spaces (class weighting tuned as a hyperparameter)
and a soft-voting ensemble of the tuned LR, SVM and CatBoost models.

All tuning happens inside the outer training folds, so the outer-fold scores are unbiased
estimates of the performance each tuning strategy delivers.

Example:
    python revision_optimisation_analysis.py --data RawDataset.csv --out outputs_revision_optimisation
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, train_test_split

import revised_leakage_free_turnover_pipeline as base

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATURE_MODE = "additive"
ENSEMBLE_MEMBERS = ["LR", "SVM", "CatBoost"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested-CV optimisation sensitivity analysis.")
    parser.add_argument("--data", type=str, default="RawDataset.csv")
    parser.add_argument("--out", type=str, default="outputs_revision_optimisation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=2)
    parser.add_argument("--trials", type=int, default=40, help="Optuna trials per model per outer fold")
    parser.add_argument("--models", type=str, default="LR,SVM,KNN,DT,RF,GB,XGB,CatBoost")
    parser.add_argument("--use-all-rows", action="store_true",
                        help="Run on all 1,470 rows (previous behaviour); default uses the 80%% training split only")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Bayesian (TPE) search spaces. Keys are pipeline parameter names.
# ---------------------------------------------------------------------------

def _sklearn_before(major: int, minor: int) -> bool:
    import sklearn

    parts = sklearn.__version__.split(".")
    return (int(parts[0]), int(parts[1])) < (major, minor)


def space_lr(trial: optuna.Trial, spw: float) -> Dict:
    params = {
        "clf__solver": "saga",
        "clf__C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "clf__l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "clf__class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    # Before scikit-learn 1.8, l1_ratio is ignored unless the elastic-net penalty is requested explicitly.
    if _sklearn_before(1, 8):
        params["clf__penalty"] = "elasticnet"
    return params


def space_svm(trial: optuna.Trial, spw: float) -> Dict:
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf"])
    params = {
        "clf__kernel": kernel,
        "clf__C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "clf__class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    if kernel == "rbf":
        params["clf__gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
    return params


def space_knn(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__n_neighbors": trial.suggest_int("n_neighbors", 3, 75),
        "clf__weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "clf__p": trial.suggest_categorical("p", [1, 2]),
    }


def space_dt(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "clf__max_depth": trial.suggest_int("max_depth", 2, 15),
        "clf__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 60),
        "clf__ccp_alpha": trial.suggest_float("ccp_alpha", 1e-5, 1e-1, log=True),
        "clf__class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def space_rf(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "clf__max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8, 12, 16]),
        "clf__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "clf__max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        "clf__class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
    }


def space_gb(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "clf__learning_rate": trial.suggest_float("learning_rate", 5e-3, 0.2, log=True),
        "clf__max_depth": trial.suggest_int("max_depth", 2, 5),
        "clf__subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "clf__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        "clf__max_features": trial.suggest_categorical("max_features", ["sqrt", None]),
    }


def space_xgb(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "clf__learning_rate": trial.suggest_float("learning_rate", 5e-3, 0.3, log=True),
        "clf__max_depth": trial.suggest_int("max_depth", 2, 6),
        "clf__min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "clf__subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "clf__colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "clf__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "clf__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "clf__scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, spw]),
    }


def space_catboost(trial: optuna.Trial, spw: float) -> Dict:
    return {
        "clf__iterations": trial.suggest_int("iterations", 200, 1000, step=100),
        "clf__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "clf__depth": trial.suggest_int("depth", 3, 8),
        "clf__l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "clf__random_strength": trial.suggest_float("random_strength", 1e-2, 10.0, log=True),
        "clf__bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "clf__auto_class_weights": trial.suggest_categorical("auto_class_weights", ["None", "Balanced"]),
    }


SPACES: Dict[str, Callable] = {
    "LR": space_lr,
    "SVM": space_svm,
    "KNN": space_knn,
    "DT": space_dt,
    "RF": space_rf,
    "GB": space_gb,
    "XGB": space_xgb,
    "CatBoost": space_catboost,
}


def single_threaded(pipeline):
    """Force tree libraries onto one thread so that CV folds can run in parallel."""
    clf = pipeline.named_steps["clf"]
    params = clf.get_params()
    if "thread_count" in params or clf.__class__.__name__ == "CatBoostClassifier":
        pipeline.set_params(clf__thread_count=1)
    elif "n_jobs" in params:
        pipeline.set_params(clf__n_jobs=1)
    return pipeline


def apply_params(pipeline, params: Dict):
    """Clone the pipeline and set tuned parameters; CatBoost needs its class-weight key removed, not set to None."""
    model = clone(pipeline)
    params = dict(params)
    if params.get("clf__auto_class_weights") == "None":
        params.pop("clf__auto_class_weights")
        clf = model.named_steps["clf"]
        kept = {k: v for k, v in clf.get_params().items() if k != "auto_class_weights"}
        model.set_params(clf=clf.__class__(**kept))
    return model.set_params(**params)


def bayesian_search(pipeline, name: str, X, y, n_trials: int, seed: int, spw: float):
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        model = apply_params(pipeline, SPACES[name](trial, spw))
        scores = cross_val_score(model, X, y, cv=inner_cv, scoring="average_precision", n_jobs=1, error_score=np.nan)
        return float(np.nanmean(scores)) if np.isfinite(scores).any() else 0.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    best_model = apply_params(pipeline, SPACES[name](optuna.trial.FixedTrial(study.best_params), spw))
    best_model.fit(X, y)
    return best_model, study.best_value, study.best_params


def corrected_resampled_ttest(diffs: np.ndarray, n_train: int, n_test: int):
    """Nadeau and Bengio (2003) corrected repeated-CV t-test for paired score differences."""
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)
    if k < 2 or np.var(diffs, ddof=1) == 0:
        return np.nan, np.nan
    corrected_var = (1.0 / k + n_test / n_train) * np.var(diffs, ddof=1)
    t_stat = np.mean(diffs) / np.sqrt(corrected_var)
    p_value = 2 * stats.t.sf(np.abs(t_stat), df=k - 1)
    return float(t_stat), float(p_value)


def run_fold(fold_id: int, train_idx, test_idx, X, y, args, model_names):
    base.RANDOM_STATE = args.seed
    fold_rows: List[Dict] = []
    param_rows: List[Dict] = []
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
    spw = base.get_scale_pos_weight(y_tr)
    configs = base.get_model_configs(y_tr, feature_mode=FEATURE_MODE, robust=True, use_class_weights=True)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_probs: Dict[str, Dict[str, np.ndarray]] = {"Grid": {}, "Bayesian": {}}

    for name in model_names:
        if name not in configs:
            continue
        pipeline, grid = configs[name]
        pipeline = single_threaded(pipeline)
        results = {}

        t0 = time.time()
        default_model = clone(pipeline).fit(X_tr, y_tr)
        results["Default"] = (default_model, np.nan, "{}", time.time() - t0)

        t0 = time.time()
        search = GridSearchCV(clone(pipeline), grid, cv=inner_cv, scoring="average_precision", n_jobs=1, refit=True)
        search.fit(X_tr, y_tr)
        results["Grid"] = (search.best_estimator_, search.best_score_, str(search.best_params_), time.time() - t0)

        t0 = time.time()
        bayes_model, bayes_score, bayes_params = bayesian_search(pipeline, name, X_tr, y_tr, args.trials, args.seed + fold_id, spw)
        results["Bayesian"] = (bayes_model, bayes_score, str(bayes_params), time.time() - t0)

        for strategy, (model, inner_score, params, seconds) in results.items():
            prob = base.get_probabilities(model, X_te)
            if strategy in fold_probs:
                fold_probs[strategy][name] = prob
            fold_rows.append({
                "Fold": fold_id,
                "Model": name,
                "Tuning": strategy,
                "Inner_CV_PR_AUC": inner_score,
                "Outer_PR_AUC": average_precision_score(y_te, prob),
                "Outer_ROC_AUC": roc_auc_score(y_te, prob),
                "Outer_Brier": brier_score_loss(y_te, prob),
                "Seconds": seconds,
            })
            param_rows.append({"Fold": fold_id, "Model": name, "Tuning": strategy, "Params": params})
        print(f"Fold {fold_id} {name}: " + ", ".join(
            f"{s}={average_precision_score(y_te, base.get_probabilities(m, X_te)):.3f}" for s, (m, *_ ) in results.items()
        ), flush=True)

    for strategy, probs in fold_probs.items():
        members = [m for m in ENSEMBLE_MEMBERS if m in probs]
        if len(members) < 2:
            continue
        prob = np.mean([probs[m] for m in members], axis=0)
        fold_rows.append({
            "Fold": fold_id,
            "Model": "Ensemble(" + "+".join(members) + ")",
            "Tuning": strategy,
            "Inner_CV_PR_AUC": np.nan,
            "Outer_PR_AUC": average_precision_score(y_te, prob),
            "Outer_ROC_AUC": roc_auc_score(y_te, prob),
            "Outer_Brier": brier_score_loss(y_te, prob),
            "Seconds": np.nan,
        })


    return fold_rows, param_rows


def main() -> None:
    args = parse_args()
    base.RANDOM_STATE = args.seed
    base.OUTPUT_DIR = Path(args.out)
    base.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    df, _ = base.load_clean_data(Path(args.data))
    X = df.drop(columns=[base.TARGET_COL])
    y = df[base.TARGET_COL]
    if not args.use_all_rows:
        # Same stratified 80/20 split as the main pipeline; the held-out test set is never used here.
        X, _, y, _ = train_test_split(X, y, train_size=0.8, stratify=y, random_state=args.seed)
    print(f"Nested cross-validation on {len(y)} rows ({int(y.sum())} leavers)")

    outer_cv = RepeatedStratifiedKFold(n_splits=args.outer_splits, n_repeats=args.outer_repeats, random_state=args.seed)
    folds = list(enumerate(outer_cv.split(X, y), start=1))
    outputs = Parallel(n_jobs=min(len(folds), 10), verbose=10)(
        delayed(run_fold)(fold_id, tr, te, X, y, args, model_names) for fold_id, (tr, te) in folds
    )
    fold_rows = [row for rows, _ in outputs for row in rows]
    param_rows = [row for _, rows in outputs for row in rows]
    pd.DataFrame(fold_rows).to_csv(base.OUTPUT_DIR / "Optimisation_NestedCV_AllFolds.csv", index=False)
    pd.DataFrame(param_rows).to_csv(base.OUTPUT_DIR / "Optimisation_Selected_Params.csv", index=False)

    df_folds = pd.DataFrame(fold_rows)
    summary = df_folds.groupby(["Model", "Tuning"]).agg(
        PR_AUC_Mean=("Outer_PR_AUC", "mean"),
        PR_AUC_SD=("Outer_PR_AUC", "std"),
        ROC_AUC_Mean=("Outer_ROC_AUC", "mean"),
        ROC_AUC_SD=("Outer_ROC_AUC", "std"),
        Brier_Mean=("Outer_Brier", "mean"),
        Inner_CV_PR_AUC_Mean=("Inner_CV_PR_AUC", "mean"),
        Seconds_Mean=("Seconds", "mean"),
    ).reset_index()
    summary.to_csv(base.OUTPUT_DIR / "Optimisation_NestedCV_Summary.csv", index=False)

    n_total = len(y)
    n_test = n_total // args.outer_splits
    n_train = n_total - n_test
    test_rows = []
    for model_name, temp in df_folds.groupby("Model"):
        wide = temp.pivot(index="Fold", columns="Tuning", values="Outer_PR_AUC")
        for a, b in [("Grid", "Default"), ("Bayesian", "Grid"), ("Bayesian", "Default")]:
            if a in wide.columns and b in wide.columns:
                diffs = (wide[a] - wide[b]).dropna().to_numpy()
                t_stat, p_value, ci_low, ci_high = base.corrected_resampled_test_ci(diffs, n_test / n_train)
                test_rows.append({
                    "Model": model_name,
                    "Comparison": f"{a} - {b}",
                    "Mean_PR_AUC_Diff": float(np.mean(diffs)),
                    "SD_Diff": float(np.std(diffs, ddof=1)),
                    "CI_95_Low": ci_low,
                    "CI_95_High": ci_high,
                    "Folds_Improved": int(np.sum(diffs > 0)),
                    "N_Folds": len(diffs),
                    "Corrected_t": t_stat,
                    "Corrected_p": p_value,
                })
    pd.DataFrame(test_rows).to_csv(base.OUTPUT_DIR / "Optimisation_Paired_Tests.csv", index=False)
    print(summary.to_string())
    print(pd.DataFrame(test_rows).to_string())


if __name__ == "__main__":
    main()
