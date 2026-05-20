from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_RANDOM_STATE = 42


def get_team_success_models() -> dict[str, object]:
    return {
        "baseline_mean": None,
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "elasticnet": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.02, l1_ratio=0.35, max_iter=10000, random_state=MODEL_RANDOM_STATE)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=3,
            random_state=MODEL_RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            random_state=MODEL_RANDOM_STATE,
            max_depth=2,
            learning_rate=0.04,
            n_estimators=150,
        ),
    }


def evaluate_models(
    df: pd.DataFrame,
    feature_columns: list[str],
    targets: list[str],
    group_column: str = "competition",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = get_team_success_models()
    rows = []
    predictions = []
    coefficients = []
    permutation_rows = []

    for target in targets:
        work = df.dropna(subset=[target]).copy()
        x = work[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y = pd.to_numeric(work[target], errors="coerce")
        groups = work[group_column].astype(str)

        splitters = build_splitters(work, groups)
        for split_name, splits in splitters.items():
            for model_name, model in models.items():
                if model_name == "baseline_mean":
                    y_pred = baseline_cross_val_predict(y.to_numpy(), splits)
                else:
                    y_pred = cross_val_predict(clone(model), x, y, cv=splits)
                metrics = regression_metrics(y, y_pred)
                rows.append(
                    {
                        "target": target,
                        "validation": split_name,
                        "model": model_name,
                        "rows": len(work),
                        "features": len(feature_columns),
                        **metrics,
                    }
                )
                for idx, pred in zip(work.index, y_pred):
                    predictions.append(
                        {
                            "target": target,
                            "validation": split_name,
                            "model": model_name,
                            "row_index": idx,
                            "competition": work.loc[idx, group_column],
                            "team_name": work.loc[idx, "team_name"],
                            "actual": float(work.loc[idx, target]),
                            "predicted": float(pred),
                        }
                    )

        for model_name in ["ridge", "elasticnet"]:
            model = clone(models[model_name])
            model.fit(x, y)
            fitted = model.named_steps["model"]
            for feature, coef in zip(feature_columns, fitted.coef_):
                coefficients.append(
                    {
                        "target": target,
                        "model": model_name,
                        "feature": feature,
                        "coefficient": float(coef),
                    }
                )

        rf = clone(models["random_forest"])
        rf.fit(x, y)
        importance = permutation_importance(
            rf,
            x,
            y,
            n_repeats=30,
            random_state=MODEL_RANDOM_STATE,
            scoring="neg_mean_absolute_error",
        )
        for feature, mean, std in zip(feature_columns, importance.importances_mean, importance.importances_std):
            permutation_rows.append(
                {
                    "target": target,
                    "model": "random_forest",
                    "feature": feature,
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                }
            )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(coefficients),
        pd.DataFrame(permutation_rows),
        pd.DataFrame(predictions),
    )


def build_splitters(df: pd.DataFrame, groups: pd.Series) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    splitters: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    unique_groups = groups.nunique()
    if unique_groups >= 2:
        logo = LeaveOneGroupOut()
        splitters["leave_one_competition_out"] = list(logo.split(df, groups=groups))
    n_splits = min(5, len(df))
    if n_splits >= 2:
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=MODEL_RANDOM_STATE)
        splitters["kfold"] = list(kfold.split(df))
    return splitters


def baseline_cross_val_predict(y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    predictions = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in splits:
        predictions[test_idx] = float(np.mean(y[train_idx]))
    return predictions


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = np.mean((y_true - y_pred) ** 2)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def choose_best_model(results: pd.DataFrame, target: str = "points_per_match") -> pd.Series:
    subset = results[(results["target"] == target) & (results["validation"] == "leave_one_competition_out")]
    if subset.empty:
        subset = results[results["target"] == target]
    non_baseline = subset[subset["model"] != "baseline_mean"]
    if non_baseline.empty:
        return subset.sort_values("mae").iloc[0]
    return non_baseline.sort_values(["mae", "rmse", "r2"], ascending=[True, True, False]).iloc[0]


def validate_logo_split(df: pd.DataFrame, group_column: str = "competition") -> None:
    groups = df[group_column].astype(str)
    splits = build_splitters(df, groups).get("leave_one_competition_out", [])
    if groups.nunique() >= 2 and len(splits) != groups.nunique():
        raise ValueError("Leave-One-Competition-Out split count does not match group count.")
    for train_idx, test_idx in splits:
        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])
        if train_groups & test_groups:
            raise ValueError("Leave-One-Competition-Out has overlapping train/test competitions.")
