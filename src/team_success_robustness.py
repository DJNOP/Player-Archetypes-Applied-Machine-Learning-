from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, LeaveOneGroupOut, RepeatedKFold

from src.team_composition import (
    OUTCOME_OR_LEAKAGE_TOKENS,
    find_betting_columns,
    select_model_feature_columns,
)
from src.team_success_models import (
    MODEL_RANDOM_STATE,
    get_team_success_models,
    regression_metrics,
)


TARGETS = ["points_per_match", "goal_difference_per_match", "rank_percentile"]
ROBUST_RANDOM_FOREST_ESTIMATORS = 120
ROBUST_GRADIENT_BOOSTING_ESTIMATORS = 80

REDUCED_FEATURE_CANDIDATES = [
    "possession_progressor_share",
    "creative_attacker_share",
    "wide_creator_share",
    "ball_winning_midfielder_share",
    "defender_minutes_share",
    "midfielder_minutes_share",
    "attacker_minutes_share",
    "top_11_minutes_share",
    "top_15_minutes_share",
    "archetype_diversity_shannon",
    "centre_back_share",
    "fullback_share",
    "striker_finisher_share",
    "finisher_share",
]


def prepare_domestic_model_frame(composition: pd.DataFrame, success: pd.DataFrame | None = None) -> pd.DataFrame:
    df = composition.copy()
    if success is not None:
        missing_success_cols = [
            column
            for column in ["points_per_match", "goal_difference_per_match", "rank_percentile", "tournament_mode"]
            if column not in df.columns and column in success.columns
        ]
        if missing_success_cols:
            merge_cols = ["competition", "team_id", *missing_success_cols]
            df = df.merge(success[merge_cols], on=["competition", "team_id"], how="left", validate="one_to_one")

    required = {"competition", "team_id", "team_name", "tournament_mode", *TARGETS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Team-composition model frame missing columns: {missing}")
    duplicates = int(df.duplicated(["competition", "team_id"]).sum())
    if duplicates:
        raise ValueError(f"Team-composition model frame has duplicated team-competition rows: {duplicates}")
    forbidden = find_betting_columns(df.columns)
    if forbidden:
        raise ValueError(f"Betting/odds columns are not allowed: {forbidden}")

    domestic = df[df["tournament_mode"] == False].copy()  # noqa: E712
    if domestic.empty:
        raise ValueError("No domestic team rows available for robustness modelling.")
    return domestic.reset_index(drop=True)


def select_reduced_feature_columns(df: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for column in REDUCED_FEATURE_CANDIDATES:
        if column not in df.columns:
            continue
        lower = column.lower()
        if any(token in lower for token in OUTCOME_OR_LEAKAGE_TOKENS):
            continue
        if find_betting_columns([column]):
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        if values.notna().any() and values.nunique(dropna=True) > 1:
            features.append(column)
    if not features:
        raise ValueError("Reduced grouped-feature selector found no usable columns.")
    return features


def select_full_feature_columns(df: pd.DataFrame) -> list[str]:
    features = select_model_feature_columns(df)
    forbidden = find_betting_columns(features)
    if forbidden:
        raise ValueError(f"Betting/odds columns are not allowed as model features: {forbidden}")
    return features


def build_validation_splits(
    df: pd.DataFrame,
    repeated_n_repeats: int = 5,
    random_state: int = MODEL_RANDOM_STATE,
) -> dict[str, list[dict[str, object]]]:
    groups = df["competition"].astype(str).reset_index(drop=True)
    splits: dict[str, list[dict[str, object]]] = {}

    if groups.nunique() >= 2:
        logo_rows = []
        logo = LeaveOneGroupOut()
        for idx, (train_idx, test_idx) in enumerate(logo.split(df, groups=groups), start=1):
            held_out = ",".join(sorted(groups.iloc[test_idx].unique()))
            logo_rows.append(
                {
                    "split_id": f"competition_{idx}",
                    "heldout_competition": held_out,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                }
            )
        splits["leave_one_competition_out"] = logo_rows

    n_splits = min(5, len(df))
    if n_splits >= 2:
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits["kfold"] = [
            {
                "split_id": f"fold_{idx}",
                "heldout_competition": "mixed",
                "train_idx": train_idx,
                "test_idx": test_idx,
            }
            for idx, (train_idx, test_idx) in enumerate(kfold.split(df), start=1)
        ]

        if repeated_n_repeats > 0:
            repeated = RepeatedKFold(n_splits=n_splits, n_repeats=repeated_n_repeats, random_state=random_state)
            repeated_rows = []
            for idx, (train_idx, test_idx) in enumerate(repeated.split(df), start=1):
                repeated_rows.append(
                    {
                        "split_id": f"repeated_fold_{idx}",
                        "heldout_competition": "mixed",
                        "train_idx": train_idx,
                        "test_idx": test_idx,
                    }
                )
            splits["repeated_kfold"] = repeated_rows

    return splits


def evaluate_model_suite(
    df: pd.DataFrame,
    feature_columns: list[str],
    targets: list[str] = TARGETS,
    repeated_n_repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = get_robustness_models()
    results = []
    predictions = []

    for target in targets:
        work = df.dropna(subset=[target]).reset_index(drop=True)
        splits_by_name = build_validation_splits(work, repeated_n_repeats=repeated_n_repeats)
        for validation_name, splits in splits_by_name.items():
            for model_name, model in models.items():
                pred_rows = predict_across_splits(work, feature_columns, target, model_name, model, splits)
                for row in pred_rows:
                    row["validation"] = validation_name
                pred_df = pd.DataFrame(pred_rows)
                metrics = regression_metrics(pred_df["actual"], pred_df["predicted"])
                results.append(
                    {
                        "target": target,
                        "validation": validation_name,
                        "model": model_name,
                        "rows": len(work),
                        "prediction_rows": len(pred_df),
                        "features": len(feature_columns),
                        **metrics,
                    }
                )
                predictions.extend(pred_rows)

    return pd.DataFrame(results), pd.DataFrame(predictions)


def predict_across_splits(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    model_name: str,
    model: object,
    splits: list[dict[str, object]],
) -> list[dict[str, object]]:
    x = model_matrix(df, feature_columns)
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, object]] = []

    for split in splits:
        train_idx = np.asarray(split["train_idx"], dtype=int)
        test_idx = np.asarray(split["test_idx"], dtype=int)
        if model_name == "baseline_mean":
            y_pred = np.full(len(test_idx), float(np.mean(y[train_idx])))
        else:
            fitted = clone(model)
            fitted.fit(x.iloc[train_idx], y[train_idx])
            y_pred = fitted.predict(x.iloc[test_idx])

        for row_pos, pred in zip(test_idx, y_pred):
            rows.append(
                {
                    "target": target,
                    "validation": "",
                    "model": model_name,
                    "split_id": split["split_id"],
                    "heldout_competition": split["heldout_competition"],
                    "row_index": int(row_pos),
                    "competition": df.iloc[row_pos]["competition"],
                    "team_id": df.iloc[row_pos]["team_id"],
                    "team_name": df.iloc[row_pos]["team_name"],
                    "actual": float(y[row_pos]),
                    "predicted": float(pred),
                }
            )
    return rows


def add_validation_name(predictions: pd.DataFrame, validation_name: str) -> pd.DataFrame:
    predictions = predictions.copy()
    predictions["validation"] = validation_name
    return predictions


def leave_one_competition_results(predictions: pd.DataFrame) -> pd.DataFrame:
    subset = predictions[predictions["validation"] == "leave_one_competition_out"].copy()
    rows = []
    for (target, model, competition), group in subset.groupby(["target", "model", "heldout_competition"]):
        rows.append(
            {
                "target": target,
                "model": model,
                "heldout_competition": competition,
                "rows": len(group),
                **regression_metrics(group["actual"], group["predicted"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["target", "model", "heldout_competition"]).reset_index(drop=True)


def run_bootstrap_validation(
    df: pd.DataFrame,
    feature_columns: list[str],
    targets: list[str] = TARGETS,
    n_iterations: int = 40,
    random_state: int = MODEL_RANDOM_STATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    models = get_robustness_models()
    rows = []

    for target in targets:
        work = df.dropna(subset=[target]).reset_index(drop=True)
        x = model_matrix(work, feature_columns)
        y = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
        all_idx = np.arange(len(work))
        for iteration in range(1, n_iterations + 1):
            train_idx = rng.choice(all_idx, size=len(all_idx), replace=True)
            test_idx = np.setdiff1d(all_idx, np.unique(train_idx))
            if len(test_idx) < 5:
                continue
            for model_name, model in models.items():
                if model_name == "baseline_mean":
                    y_pred = np.full(len(test_idx), float(np.mean(y[train_idx])))
                else:
                    fitted = clone(model)
                    fitted.fit(x.iloc[train_idx], y[train_idx])
                    y_pred = fitted.predict(x.iloc[test_idx])
                rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "bootstrap_iteration": iteration,
                        "train_rows": len(train_idx),
                        "oob_rows": len(test_idx),
                        "features": len(feature_columns),
                        **regression_metrics(y[test_idx], y_pred),
                    }
                )

    return pd.DataFrame(rows)


def run_null_target_test(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str = "points_per_match",
    n_permutations: int = 100,
    random_state: int = MODEL_RANDOM_STATE,
) -> pd.DataFrame:
    work = df.dropna(subset=[target]).reset_index(drop=True)
    splits = build_validation_splits(work, repeated_n_repeats=0)["leave_one_competition_out"]
    model = get_robustness_models()["random_forest"]
    real = evaluate_single_target_on_splits(work, feature_columns, target, model, splits)
    rng = np.random.default_rng(random_state)
    rows = [
        {
            "test_type": "real",
            "permutation": 0,
            "target": target,
            "model": "random_forest",
            "validation": "leave_one_competition_out",
            **real,
        }
    ]

    y = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
    for permutation_id in range(1, n_permutations + 1):
        shuffled = rng.permutation(y)
        metrics = evaluate_single_target_on_splits(
            work,
            feature_columns,
            target,
            model,
            splits,
            shuffled_target=shuffled,
        )
        rows.append(
            {
                "test_type": "shuffled_target",
                "permutation": permutation_id,
                "target": target,
                "model": "random_forest",
                "validation": "leave_one_competition_out",
                **metrics,
            }
        )

    result = pd.DataFrame(rows)
    null = result[result["test_type"] == "shuffled_target"]
    r2_p = float((null["r2"] >= real["r2"]).mean())
    mae_p = float((null["mae"] <= real["mae"]).mean())
    result["real_r2"] = real["r2"]
    result["real_mae"] = real["mae"]
    result["r2_p_value_upper"] = r2_p
    result["mae_p_value_lower"] = mae_p
    return result


def evaluate_single_target_on_splits(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    model: object,
    splits: list[dict[str, object]],
    shuffled_target: np.ndarray | None = None,
) -> dict[str, float]:
    x = model_matrix(df, feature_columns)
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
    train_target = y if shuffled_target is None else np.asarray(shuffled_target, dtype=float)
    actual_target = y if shuffled_target is None else np.asarray(shuffled_target, dtype=float)
    actuals = []
    predictions = []

    for split in splits:
        train_idx = np.asarray(split["train_idx"], dtype=int)
        test_idx = np.asarray(split["test_idx"], dtype=int)
        fitted = clone(model)
        fitted.fit(x.iloc[train_idx], train_target[train_idx])
        y_pred = fitted.predict(x.iloc[test_idx])
        actuals.extend(actual_target[test_idx])
        predictions.extend(y_pred)

    return regression_metrics(np.asarray(actuals), np.asarray(predictions))


def random_forest_importance_observations(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str = "points_per_match",
    bootstrap_iterations: int = 25,
    n_repeats: int = 8,
    random_state: int = MODEL_RANDOM_STATE,
) -> pd.DataFrame:
    work = df.dropna(subset=[target]).reset_index(drop=True)
    x = model_matrix(work, feature_columns)
    y = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
    model = get_robustness_models()["random_forest"]
    rows = []
    rng = np.random.default_rng(random_state)

    logo_splits = build_validation_splits(work, repeated_n_repeats=0)["leave_one_competition_out"]
    for split in logo_splits:
        rows.extend(
            permutation_rows_for_split(
                model,
                x,
                y,
                feature_columns,
                np.asarray(split["train_idx"], dtype=int),
                np.asarray(split["test_idx"], dtype=int),
                sample_id=str(split["split_id"]),
                sample_type="leave_one_competition_out",
                heldout_competition=str(split["heldout_competition"]),
                n_repeats=n_repeats,
                random_state=random_state,
            )
        )

    all_idx = np.arange(len(work))
    for iteration in range(1, bootstrap_iterations + 1):
        train_idx = rng.choice(all_idx, size=len(all_idx), replace=True)
        test_idx = np.setdiff1d(all_idx, np.unique(train_idx))
        if len(test_idx) < 5:
            continue
        rows.extend(
            permutation_rows_for_split(
                model,
                x,
                y,
                feature_columns,
                train_idx,
                test_idx,
                sample_id=f"bootstrap_{iteration}",
                sample_type="bootstrap_oob",
                heldout_competition="mixed",
                n_repeats=n_repeats,
                random_state=random_state + iteration,
            )
        )

    return pd.DataFrame(rows)


def permutation_rows_for_split(
    model: object,
    x: pd.DataFrame,
    y: np.ndarray,
    feature_columns: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    sample_id: str,
    sample_type: str,
    heldout_competition: str,
    n_repeats: int,
    random_state: int,
) -> list[dict[str, object]]:
    fitted = clone(model)
    fitted.fit(x.iloc[train_idx], y[train_idx])
    importance = permutation_importance(
        fitted,
        x.iloc[test_idx],
        y[test_idx],
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="neg_mean_absolute_error",
    )
    order = pd.Series(importance.importances_mean, index=feature_columns).rank(method="first", ascending=False)
    rows = []
    for feature, mean, std in zip(feature_columns, importance.importances_mean, importance.importances_std):
        rank = int(order[feature])
        rows.append(
            {
                "target": "points_per_match",
                "model": "random_forest",
                "sample_type": sample_type,
                "sample_id": sample_id,
                "heldout_competition": heldout_competition,
                "feature": feature,
                "importance": float(mean),
                "importance_std_within_sample": float(std),
                "rank": rank,
                "is_top_10": rank <= 10,
            }
        )
    return rows


def summarize_feature_importance_stability(observations: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    required = {"feature", "importance", "rank", "is_top_10"}
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"Importance observations missing columns: {missing}")
    rows = []
    for feature, group in observations.groupby("feature"):
        top_count = int(group["is_top_10"].sum())
        observations_count = int(len(group))
        rows.append(
            {
                "feature": feature,
                "importance_mean": float(group["importance"].mean()),
                "importance_std": float(group["importance"].std(ddof=0)),
                "mean_rank": float(group["rank"].mean()),
                "rank_std": float(group["rank"].std(ddof=0)),
                "top_10_count": top_count,
                "observations": observations_count,
                "top_10_rate": float(top_count / observations_count) if observations_count else 0.0,
                "stable_top_10": bool(top_count >= max(1, int(np.ceil(observations_count * 0.5)))),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["top_10_count", "importance_mean", "mean_rank"], ascending=[False, False, True])
        .head(len(observations["feature"].unique()) if top_n is None else len(observations["feature"].unique()))
        .reset_index(drop=True)
    )


def reduced_model_coefficients(
    df: pd.DataFrame,
    feature_columns: list[str],
    targets: list[str] = TARGETS,
) -> pd.DataFrame:
    models = get_robustness_models()
    rows = []
    for target in targets:
        work = df.dropna(subset=[target]).reset_index(drop=True)
        x = model_matrix(work, feature_columns)
        y = pd.to_numeric(work[target], errors="coerce")
        for model_name in ["ridge", "elasticnet"]:
            fitted = clone(models[model_name])
            fitted.fit(x, y)
            linear_model = fitted.named_steps["model"]
            for feature, coefficient in zip(feature_columns, linear_model.coef_):
                rows.append(
                    {
                        "feature_set": "reduced_grouped",
                        "target": target,
                        "model": model_name,
                        "feature": feature,
                        "coefficient": float(coefficient),
                    }
                )
    return pd.DataFrame(rows)


def build_prediction_residuals(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str = "points_per_match",
    model_name: str = "random_forest",
) -> pd.DataFrame:
    work = df.dropna(subset=[target]).reset_index(drop=True)
    model = get_robustness_models()[model_name]
    splits = build_validation_splits(work, repeated_n_repeats=0)["leave_one_competition_out"]
    pred_rows = predict_across_splits(work, feature_columns, target, model_name, model, splits)
    residuals = pd.DataFrame(pred_rows)
    residuals["validation"] = "leave_one_competition_out"
    residuals["residual"] = residuals["actual"] - residuals["predicted"]
    residuals["abs_error"] = residuals["residual"].abs()
    return residuals.sort_values("abs_error", ascending=False).reset_index(drop=True)


def model_matrix(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def get_robustness_models() -> dict[str, object]:
    models = get_team_success_models()
    random_forest = models.get("random_forest")
    if random_forest is not None and hasattr(random_forest, "set_params"):
        random_forest = clone(random_forest)
        random_forest.set_params(n_estimators=ROBUST_RANDOM_FOREST_ESTIMATORS, n_jobs=-1)
        models["random_forest"] = random_forest
    gradient_boosting = models.get("gradient_boosting")
    if gradient_boosting is not None and hasattr(gradient_boosting, "set_params"):
        gradient_boosting = clone(gradient_boosting)
        gradient_boosting.set_params(n_estimators=ROBUST_GRADIENT_BOOSTING_ESTIMATORS)
        models["gradient_boosting"] = gradient_boosting
    return models
