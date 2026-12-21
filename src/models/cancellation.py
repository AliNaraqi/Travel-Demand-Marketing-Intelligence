from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import data_dir, duckdb_path, load_config
from src.tracking import log_experiment

LEAKAGE_COLUMNS = (
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
)


def model_feature_columns(config: dict | None = None) -> dict[str, list[str]]:
    cancellation = (config or load_config("models.yaml"))["cancellation"]
    numeric = list(cancellation["numeric_features"])
    categorical = list(cancellation["categorical_features"])
    excluded = set(cancellation["excluded_columns"]) | set(LEAKAGE_COLUMNS)
    return {
        "numeric": [column for column in numeric if column not in excluded],
        "categorical": [column for column in categorical if column not in excluded],
        "excluded": sorted(excluded),
    }


def chronological_split(frame: pd.DataFrame, test_fraction: float, maturity_gap_days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    work = frame.loc[frame["eligible"]].dropna(subset=["booking_date"]).sort_values("booking_date")
    if len(work) < 20:
        raise ValueError("Not enough eligible bookings for a chronological cancellation split.")
    cut = max(1, min(len(work) - 1, int(len(work) * (1 - test_fraction))))
    split_date = pd.Timestamp(work.iloc[cut]["booking_date"])
    train_end = split_date - pd.Timedelta(days=maturity_gap_days)
    train = work.loc[work["booking_date"].lt(train_end)].copy()
    test = work.loc[work["booking_date"].ge(split_date)].copy()
    if train.empty or test.empty:
        raise ValueError("The maturity gap left an empty train or test split.")
    return train, test, split_date


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work.loc[~work["adr_issue"].eq("ok"), "adr"] = np.nan
    return work


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ]
    )


def _scores(actual: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    return {
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)) if len(np.unique(actual)) > 1 else None,
        "pr_auc": float(average_precision_score(actual, probability)) if len(np.unique(actual)) > 1 else None,
        "brier": float(brier_score_loss(actual, probability)),
        "threshold": threshold,
        "confusion_matrix": {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        },
    }


def calibration_curve(actual: np.ndarray, probability: np.ndarray, bins: int = 8) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (probability >= low) & (probability < high if high < 1 else probability <= high)
        if not mask.any():
            continue
        rows.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "count": int(mask.sum()),
                "mean_predicted": float(probability[mask].mean()),
                "fraction_canceled": float(actual[mask].mean()),
            }
        )
    return rows


def grouped_importance(pipeline: Pipeline, numeric: list[str], categorical: list[str]) -> list[dict]:
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return []
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    totals: dict[str, float] = {}
    for name, weight in zip(names, model.coef_.ravel()):
        source = name.split("__", 1)[1]
        if source.startswith(tuple(categorical)):
            for column in sorted(categorical, key=len, reverse=True):
                if source.startswith(column):
                    source = column
                    break
        totals[source] = totals.get(source, 0.0) + abs(float(weight))
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    return [{"feature": feature, "absolute_coefficient": value} for feature, value in ranked[:15]]


def train_cancellation(frame: pd.DataFrame, config: dict | None = None) -> dict:
    full = config or load_config("models.yaml")
    cancellation = full["cancellation"]
    columns = model_feature_columns(full)
    for banned in LEAKAGE_COLUMNS:
        if banned in columns["numeric"] or banned in columns["categorical"]:
            raise ValueError(f"Leakage column was selected as a feature: {banned}")
    train, test, split_date = chronological_split(
        frame,
        test_fraction=float(cancellation["test_fraction"]),
        maturity_gap_days=int(cancellation["maturity_gap_days"]),
    )
    features = columns["numeric"] + columns["categorical"]
    train = _prepare(train)
    test = _prepare(test)
    actual = test["is_canceled"].astype(int).to_numpy()
    threshold = float(cancellation["decision_threshold"])
    models = {
        "logistic_regression": LogisticRegression(max_iter=500, random_state=int(full["random_state"])),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=int(full["random_state"])),
    }
    reports = {}
    logistic_pipeline = None
    for name, estimator in models.items():
        pipeline = Pipeline(
            [
                ("preprocess", _preprocessor(columns["numeric"], columns["categorical"])),
                ("model", estimator),
            ]
        )
        pipeline.fit(train[features], train["is_canceled"].astype(int))
        probability = pipeline.predict_proba(test[features])[:, 1]
        reports[name] = _scores(actual, probability, threshold)
        if name == "logistic_regression":
            logistic_pipeline = pipeline
            reports[name]["calibration"] = calibration_curve(actual, probability)
            reports[name]["feature_importance"] = grouped_importance(
                pipeline, columns["numeric"], columns["categorical"]
            )
            scored = test[["booking_id", "hotel_type"]].copy()
            scored["cancel_probability"] = probability
            scored["scoring_model"] = name
            scored["split_date"] = split_date
    return {
        "scoring_point": "Derived booking-creation date. Reservation status, status date, assigned room, and booking changes are excluded.",
        "split_date": str(pd.Timestamp(split_date).date()),
        "maturity_gap_days": int(cancellation["maturity_gap_days"]),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": columns,
        "models": reports,
        "scores": scored,
        "pipeline": logistic_pipeline,
    }


def run_cancellation(database: Path, output_dir: Path) -> dict:
    connection = duckdb.connect(str(database), read_only=True)
    try:
        bookings = connection.execute("SELECT * FROM fact_bookings").fetchdf()
    finally:
        connection.close()
    trained = train_cancellation(bookings)
    scores = trained.pop("scores")
    trained.pop("pipeline")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output_dir / "fact_cancellation_scores.parquet", index=False)
    connection = duckdb.connect(str(database))
    try:
        connection.register("score_df", scores)
        connection.execute("CREATE OR REPLACE TABLE fact_cancellation_scores AS SELECT * FROM score_df")
    finally:
        connection.close()
    return trained


def main() -> None:
    processed = data_dir() / "processed"
    summary = run_cancellation(duckdb_path(), processed)
    metrics_path = processed / "model_metrics.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    existing["cancellation"] = summary
    metrics_path.write_text(json.dumps(existing, indent=2, default=str))
    logistic = summary["models"]["logistic_regression"]
    boosting = summary["models"]["hist_gradient_boosting"]
    run_id = log_experiment(
        "travel-demand",
        "cancellation-holdout",
        {
            "split_date": summary["split_date"],
            "maturity_gap_days": summary["maturity_gap_days"],
            "train_rows": summary["train_rows"],
            "test_rows": summary["test_rows"],
        },
        {
            "logistic_roc_auc": logistic["roc_auc"],
            "logistic_pr_auc": logistic["pr_auc"],
            "logistic_brier": logistic["brier"],
            "logistic_f1": logistic["f1"],
            "boosting_roc_auc": boosting["roc_auc"],
            "boosting_pr_auc": boosting["pr_auc"],
            "boosting_brier": boosting["brier"],
            "boosting_f1": boosting["f1"],
        },
    )
    print(
        f"Cancellation holdout ROC-AUC {logistic['roc_auc']:.3f}, "
        f"PR-AUC {logistic['pr_auc']:.3f}, Brier {logistic['brier']:.3f}. MLflow run {run_id}."
    )


if __name__ == "__main__":
    main()
