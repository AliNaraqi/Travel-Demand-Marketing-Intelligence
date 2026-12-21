from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from src.config import ROOT


def tracking_dir() -> Path:
    path = ROOT / "mlruns"
    path.mkdir(parents=True, exist_ok=True)
    return path


def tracking_uri() -> str:
    database = tracking_dir() / "mlflow.db"
    return "sqlite:///" + quote(database.resolve().as_posix(), safe="/:")


def log_experiment(experiment: str, run_name: str, params: dict, metrics: dict) -> str:
    """Record one local MLflow run in a SQLite store under mlruns/."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)
    numeric = {
        str(key): float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None
    }
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({str(key): str(value) for key, value in params.items()})
        if numeric:
            mlflow.log_metrics(numeric)
        return run.info.run_id
