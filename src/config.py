from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def load_config(name: str) -> dict:
    path = ROOT / "configs" / name
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def data_dir() -> Path:
    load_dotenv()
    raw = os.environ.get("DATA_DIR")
    if not raw:
        return ROOT / "data"
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def duckdb_path() -> Path:
    load_dotenv()
    raw = os.environ.get("DUCKDB_PATH")
    if not raw:
        return data_dir() / "processed" / "travel.duckdb"
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path
