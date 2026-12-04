"""Pinned public data loaders with schema and checksum validation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.getenv("PROJECT_DATA_CACHE", PROJECT_ROOT / "data" / "cache"))

AIRBNB_REPO = "gradio/NYC-Airbnb-Open-Data"
AIRBNB_REVISION = "d3a5563357d54263eac5e2a474551f31d587f250"
AIRBNB_FILE = "AB_NYC_2019.csv"
AIRBNB_SHA256 = "e420db40ff10fcb40efc1b5b1648ee0b18a48f4e4537155cecc59fe95d18783a"

IMDB_REPO = "stanfordnlp/imdb"
IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
IMDB_FILES = {
    "train": {
        "path": "plain_text/train-00000-of-00001.parquet",
        "sha256": "db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c",
    },
    "test": {
        "path": "plain_text/test-00000-of-00001.parquet",
        "sha256": "b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da",
    },
}


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for a local file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(repo_id: str, filename: str, revision: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(CACHE_DIR / "huggingface"),
        )
    )


def load_airbnb() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate the immutable NYC Airbnb CSV snapshot."""
    path = _download(AIRBNB_REPO, AIRBNB_FILE, AIRBNB_REVISION)
    actual_sha256 = sha256_file(path)
    if actual_sha256 != AIRBNB_SHA256:
        raise ValueError(
            f"Airbnb source checksum changed: expected {AIRBNB_SHA256}, got {actual_sha256}. "
            "Review the source snapshot before updating the pin."
        )

    frame = pd.read_csv(path, parse_dates=["last_review"])
    required = {
        "id",
        "name",
        "host_id",
        "host_name",
        "neighbourhood_group",
        "neighbourhood",
        "latitude",
        "longitude",
        "room_type",
        "price",
        "minimum_nights",
        "number_of_reviews",
        "last_review",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    }
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Airbnb snapshot is missing required columns: {sorted(missing_columns)}")
    if len(frame) < 10_000 or frame.shape[1] < 10:
        raise ValueError(f"Airbnb snapshot is below the assignment size threshold: {frame.shape}")
    if not frame.select_dtypes(include="number").shape[1]:
        raise ValueError("Airbnb snapshot has no numeric features.")
    if not frame.select_dtypes(include=["object", "category"]).shape[1]:
        raise ValueError("Airbnb snapshot has no categorical features.")
    if frame["room_type"].nunique(dropna=True) < 2:
        raise ValueError("Airbnb snapshot must contain at least two room_type labels.")
    missing_rate = frame.isna().mean()
    if not (missing_rate >= 0.05).any():
        raise ValueError(
            "Airbnb snapshot no longer meets the assignment requirement of one feature "
            "with at least 5% missing values."
        )

    metadata = {
        "repository": AIRBNB_REPO,
        "revision": AIRBNB_REVISION,
        "file": AIRBNB_FILE,
        "sha256": actual_sha256,
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "missing_rate_max": float(missing_rate.max()),
    }
    return frame, metadata


def load_imdb() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load only the labeled IMDb train/test parquet shards and verify checksums."""
    frames: dict[str, pd.DataFrame] = {}
    checksums: dict[str, str] = {}
    for split, entry in IMDB_FILES.items():
        path = _download(IMDB_REPO, entry["path"], IMDB_REVISION)
        actual_sha256 = sha256_file(path)
        if actual_sha256 != entry["sha256"]:
            raise ValueError(
                f"IMDb {split} checksum changed: expected {entry['sha256']}, "
                f"got {actual_sha256}. Review the source snapshot before updating the pin."
            )
        frames[split] = pd.read_parquet(path)
        checksums[split] = actual_sha256

    train, test = frames["train"], frames["test"]
    for split_name, frame in frames.items():
        if not {"text", "label"}.issubset(frame.columns):
            raise ValueError(f"IMDb {split_name} shard must contain text and label columns.")
        if frame["text"].isna().any() or frame["label"].isna().any():
            raise ValueError(f"IMDb {split_name} shard contains missing text or labels.")
        if len(frame) < 10_000 or frame["label"].nunique() < 2:
            raise ValueError(f"IMDb {split_name} split is below the assignment thresholds.")
    if len(train) != 25_000 or len(test) != 25_000:
        raise ValueError(
            f"Expected 25,000 labeled IMDb rows per split; got train={len(train)}, test={len(test)}."
        )

    metadata = {
        "repository": IMDB_REPO,
        "revision": IMDB_REVISION,
        "files_sha256": checksums,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "labels": sorted(int(value) for value in train["label"].unique()),
    }
    return train, test, metadata
