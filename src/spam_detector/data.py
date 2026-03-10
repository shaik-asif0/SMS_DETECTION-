from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


def load_sms_spam_collection(dataset_path: Path) -> pd.DataFrame:
    """Load SMSSpamCollection (label\tmessage per line)."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Run scripts/download_dataset.py or place SMSSpamCollection in data/."
        )

    last_error: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                dataset_path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding=encoding,
                on_bad_lines="skip",
            )
            break
        except Exception as e:  # pragma: no cover
            last_error = e
    else:  # pragma: no cover
        raise last_error  # type: ignore[misc]

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)

    df = df[df["label"].isin({"ham", "spam"})].reset_index(drop=True)
    return df


def train_test_split_stratified(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    from sklearn.model_selection import train_test_split

    X = df["message"]
    y = df["label"]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
