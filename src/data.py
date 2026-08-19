from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split
from config import SplitConfig


def load_dataset(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, sep=";")


def prepare_xy(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = raw_df.copy()
    df = df.drop("duration", axis=1)
    df["y"] = df["y"].map({"no": 0, "yes": 1})

    x = df.drop("y", axis=1)
    y = df["y"]
    return x, y


def split_data(
    x: pd.DataFrame, y: pd.Series, config: Optional[SplitConfig] = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    cfg = config or SplitConfig()
    return train_test_split(
        x,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y,
    )
