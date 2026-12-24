
from pathlib import Path

import pandas as pd

try:  # "python src/data_processing.py"
    from features import ID_COLS, add_euler_and_magnitudes, build_feature_table
except ImportError:  # "from src.data_processing import ..."
    from src.features import ID_COLS, add_euler_and_magnitudes, build_feature_table

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "features.csv"


def load_raw(raw_dir=RAW_DIR):
    X = pd.read_csv(Path(raw_dir) / "X_train.csv")
    y = pd.read_csv(Path(raw_dir) / "y_train.csv")
    return X.merge(y, on="series_id", validate="many_to_one")


def main():
    df = add_euler_and_magnitudes(load_raw()) 
    table = build_feature_table(df)
    assert table.shape == (3810, 3 + 108), f"unexpected shape {table.shape}"
    assert not table.drop(columns=ID_COLS).isna().any().any(), "NaN in features"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"saved {OUT_PATH}: {table.shape[0]} rows, {table.shape[1]} columns")


if __name__ == "__main__":
    main()
