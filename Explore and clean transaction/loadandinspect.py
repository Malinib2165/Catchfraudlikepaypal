from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "transactions_project.csv"


def load_and_inspect(data_path=DATA_PATH):
    df_raw = pd.read_csv(data_path)
    rows_start = len(df_raw)
    print("Rows loaded:", rows_start)
    print("Shape:", df_raw.shape)
    print(df_raw.info())
    print(df_raw.describe(include="all"))
    print("Initial missing values:\n", df_raw.isna().sum())
    return df_raw


if __name__ == "__main__":
    load_and_inspect()