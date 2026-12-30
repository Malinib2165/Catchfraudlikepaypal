from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "transactions_project.csv"
CAT_COLS = ["merchant_category", "payment_method", "device_type"]


def clean_transactions(df_raw):
    df = df_raw.copy()

    before_dup = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    duplicates_removed = before_dup - len(df)

    labels_before = df["merchant_category"].nunique(dropna=True)
    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip().str.title()
    labels_after = df["merchant_category"].nunique(dropna=True)

    before_imp = len(df)
    valid_mask = (
        df["amount_usd"].notna()
        & (df["amount_usd"] > 0)
        & (df["account_age_days"].isna() | (df["account_age_days"] >= 0))
    )
    df = df[valid_mask].reset_index(drop=True)
    impossible_removed = before_imp - len(df)
    rows_kept = len(df)

    missing_age = int(df["account_age_days"].isna().sum())
    missing_distance = int(df["distance_from_home_km"].isna().sum())
    missing_ip_risk = int(df["ip_risk_score"].isna().sum())

    median_age = float(df["account_age_days"].median())
    median_distance = float(df["distance_from_home_km"].median())
    median_ip_risk = float(df["ip_risk_score"].median())

    df["account_age_days"] = df["account_age_days"].fillna(median_age)
    df["distance_from_home_km"] = df["distance_from_home_km"].fillna(median_distance)
    df["ip_risk_score"] = df["ip_risk_score"].fillna(median_ip_risk)

    remaining_missing = int(df.isna().sum().sum())
    assert remaining_missing == 0, f"Missing values remain: {remaining_missing}"

    df["amount_ratio"] = df["amount_usd"] / df["avg_amount_30d"]

    print(
        "Cleaning complete:",
        f"{duplicates_removed} duplicates removed,",
        f"{impossible_removed} impossible rows removed,",
        f"{rows_kept} rows kept.",
    )
    return df


def load_and_clean(data_path=DATA_PATH):
    df_raw = pd.read_csv(data_path)
    return clean_transactions(df_raw)


if __name__ == "__main__":
    load_and_clean()