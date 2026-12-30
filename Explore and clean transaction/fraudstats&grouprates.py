from cleaningsteps import load_and_clean


def fraud_statistics(df):
    fraud_count = int(df["fraud"].sum())
    fraud_rate = float(df["fraud"].mean())
    always_genuine_accuracy = float((df["fraud"] == 0).mean())

    fraud_rate_mismatch_1 = float(df.loc[df["country_mismatch"] == 1, "fraud"].mean())
    fraud_rate_mismatch_0 = float(df.loc[df["country_mismatch"] == 0, "fraud"].mean())

    cat_rates = df.groupby("merchant_category")["fraud"].mean().sort_values(ascending=False)
    top_fraud_category = f"{cat_rates.index[0]} (rate {cat_rates.iloc[0]:.3f})"

    print(f"Fraud count: {fraud_count}, rate: {fraud_rate:.4f}")
    print(f"Always genuine acc: {always_genuine_accuracy:.4f}")
    print(f"Mismatch 1/0: {fraud_rate_mismatch_1:.3f} / {fraud_rate_mismatch_0:.3f}")
    print("Top fraud category:", top_fraud_category)
    return cat_rates


if __name__ == "__main__":
    fraud_statistics(load_and_clean())