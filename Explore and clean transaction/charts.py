import matplotlib.pyplot as plt
import seaborn as sns

from cleaningsteps import load_and_clean


def create_charts(df):
    cat_rates = df.groupby("merchant_category")["fraud"].mean().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    sns.countplot(data=df, x="fraud", ax=axes[0])
    axes[0].set_title("Fraud Count")
    axes[0].set_xlabel("Fraud (0=Genuine, 1=Fraud)")

    cat_rates.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Fraud Rate by Merchant Category")
    axes[1].set_ylabel("Fraud Rate")
    axes[1].tick_params(axis="x", rotation=45)

    sns.histplot(df["amount_ratio"].clip(upper=df["amount_ratio"].quantile(0.99)), bins=40, ax=axes[2])
    axes[2].set_title("Distribution of amount_ratio (99th pct clipped)")
    axes[2].set_xlabel("amount_ratio")

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    create_charts(load_and_clean())
    plt.show()