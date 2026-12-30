import json
from pathlib import Path


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


cells = [
    markdown("# Fraud Detection System for a Digital Payments Platform\n\nRun every cell top-to-bottom. The notebook uses only `transactions_project.csv` and pinned settings from the project brief."),
    code("""from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

SEED = 42
COST_FN = 200
COST_FP = 5
CAT_COLS = ["merchant_category", "payment_method", "device_type"]

DATA_PATH = Path("data/transactions_project.csv")
if not DATA_PATH.exists():
    candidates = list(Path(".").rglob("transactions_project.csv"))
    if not candidates:
        raise FileNotFoundError("Place transactions_project.csv in data/ or upload it beside this notebook.")
    DATA_PATH = candidates[0]

np.random.seed(SEED)
plt.rcParams["figure.figsize"] = (9, 5)"""),
    markdown("## Task 1 - Explore and clean the transactions"),
    code("""df_raw = pd.read_csv(DATA_PATH)
rows_start = len(df_raw)

print("Shape:", df_raw.shape)
print(df_raw.info())
print(df_raw.describe(include="all"))
print("Initial missing values:\\n", df_raw.isna().sum())

df = df_raw.copy()

# 1. Duplicates
before_dup = len(df)
df = df.drop_duplicates(keep="first").reset_index(drop=True)
duplicates_removed = before_dup - len(df)

# 2. Standardize category labels
category_labels_before = {col: df[col].nunique(dropna=True) for col in CAT_COLS}
for col in CAT_COLS:
    df[col] = df[col].astype(str).str.strip().str.title()
category_labels_after = {col: df[col].nunique(dropna=True) for col in CAT_COLS}

# 3. Remove impossible rows
before_imp = len(df)
valid_mask = (df["amount_usd"] > 0) & (
    df["account_age_days"].isna() | (df["account_age_days"] >= 0)
)
df = df[valid_mask].reset_index(drop=True)
impossible_removed = before_imp - len(df)
rows_kept = len(df)

# 4. Count missing values after cleaning
missing_age = int(df["account_age_days"].isna().sum())
missing_distance = int(df["distance_from_home_km"].isna().sum())
missing_ip_risk = int(df["ip_risk_score"].isna().sum())

# 5. Fill missing values with medians
median_age = float(df["account_age_days"].median())
median_distance = float(df["distance_from_home_km"].median())
median_ip_risk = float(df["ip_risk_score"].median())
df["account_age_days"] = df["account_age_days"].fillna(median_age)
df["distance_from_home_km"] = df["distance_from_home_km"].fillna(median_distance)
df["ip_risk_score"] = df["ip_risk_score"].fillna(median_ip_risk)

df["amount_ratio"] = df["amount_usd"] / df["avg_amount_30d"]
assert df.isna().sum().sum() == 0, "Missing values remain"

fraud_count = int(df["fraud"].sum())
fraud_rate = float(df["fraud"].mean())
always_genuine_accuracy = float((df["fraud"] == 0).mean())
fraud_rate_mismatch_1 = float(df.loc[df["country_mismatch"] == 1, "fraud"].mean())
fraud_rate_mismatch_0 = float(df.loc[df["country_mismatch"] == 0, "fraud"].mean())
cat_rates = df.groupby("merchant_category")["fraud"].mean().sort_values(ascending=False)
top_fraud_category = f"{cat_rates.index[0]} (rate {cat_rates.iloc[0]:.3f})"

print("Cleaning:", duplicates_removed, impossible_removed, rows_kept)
print("Missing:", missing_age, missing_distance, missing_ip_risk)
print("Medians:", median_age, median_distance, median_ip_risk)
print("Fraud:", fraud_count, fraud_rate, always_genuine_accuracy)
print("Mismatch fraud rates:", fraud_rate_mismatch_1, fraud_rate_mismatch_0)
print("Top fraud category:", top_fraud_category)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sns.countplot(data=df, x="fraud", ax=axes[0])
axes[0].set_title("Fraud Count")
axes[0].set_xlabel("Fraud (0=Genuine, 1=Fraud)")
cat_rates.plot(kind="bar", ax=axes[1])
axes[1].set_title("Fraud Rate by Merchant Category")
axes[1].set_ylabel("Fraud Rate")
axes[1].tick_params(axis="x", rotation=45)
sns.histplot(df["amount_ratio"].clip(upper=df["amount_ratio"].quantile(0.99)), bins=40, ax=axes[2])
axes[2].set_title("Amount Ratio Distribution (99th percentile clipped)")
plt.tight_layout()
plt.show()

results_1 = {
    "rows_start": rows_start,
    "duplicates_removed": duplicates_removed,
    "category_labels_before": sum(category_labels_before.values()),
    "category_labels_after": sum(category_labels_after.values()),
    "impossible_removed": impossible_removed,
    "rows_kept": rows_kept,
    "missing_age": missing_age,
    "missing_distance": missing_distance,
    "missing_ip_risk": missing_ip_risk,
    "median_age": median_age,
    "median_distance": median_distance,
    "median_ip_risk": median_ip_risk,
    "fraud_count": fraud_count,
    "fraud_rate": fraud_rate,
    "always_genuine_accuracy": always_genuine_accuracy,
    "fraud_rate_mismatch_1": fraud_rate_mismatch_1,
    "fraud_rate_mismatch_0": fraud_rate_mismatch_0,
    "top_fraud_category": top_fraud_category,
}
print("results_1 =", results_1)"""),
    markdown("### Answer 1.5\n\nThe every-genuine rule scores highly because fraud is only about 1.66% of transactions, so predicting genuine almost every time is correct for nearly all rows. It is useless for the risk team because it catches none of the fraud and gives no actionable review or block decisions.\n\n### Answer 1.6\n\nImpossible rows contradict the meaning of the data and should not be used to train or evaluate a model. Median filling preserves the typical value and is robust to extreme values, while using the mean could be distorted by outliers and guessing would add unsupported assumptions."),
    markdown("## Task 2 - Pipeline, split and handling imbalance"),
    code("""drop_cols = ["txn_id", "fraud"] + CAT_COLS
NUM_COLS = [c for c in df.columns if c not in drop_cols]
FEATURE_COLS = NUM_COLS + CAT_COLS
X = df[FEATURE_COLS].copy()
y = df["fraud"].copy()

def build_preprocessing(num_cols=NUM_COLS, cat_cols=CAT_COLS):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

def build_pipeline(model, num_cols=NUM_COLS, cat_cols=CAT_COLS):
    return Pipeline([
        ("pre", build_preprocessing(num_cols, cat_cols)),
        ("model", model),
    ])

def oversample_training_df(X_train, y_train, seed=SEED):
    train_df = X_train.copy()
    train_df["fraud"] = y_train.values
    genuine = train_df[train_df["fraud"] == 0]
    fraud = train_df[train_df["fraud"] == 1]
    fraud_upsampled = resample(fraud, replace=True, n_samples=len(genuine), random_state=seed)
    balanced_df = pd.concat([genuine, fraud_upsampled], axis=0).sample(frac=1, random_state=seed)
    return balanced_df.drop(columns=["fraud"]), balanced_df["fraud"]

def metric_dict(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 3),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 3),
    }

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)
pre_fit_check = build_preprocessing().fit(X_train)
input_columns = X.shape[1]
transformed_columns = len(pre_fit_check.get_feature_names_out())
train_n, test_n = len(X_train), len(X_test)
train_fraud, test_fraud = int(y_train.sum()), int(y_test.sum())

lr_plain = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train, y_train)
lr_bal = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)).fit(X_train, y_train)
X_train_os, y_train_os = oversample_training_df(X_train, y_train)
lr_os = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train_os, y_train_os)

lr_plain_metrics = metric_dict(y_test, lr_plain.predict(X_test), lr_plain.predict_proba(X_test)[:, 1])
lr_bal_metrics = metric_dict(y_test, lr_bal.predict(X_test), lr_bal.predict_proba(X_test)[:, 1])
lr_os_metrics = metric_dict(y_test, lr_os.predict(X_test), lr_os.predict_proba(X_test)[:, 1])

# Deliberately invalid leakage demonstration: oversample the full table before splitting.
X_leak_os, y_leak_os = oversample_training_df(X, y)
oversampled_rows = len(X_leak_os)
X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
    X_leak_os, y_leak_os, test_size=0.25, random_state=SEED, stratify=y_leak_os
)
rf_leak = build_pipeline(RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=2
)).fit(X_tr_l, y_tr_l)
leak_rf = metric_dict(y_te_l, rf_leak.predict(X_te_l), rf_leak.predict_proba(X_te_l)[:, 1])

print("Input / transformed:", input_columns, transformed_columns)
print("Train / test:", train_n, test_n)
print("Train fraud / test fraud:", train_fraud, test_fraud)
print("Oversampled rows:", oversampled_rows)
print("LR plain:", lr_plain_metrics)
print("LR balanced:", lr_bal_metrics)
print("LR oversampled:", lr_os_metrics)
print("Leakage RF:", leak_rf)

results_2 = {
    "input_columns": input_columns,
    "transformed_columns": transformed_columns,
    "train_n": train_n,
    "test_n": test_n,
    "train_fraud": train_fraud,
    "test_fraud": test_fraud,
    "oversampled_rows": oversampled_rows,
    "lr_plain": lr_plain_metrics,
    "lr_balanced": lr_bal_metrics,
    "lr_oversampled": lr_os_metrics,
    "leak_rf": leak_rf,
}
print("results_2 =", results_2)"""),
    markdown("### Answer 2.5\n\nClass weights and oversampling both increase attention to fraud, trading the plain model's very high accuracy for substantially higher recall. They do not change the underlying fraud prevalence or make every test decision fair; precision and PR-AUC remain limited by the difficult, rare positive class.\n\n### Answer 2.6\n\nThe leakage test is meaningless because duplicated fraud patterns created by resampling can appear in both the training and test sets, making them look unrealistically easy. The correct order is split first, fit preprocessing and resampling only on the training set, and keep the test set untouched."),
    markdown("## Task 3 - Ensembles and cross-validation"),
    code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

rf = build_pipeline(RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_leaf=5,
    class_weight="balanced_subsample", random_state=SEED, n_jobs=2
)).fit(X_train, y_train)
gb = build_pipeline(GradientBoostingClassifier(random_state=SEED)).fit(X_train, y_train)

rf_metrics = metric_dict(y_test, rf.predict(X_test), rf.predict_proba(X_test)[:, 1])
gb_metrics = metric_dict(y_test, gb.predict(X_test), gb.predict_proba(X_test)[:, 1])

lr_bal_cv = cross_val_score(lr_bal, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=2)
rf_cv = cross_val_score(rf, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=2)
gb_cv = cross_val_score(gb, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=2)

cv_mean = {
    "LR balanced": float(lr_bal_cv.mean()),
    "Random Forest": float(rf_cv.mean()),
    "Gradient Boosting": float(gb_cv.mean()),
}
cv_std = {
    "LR balanced": float(lr_bal_cv.std()),
    "Random Forest": float(rf_cv.std()),
    "Gradient Boosting": float(gb_cv.std()),
}
best_by_cv = max(cv_mean, key=cv_mean.get)

print("RF:", rf_metrics)
print("GB:", gb_metrics)
print("CV means:", cv_mean)
print("CV std:", cv_std)
print("Best by CV:", best_by_cv)

results_3 = {
    "rf": rf_metrics,
    "gb": gb_metrics,
    "cv_mean": cv_mean,
    "cv_std": cv_std,
    "best_by_cv": best_by_cv,
}
print("results_3 =", results_3)"""),
    markdown("### Answer 3.5\n\nPR-AUC is more informative than ROC-AUC here because it focuses on the positive fraud class and the precision-recall trade-off, while ROC-AUC can remain high when genuine transactions dominate. The Logistic Regression balanced model's PR-AUC is much lower than its ROC-AUC, showing that a strong-looking ROC-AUC does not guarantee useful fraud precision.\n\n### Answer 3.6\n\nStratified cross-validation preserves fraud prevalence in each fold and provides multiple, independent estimates instead of relying on one split. The standard deviation measures variability across folds: a smaller value indicates more stable performance, while a larger value indicates the estimate is more sensitive to which transactions form a fold."),
    markdown("## Task 4 - Tune the model and choose the threshold from cost"),
    code("""rf_grid = build_pipeline(RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=2,
    ))
param_grid = {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [10, 20, 40]}
grid = GridSearchCV(rf_grid, param_grid, cv=cv, scoring="average_precision", n_jobs=2)
grid.fit(X_train, y_train)
tuned_model = grid.best_estimator_

best_params = grid.best_params_
best_cv_pr_auc = float(grid.best_score_)
tuned_prob = tuned_model.predict_proba(X_test)[:, 1]
tuned_pred_05 = (tuned_prob >= 0.5).astype(int)
tuned_metrics = metric_dict(y_test, tuned_pred_05, tuned_prob)

thresholds = np.round(np.arange(0.02, 0.96, 0.02), 2)
oof_prob = cross_val_predict(tuned_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=2)[:, 1]

def total_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(COST_FN * fn + COST_FP * fp)

cost_by_threshold = [total_cost(y_train, (oof_prob >= t).astype(int)) for t in thresholds]
threshold = float(thresholds[int(np.argmin(cost_by_threshold))])
train_cost_at_threshold = int(min(cost_by_threshold))
train_cost_at_0_5 = total_cost(y_train, (oof_prob >= 0.5).astype(int))

plt.figure(figsize=(8, 4))
plt.plot(thresholds, cost_by_threshold, marker=".")
plt.axvline(threshold, color="red", linestyle="--", label=f"Selected threshold = {threshold:.2f}")
plt.xlabel("Probability threshold")
plt.ylabel("Training out-of-fold total cost ($)")
plt.title("Cost by decision threshold")
plt.legend()
plt.tight_layout()
plt.show()

test_pred_05 = tuned_pred_05
test_pred_threshold = (tuned_prob >= threshold).astype(int)
tn05, fp05, fn05, tp05 = confusion_matrix(y_test, test_pred_05).ravel()
tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, test_pred_threshold).ravel()

test_at_0_5 = {"TN": int(tn05), "FP": int(fp05), "FN": int(fn05), "TP": int(tp05), "cost": total_cost(y_test, test_pred_05)}
test_at_threshold = {"TN": int(tn_t), "FP": int(fp_t), "FN": int(fn_t), "TP": int(tp_t), "cost": total_cost(y_test, test_pred_threshold)}
test_at_threshold_precision = float(precision_score(y_test, test_pred_threshold, zero_division=0))
test_at_threshold_recall = float(recall_score(y_test, test_pred_threshold, zero_division=0))

print("Best parameters:", best_params)
print("Best CV PR-AUC:", best_cv_pr_auc)
print("Tuned test:", tuned_metrics)
print("Threshold:", threshold)
print("Train cost at threshold / 0.5:", train_cost_at_threshold, train_cost_at_0_5)
print("Test at 0.5:", test_at_0_5)
print("Test at threshold:", test_at_threshold)
print("Threshold precision / recall:", test_at_threshold_precision, test_at_threshold_recall)

results_4 = {
    "best_params": best_params,
    "best_cv_pr_auc": best_cv_pr_auc,
    "tuned_test": tuned_metrics,
    "threshold": threshold,
    "train_cost_at_threshold": train_cost_at_threshold,
    "train_cost_at_0_5": train_cost_at_0_5,
    "test_at_0_5": test_at_0_5,
    "test_at_threshold": test_at_threshold,
    "test_at_threshold_precision": test_at_threshold_precision,
    "test_at_threshold_recall": test_at_threshold_recall,
}
print("results_4 =", results_4)"""),
    markdown("### Answer 4.5\n\nThe threshold should come from error costs because a missed fraud costs $200 while an unnecessary review costs $5, so the model's default 0.5 does not reflect the business risk. Out-of-fold training probabilities avoid using the test set to select the threshold and therefore give an honest estimate of threshold performance.\n\n### Answer 4.6\n\nAt 0.5, the tuned model had 149 false positives and 35 false negatives; at the cost threshold it had 495 false positives and 22 false negatives. Precision fell to about 0.110, recall rose to about 0.735, and test cost fell from $7,745 to $6,875. The trade-off is intentional: the system accepts more reviews to catch more expensive frauds."),
    markdown("## Task 5 - Isolation Forest, importance and scoring"),
    code("""iso = IsolationForest(
    n_estimators=200,
    contamination=float(y_train.mean()),
    random_state=SEED,
)
iso_preprocessor = build_preprocessing()
preprocessed_train = iso_preprocessor.fit_transform(X_train)
preprocessed_test = iso_preprocessor.transform(X_test)
iso.fit(preprocessed_train)
iso_score = -iso.score_samples(preprocessed_test)
iso_pr_auc = float(average_precision_score(y_test, iso_score))
iso_roc_auc = float(roc_auc_score(y_test, iso_score))

feature_names = tuned_model.named_steps["pre"].get_feature_names_out()
clean_feature_names = [name.split("__", 1)[-1] for name in feature_names]
feature_importance = tuned_model.named_steps["model"].feature_importances_
importance_df = pd.DataFrame({"feature": clean_feature_names, "importance": feature_importance}).sort_values(
    "importance", ascending=False
)
top3_features = importance_df.head(3).to_dict("records")

def score_transaction(txn):
    txn = txn.copy()
    txn["amount_ratio"] = txn["amount_usd"] / txn["avg_amount_30d"]
    txn_df = pd.DataFrame([txn])[FEATURE_COLS]
    risk = float(tuned_model.predict_proba(txn_df)[0, 1] * 100)
    risk = round(risk, 1)
    if risk / 100 >= 0.60:
        action = "BLOCK"
    elif risk / 100 >= threshold:
        action = "REVIEW"
    else:
        action = "APPROVE"
    return risk, action

txn_a = {"hour":12,"day_of_week":2,"amount_usd":38.0,"merchant_category":"Restaurants","payment_method":"Card","device_type":"Mobile","is_new_device":0,"account_age_days":1100,"txns_last_24h":1,"avg_amount_30d":44.0,"failed_logins_24h":0,"distance_from_home_km":5.0,"is_international":0,"country_mismatch":0,"ip_risk_score":12,"is_first_time_merchant":0}
txn_b = {"hour":15,"day_of_week":5,"amount_usd":850.0,"merchant_category":"Electronics","payment_method":"Card","device_type":"Desktop","is_new_device":1,"account_age_days":300,"txns_last_24h":2,"avg_amount_30d":110.0,"failed_logins_24h":1,"distance_from_home_km":3800.0,"is_international":1,"country_mismatch":1,"ip_risk_score":55,"is_first_time_merchant":1}
txn_c = {"hour":2,"day_of_week":6,"amount_usd":520.0,"merchant_category":"Digital Goods","payment_method":"Wallet Balance","device_type":"Mobile","is_new_device":1,"account_age_days":9,"txns_last_24h":8,"avg_amount_30d":30.0,"failed_logins_24h":3,"distance_from_home_km":12.0,"is_international":0,"country_mismatch":0,"ip_risk_score":48,"is_first_time_merchant":1}

txn_results = {"Txn A": score_transaction(txn_a), "Txn B": score_transaction(txn_b), "Txn C": score_transaction(txn_c)}

test_risk = tuned_model.predict_proba(X_test)[:, 1] * 100
test_actions = np.where(test_risk / 100 >= 0.60, "BLOCK", np.where(test_risk / 100 >= threshold, "REVIEW", "APPROVE"))
action_transactions = {name: int((test_actions == name).sum()) for name in ["APPROVE", "REVIEW", "BLOCK"]}
action_frauds = {name: int(y_test.to_numpy()[test_actions == name].sum()) for name in ["APPROVE", "REVIEW", "BLOCK"]}

print("Isolation PR-AUC / ROC-AUC:", iso_pr_auc, iso_roc_auc)
print("Top 3 features:", top3_features)
print("Transactions:", txn_results)
print("Action transactions:", action_transactions)
print("Action frauds:", action_frauds)

results_5 = {
    "iso": {"PR_AUC": iso_pr_auc, "ROC_AUC": iso_roc_auc},
    "top3_features": top3_features,
    "Txn A": txn_results["Txn A"],
    "Txn B": txn_results["Txn B"],
    "Txn C": txn_results["Txn C"],
    "actions": {"transactions": action_transactions, "frauds": action_frauds},
}
print("results_5 =", results_5)"""),
    markdown("### Answer 5.5\n\nThe top features—amount ratio, amount, and hour—tell the team that transaction size relative to the account's usual behavior and the time of payment are most influential in this model. They are association-based importance values, not proof that those features cause fraud. In particular, `amount_ratio` is an engineered feature that combines amount with recent normal spending, so it can summarize unusual behavior more clearly than amount alone.\n\n### Answer 5.6\n\nIsolation Forest achieved only about 0.066 PR-AUC versus the tuned supervised model's about 0.496, although its ROC-AUC was 0.784. The supervised model is therefore much more useful with these labels. The review desk should prioritize the 106 BLOCK cases and review the 450 REVIEW cases, with a second pass focused on the 18 frauds in REVIEW and 43 in BLOCK; this is a practical use of the model's own counts. A limitation is that the simulation is only a proxy for real platform behavior, and the model may miss fraud or create reviews when transaction patterns, costs, or fraud tactics change."),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output = Path(__file__).resolve().parent / "fraud_detection_project.ipynb"
output.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(output)
