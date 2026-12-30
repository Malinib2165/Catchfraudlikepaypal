from pathlib import Path
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Explore and clean transaction"))

from cleaningsteps import load_and_clean
from setup import CAT_COLS, SEED, build_pipeline, build_preprocessing, compute_metrics, oversample_training_df


df = load_and_clean()
drop_cols = ["txn_id", "fraud"] + CAT_COLS
NUM_COLS = [c for c in df.columns if c not in drop_cols]
FEATURE_COLS = NUM_COLS + CAT_COLS

X = df[FEATURE_COLS].copy()
y = df["fraud"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)

pre_fit_check = build_preprocessing(NUM_COLS, CAT_COLS).fit(X_train)
transformed_cols = len(pre_fit_check.get_feature_names_out())
print(f"Input cols: {X.shape[1]}, Transformed cols: {transformed_cols}")
print(f"Train n/fraud: {len(X_train)}/{int(y_train.sum())}, Test n/fraud: {len(X_test)}/{int(y_test.sum())}")

# 1. Plain LR
lr_plain = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), NUM_COLS).fit(X_train, y_train)
m_lr_plain = compute_metrics(y_test, lr_plain.predict(X_test), lr_plain.predict_proba(X_test)[:, 1])

# 2. Balanced LR
lr_bal = build_pipeline(
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), NUM_COLS
).fit(X_train, y_train)
m_lr_bal = compute_metrics(y_test, lr_bal.predict(X_test), lr_bal.predict_proba(X_test)[:, 1])

# 3. Oversampled training LR
X_train_os, y_train_os = oversample_training_df(X_train, y_train, seed=SEED)
lr_os = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), NUM_COLS).fit(X_train_os, y_train_os)
m_lr_os = compute_metrics(y_test, lr_os.predict(X_test), lr_os.predict_proba(X_test)[:, 1])

# 4. Leakage test (oversample whole table first, then split)
X_leak_os, y_leak_os = oversample_training_df(X, y, seed=SEED)
oversampled_rows = len(X_leak_os)
X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
    X_leak_os, y_leak_os, test_size=0.25, random_state=SEED, stratify=y_leak_os
)
rf_leak = build_pipeline(
    RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=2),
    NUM_COLS,
).fit(X_tr_l, y_tr_l)
m_rf_leak = compute_metrics(y_te_l, rf_leak.predict(X_te_l), rf_leak.predict_proba(X_te_l)[:, 1])

results_2 = {
    "input_transformed_columns": f"{X.shape[1]}/{transformed_cols}",
    "train_test_n": f"{len(X_train)}/{len(X_test)}",
    "train_test_fraud": f"{int(y_train.sum())}/{int(y_test.sum())}",
    "oversampled_rows": oversampled_rows,
    "lr_plain": m_lr_plain,
    "lr_balanced": m_lr_bal,
    "lr_oversampled": m_lr_os,
    "leak_rf": m_rf_leak,
}
print(results_2)