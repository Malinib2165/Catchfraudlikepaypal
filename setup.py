import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

SEED = 42
DATA_PATH = str(Path(__file__).resolve().parent / "data" / "transactions_project.csv")
COST_FN = 200
COST_FP = 5
CAT_COLS = ["merchant_category", "payment_method", "device_type"]

np.random.seed(SEED)


def build_preprocessing(num_cols, cat_cols=CAT_COLS):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def build_pipeline(model, num_cols, cat_cols=CAT_COLS):
    return Pipeline([
        ("pre", build_preprocessing(num_cols, cat_cols)),
        ("model", model),
    ])


def oversample_training_df(X_train, y_train, seed=SEED):
    train_df = X_train.copy()
    train_df["fraud"] = y_train.values

    genuine = train_df[train_df["fraud"] == 0]
    fraud = train_df[train_df["fraud"] == 1]

    fraud_upsampled = resample(
        fraud,
        replace=True,
        n_samples=len(genuine),
        random_state=seed,
    )
    balanced_df = pd.concat([genuine, fraud_upsampled], axis=0).sample(frac=1, random_state=seed)

    X_bal = balanced_df.drop(columns=["fraud"])
    y_bal = balanced_df["fraud"]
    return X_bal, y_bal


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 3),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 3),
    }


def total_cost(y_true, y_pred, cost_fn=COST_FN, cost_fp=COST_FP):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(cost_fn * fn + cost_fp * fp)