#!/usr/bin/env python3
"""
Network Traffic Classification with Supervised Machine Learning
IT7009 Artificial Intelligence - Practical Project (Brief 1: Cyber)

Classifies network flows into 10 classes (Benign + 9 attack types such as
DoS, Exploits, Fuzzers, Reconnaissance, Shellcode, Backdoor and Worms) using
flow-based features (packet sizes, timings, flags, rates).

Pipeline
    1. Data preparation   - strip column names, drop duplicates, sanity checks
    2. Feature engineering - time features from Timestamp, port buckets,
                             drop identifiers (Flow ID, IPs, Timestamp),
                             drop constant columns, inf -> NaN -> median
    3. Models             - Random Forest and SVM (RBF kernel), each in a
                             scikit-learn Pipeline with scaling + one-hot encoding
    4. Evaluation         - 80/20 stratified split, accuracy / precision /
                             recall / F1 (weighted), confusion matrices
    5. Interpretability   - Random Forest feature importance (top 10)

Originally written as a Google Colab notebook; this is the same workflow as a
standalone script.

Usage
    python3 network_traffic_classifier.py --data dataset.csv
    python3 network_traffic_classifier.py --data dataset.csv --out results/
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

TARGET_COL = "Label"
ID_COLS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]


def port_bucket(p):
    """Group a port number into IANA ranges: well-known, registered, dynamic."""
    if pd.isna(p):
        return "unknown"
    try:
        p = int(p)
    except (TypeError, ValueError):
        return "unknown"
    if 0 <= p <= 1023:
        return "well_known"
    if 1024 <= p <= 49151:
        return "registered"
    return "dynamic"


def prepare(df):
    """Clean the raw flow data and engineer features."""
    df.columns = [c.strip() for c in df.columns]

    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows, {len(df)} remain")

    # Sanity checks: negative durations / ports should not exist
    for col in ("Flow Duration", "Src Port", "Dst Port"):
        if col in df.columns:
            print(f"  negative values in {col}: {(df[col] < 0).sum()}")

    # Time features from the timestamp, before it is dropped
    if "Timestamp" in df.columns:
        dt = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
        df["hour"] = dt.dt.hour
        df["dayofweek"] = dt.dt.dayofweek
        df["month"] = dt.dt.month

    # Port ranges carry more general meaning than raw port numbers
    for col, new in (("Src Port", "src_port_bucket"), ("Dst Port", "dst_port_bucket")):
        if col in df.columns:
            df[new] = df[col].apply(port_bucket)

    # inf values (e.g. bytes/s on zero-length flows) become NaN, imputed later
    df = df.replace([np.inf, -np.inf], np.nan)

    # Constant columns add nothing
    nunique = df.nunique(dropna=False)
    const_cols = [c for c in nunique[nunique <= 1].index if c != TARGET_COL]
    df = df.drop(columns=const_cols)
    print(f"Dropped {len(const_cols)} constant columns")

    # Identifiers make the model memorise hosts instead of learning behaviour
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    return df


def build_preprocessor(X):
    num = X.select_dtypes(exclude=["object", "string"]).columns
    cat = X.select_dtypes(include=["object", "string"]).columns
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def main():
    ap = argparse.ArgumentParser(description="Supervised network traffic classifier")
    ap.add_argument("--data", required=True, help="Path to the flow dataset CSV")
    ap.add_argument("--out", default=None, help="Folder to save confusion matrices and results")
    args = ap.parse_args()

    df = prepare(pd.read_csv(args.data))
    X, y = df.drop(columns=[TARGET_COL]), df[TARGET_COL]
    print(f"Features: {X.shape[1]}  Samples: {len(X)}  Classes: {y.nunique()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM": SVC(kernel="rbf"),
    }

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    results, pipelines = [], {}
    for name, model in models.items():
        pipe = Pipeline([("preprocessing", build_preprocessor(X)), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        pipelines[name] = pipe

        results.append([name,
                        accuracy_score(y_test, y_pred),
                        precision_score(y_test, y_pred, average="weighted", zero_division=0),
                        recall_score(y_test, y_pred, average="weighted", zero_division=0),
                        f1_score(y_test, y_pred, average="weighted", zero_division=0)])
        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, zero_division=0))

        if args.out:
            fig, ax = plt.subplots(figsize=(9, 8))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax,
                                                    xticks_rotation=45, colorbar=False)
            ax.set_title(f"Confusion matrix - {name}")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, f"confusion_{name.lower().replace(' ', '_')}.png"), dpi=120)
            plt.close(fig)

    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"])
    print("\n=== Model comparison (weighted averages) ===")
    print(results_df.round(4).to_string(index=False))

    rf = pipelines["Random Forest"]
    importance = pd.DataFrame({
        "Feature": rf.named_steps["preprocessing"].get_feature_names_out(),
        "Importance": rf.named_steps["model"].feature_importances_,
    }).sort_values("Importance", ascending=False)
    print("\n=== Top 10 features (Random Forest) ===")
    print(importance.head(10).round(4).to_string(index=False))

    if args.out:
        results_df.to_csv(os.path.join(args.out, "model_comparison.csv"), index=False)
        importance.head(20).to_csv(os.path.join(args.out, "feature_importance.csv"), index=False)


if __name__ == "__main__":
    main()
