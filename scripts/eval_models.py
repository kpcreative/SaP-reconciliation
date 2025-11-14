# scripts/eval_models.py
import os
import argparse
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

def load_xy(df, drop_cols):
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore").fillna(-999)
    y = df["label"].astype(int)
    return X, y

def eval_model(model_wrapper, X, y, name="Model"):
    model = model_wrapper["model"]
    feature_cols = model_wrapper["feature_cols"]

    X = X.reindex(columns=feature_cols, fill_value=-999)

    probs = model.predict(X, num_iteration=getattr(model, "best_iteration", None))
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    try:
        auc = roc_auc_score(y, probs)
    except Exception:
        auc = None

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall: {rec:.3f}")
    print(f"F1: {f1:.3f}")
    if auc is not None:
        print(f"ROC AUC: {auc:.3f}")
    else:
        print("ROC AUC: not defined (only one class present).")

def main(args):
    if os.path.exists(args.pairwise_csv) and os.path.exists(args.pairwise_model):
        df = pd.read_csv(args.pairwise_csv)
        if not df.empty:
            X, y = load_xy(df, ["sale_row_index", "pv_row_id", "label"])
            Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            model_wrapper = joblib.load(args.pairwise_model)
            eval_model(model_wrapper, Xv, yv, name="Pairwise Model")
        else:
            print("Pairwise CSV is empty, skipping.")
    else:
        print("Pairwise CSV or model not found, skipping.")

    if os.path.exists(args.pnr_csv) and os.path.exists(args.pnr_model):
        dfp = pd.read_csv(args.pnr_csv)
        if not dfp.empty:
            Xp, yp = load_xy(dfp, ["pnr", "pv_row_id", "label"])
            Xtr, Xv, ytr, yv = train_test_split(Xp, yp, test_size=0.2, random_state=42, stratify=yp)

            model_wrapper = joblib.load(args.pnr_model)
            eval_model(model_wrapper, Xv, yv, name="PNR Model")
        else:
            print("PNR CSV is empty, skipping.")
    else:
        print("PNR CSV or model not found, skipping.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairwise_csv", default="data/training_pairs.csv")
    parser.add_argument("--pnr_csv", default="data/training_pnr_pairs.csv")
    parser.add_argument("--pairwise_model", default="models/model_pairwise.pkl")
    parser.add_argument("--pnr_model", default="models/model_pnr.pkl")
    args = parser.parse_args()
    main(args)
