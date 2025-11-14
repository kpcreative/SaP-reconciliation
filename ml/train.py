import os
import pandas as pd
import joblib
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import lightgbm as lgb

def load_xy(df, drop_cols):
    """Prepare X, y for training: drop unwanted cols, keep only numeric features."""

    # Make sure label exists
    if "label" not in df.columns:
        raise ValueError("CSV missing required column 'label'")

    # Extract y first
    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)

    # Now drop unwanted cols (but not label, since we already took it)
    drop_cols_no_label = [c for c in drop_cols if c in df.columns and c != "label"]
    X = df.drop(columns=drop_cols_no_label + ["label"], errors="ignore").fillna(-999)

    # Ensure only numeric or bool features remain
    for col in X.columns:
        if not (pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col])):
            print(f"⚠️ Dropping non-numeric column: {col}")
            X = X.drop(columns=[col])

    return X, y


def train_lgb(X_train, y_train, X_val, y_val, params=None, rounds=500):
    """Train LightGBM binary classifier."""
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)
    if params is None:
        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "verbosity": -1,
            "seed": 42,
        }
    bst = lgb.train(
        params,
        lgb_train,
        num_boost_round=rounds,
        valid_sets=[lgb_train, lgb_val],
    )
    return bst

def main(args):
    os.makedirs("models", exist_ok=True)

    # 1) Pairwise model
    pair_csv = args.pairwise_csv
    if os.path.exists(pair_csv):
        df = pd.read_csv(pair_csv)
        if df.empty:
            print("⚠️ Pairwise CSV is empty:", pair_csv)
        else:
            drop_cols = ["sale_row_index", "pv_row_id", "label"]
            X, y = load_xy(df, drop_cols)
            print("✅ Pairwise training features:", X.columns.tolist())

            Xtr, Xv, ytr, yv = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            bst = train_lgb(Xtr, ytr, Xv, yv, rounds=args.rounds)
            joblib.dump({"model": bst, "feature_cols": X.columns.tolist()}, args.pairwise_model_out)
            print("💾 Saved pairwise model:", args.pairwise_model_out)

            # Evaluate
            ypred = bst.predict(Xv, num_iteration=bst.best_iteration)
            print("📊 Pairwise metrics AUC:", roc_auc_score(yv, ypred))
            prec, rec, f1, _ = precision_recall_fscore_support(
                yv, (ypred >= 0.5).astype(int), average="binary", zero_division=0
            )
            print(f"Pairwise prec {prec:.3f} rec {rec:.3f} f1 {f1:.3f}")
    else:
        print("❌ Pairwise training CSV not found at", pair_csv)

    # 2) PNR model
    pnr_csv = args.pnr_csv
    if os.path.exists(pnr_csv):
        dfp = pd.read_csv(pnr_csv)
        if dfp.empty:
            print("⚠️ PNR CSV is empty:", pnr_csv)
        else:
            drop_cols = ["pv_row_id", "pnr", "label"]
            Xp, yp = load_xy(dfp, drop_cols)
            print("✅ PNR training features:", Xp.columns.tolist())

            Xtr, Xv, ytr, yv = train_test_split(
                Xp, yp, test_size=0.2, random_state=42, stratify=yp
            )
            bst_pnr = train_lgb(Xtr, ytr, Xv, yv, rounds=args.rounds)
            joblib.dump({"model": bst_pnr, "feature_cols": Xp.columns.tolist()}, args.pnr_model_out)
            print("💾 Saved PNR model:", args.pnr_model_out)

            # Evaluate
            ypred = bst_pnr.predict(Xv, num_iteration=bst_pnr.best_iteration)
            print("📊 PNR metrics AUC:", roc_auc_score(yv, ypred))
            prec, rec, f1, _ = precision_recall_fscore_support(
                yv, (ypred >= 0.5).astype(int), average="binary", zero_division=0
            )
            print(f"PNR prec {prec:.3f} rec {rec:.3f} f1 {f1:.3f}")
    else:
        print("❌ PNR training CSV not found at", pnr_csv)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairwise_csv", default="data/training_pairs.csv")
    parser.add_argument("--pnr_csv", default="data/training_pnr_pairs.csv")
    parser.add_argument("--pairwise_model_out", default="models/model_pairwise.pkl")
    parser.add_argument("--pnr_model_out", default="models/model_pnr.pkl")
    parser.add_argument("--rounds", type=int, default=500)
    args = parser.parse_args()
    main(args)
