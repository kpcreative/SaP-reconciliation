import os
import pandas as pd
import joblib
import time
from pick_col import pick_column
from ml.features import compute_features_for_pairs
from ml.pnr_features import compute_pnr_features
from candidate import build_pv_candidates_for_sale
from bridge_map import PNR_TO_PGREF_MAP
from loaders import to_cents
from typing import Optional, Dict, Any
import numpy as np
import streamlit as st
ML_AUDIT_PATH = "data/ml_audit.csv"
PAIRWISE_MODEL_PATH = "models/model_pairwise.pkl"
PNR_MODEL_PATH = "models/model_pnr.pkl"

def load_model(path: str = PAIRWISE_MODEL_PATH):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

def load_pnr_model(path: str = PNR_MODEL_PATH):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

def ml_suggest_for_sale(
    sale_row: pd.Series,
    candidates_df: pd.DataFrame,
    model_wrapper: Optional[Dict[str, Any]],
    sales_df: pd.DataFrame,
    pv_df: pd.DataFrame,
    config: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if candidates_df is None or candidates_df.empty:
        return None
    if model_wrapper is None:
        return None
    # st.write("sales",sale_row)
    # st.write("candidate",candidates_df)
    model = model_wrapper["model"]
    feature_cols = model_wrapper["feature_cols"]
    feat_df = compute_features_for_pairs(sale_row, candidates_df, sales_df, pv_df, config)
    if feat_df.empty:
        return None
    X = feat_df.reindex(columns=feature_cols, fill_value=-999)
    probs = model.predict(X, num_iteration=getattr(model, "best_iteration", None))
   
    best_idx_loc = int(feat_df.index[probs.argmax()])
    best_prob = float(probs.max())
    res = {
        "pv_indices": [best_idx_loc],
        "confidence": best_prob,
        "features": feat_df.loc[best_idx_loc].to_dict(),
        "all_probs": {int(idx): float(p) for idx, p in zip(feat_df.index.tolist(), probs.tolist())}
    }
    # audit
    try:
        audit_row = {"timestamp": time.time(), "sale_row_index": int(sale_row.name) if sale_row.name is not None else None,
                     "pv_index": int(best_idx_loc), "confidence": best_prob}
        for k, v in res["features"].items():
            audit_row[f"f_{k}"] = v
        audf = pd.DataFrame([audit_row])
        if os.path.exists(ML_AUDIT_PATH):
            audf.to_csv(ML_AUDIT_PATH, mode="a", header=False, index=False)
        else:
            audf.to_csv(ML_AUDIT_PATH, index=False)
    except Exception:
        pass
    return res

def greedy_subset_sum(sale_rows, target_cents, max_subset=3, tol_rel=0.02, tol_abs_cents=10000):
    from itertools import combinations
    amounts = [(r['sale_row_index'], int(r['sale_amount_cents'])) for r in sale_rows if r.get('sale_amount_cents') is not None]
    for k in range(1, min(max_subset, len(amounts)) + 1):
        for comb in combinations(amounts, k):
            s = sum([a for _, a in comb])
            rel = abs(s - target_cents) / max(abs(target_cents), 1)
            if rel <= tol_rel or abs(s - target_cents) <= tol_abs_cents:
                return [int(idx) for idx, _ in comb]
    return None

def pnr_assign_if_confident(unmatched_df, sales_df, pv_df, pnr_model_wrapper, config):
    AUTO_PNR_THR = config.get("pnr_auto_threshold", 0.90)
    SUGGEST_PNR_THR = config.get("pnr_suggest_threshold", 0.75)
    auto_assign = []
    suggested = []
    remaining = []
    sale_rows = unmatched_df[unmatched_df["source_type"] == "SALE"]
    if sale_rows.empty:
        # nothing to do
        remaining = unmatched_df.to_dict("records")
        return auto_assign, suggested, remaining
    grp = sale_rows.groupby("PNR")
    pnr_model = pnr_model_wrapper["model"] if pnr_model_wrapper else None
    pnr_feat_cols = pnr_model_wrapper["feature_cols"] if pnr_model_wrapper else []
    for pnr, group in grp:
        if pd.isna(pnr) or str(pnr).strip() == "":
            for _, r in group.iterrows():
                remaining.append(r.to_dict())
            continue
        # candidate PV rows selection: prefer bridged refs if exist
        bridged_refs = PNR_TO_PGREF_MAP.get(str(pnr).strip(), set())
        if bridged_refs:
            pv_ref_col = pick_column(pv_df, ['Payment Gateway  reference ', 'Payment Gateway reference'])
            candidates = pv_df[pv_df[pv_ref_col].astype(str).str.strip().isin(list(bridged_refs))] if pv_ref_col else pv_df
            if candidates.empty:
                candidates = pv_df
        else:
            candidates = pv_df
        if candidates is None or candidates.empty:
            for _, r in group.iterrows():
                remaining.append(r.to_dict())
            continue
        feat_rows = []
        idxs = []
        for pv_idx, pv_row in candidates.iterrows():
            feat = compute_pnr_features(pnr, sales_df, pv_row, pv_df=pv_df, config=config)
            feat_rows.append(feat)
            idxs.append(pv_idx)
        if not feat_rows:
            for _, r in group.iterrows():
                remaining.append(r.to_dict())
            continue
        feat_df = pd.DataFrame(feat_rows, index=idxs)
        X = feat_df.reindex(columns=pnr_feat_cols, fill_value=-999) if pnr_feat_cols else feat_df.fillna(-999)
        if pnr_model is None:
            for _, r in group.iterrows():
                remaining.append(r.to_dict())
            continue
        probs = pnr_model.predict(X, num_iteration=getattr(pnr_model, "best_iteration", None))
        best_idx = int(feat_df.index[np.argmax(probs)])
        best_prob = float(probs.max())
        best_pv_amt = feat_df.loc[best_idx]['pv_amount_cents'] if 'pv_amount_cents' in feat_df.columns else None
        pnr_total = feat_df.loc[best_idx]['pnr_sale_amount_cents'] if 'pnr_sale_amount_cents' in feat_df.columns else None
        safe_amount_align = False
        if best_pv_amt is not None and pnr_total is not None:
            denom = max(abs(int(pnr_total)), 1)
            rel_diff = abs(int(best_pv_amt) - int(pnr_total)) / denom
            safe_amount_align = (rel_diff <= config.get("pnr_amount_rel_tol", 0.02)) or (abs(int(best_pv_amt) - int(pnr_total)) <= int(config.get("pnr_amount_abs_tol", 100)*100))
        if best_prob >= AUTO_PNR_THR and safe_amount_align:
            auto_assign.append({"pnr": pnr, "pv_idx": best_idx, "confidence": best_prob, "sale_row_indices": group["sale row_index"].dropna().astype(int).tolist()})
        elif best_prob >= SUGGEST_PNR_THR and safe_amount_align:
            suggested.append({"pnr": pnr, "pv_idx": best_idx, "confidence": best_prob, "sale_row_indices": group["sale row_index"].dropna().astype(int).tolist()})
        else:
            for _, r in group.iterrows():
                remaining.append(r.to_dict())
    return auto_assign, suggested, remaining

def reconcile_with_ml(
    unmatched_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    pv_df: pd.DataFrame,
    pairwise_model_wrapper: Optional[Dict[str, Any]],
    config: Dict[str, Any]
):
    # load pnr model
    pnr_wrapper = load_pnr_model()
    auto_assignments, pnr_suggestions, remaining_records = pnr_assign_if_confident(unmatched_df, sales_df, pv_df, pnr_wrapper, config)
    # build output lists
    auto_matches = []
    suggested_matches = []
    still_remaining = []
    # apply auto_assignments: create rows similar format to unmatched rows but marked as matched
    for a in auto_assignments:
        pv_idx = a["pv_idx"]
        for sale_idx in a["sale_row_indices"]:
            out = {"source_type": "SALE", "sale_row_index": int(sale_idx),
                   "PNR": a["pnr"], "ml_candidate_pv_index": int(pv_idx),
                   "ml_confidence": float(a["confidence"]), "reconciliation_status": "PNR_ML_AutoMatch",
                   "reason": f"PNR-level ML auto-assigned pv_idx={pv_idx} conf={a['confidence']:.3f}"}
            auto_matches.append(out)
    # pnr suggestions (to show in UI)
    for s in pnr_suggestions:
        out = {"source_type": "SALE", "sale_row_index": int(s["sale_row_indices"][0]) if s["sale_row_indices"] else None,
               "PNR": s["pnr"], "ml_candidate_pv_index": int(s["pv_idx"]),
               "ml_confidence": float(s["confidence"]), "reconciliation_status": "PNR_ML_Suggested",
               "reason": f"PNR-level ML suggested pv_idx={s['pv_idx']} conf={s['confidence']:.3f}",
               "sale_row_indices": s["sale_row_indices"]}
        suggested_matches.append(out)
    # remaining_records -> convert to DataFrame then run pairwise ML per sale row
    remaining_df = pd.DataFrame(remaining_records) if remaining_records else pd.DataFrame(columns=unmatched_df.columns)
    # run pairwise ML suggestions on remaining_df (SALE rows only)
    pairwise_auto = []
    pairwise_suggested = []
    pairwise_still = []
    for _, r in remaining_df.iterrows():
        if r.get("source_type") != "SALE":
            pairwise_still.append(r.to_dict())
            continue
        sale_row_idx = r.get("sale_row_index") or r.get("sale row_index")
        if pd.isna(sale_row_idx):
            pairwise_still.append(r.to_dict())
            continue
        sale_row_idx = int(sale_row_idx)
        if sale_row_idx not in sales_df.index:
            pairwise_still.append(r.to_dict())
            continue
        sale_row = sales_df.loc[sale_row_idx]
        candid = build_pv_candidates_for_sale(sale_row, pv_df, config.get("date_window_days", 7), int(config.get("abs_tolerance", 1.0) * 100))
        if candid is None or candid.empty:
            pairwise_still.append(r.to_dict())
            continue
        suggestion = ml_suggest_for_sale(sale_row, candid, pairwise_model_wrapper, sales_df, pv_df, config)
        if not suggestion:
            pairwise_still.append(r.to_dict())
            continue
        conf = suggestion["confidence"]
        pv_idx = suggestion["pv_indices"][0]
        out = r.to_dict()
        out.update({"ml_candidate_pv_index": int(pv_idx), "ml_candidate_pv_ref": None, "ml_confidence": float(conf)})
        pv_ref_col = pick_column(pv_df, ['Payment Gateway  reference ', 'Payment Gateway reference'])
        try:
            out["ml_candidate_pv_ref"] = pv_df.loc[pv_idx, pv_ref_col] if pv_ref_col in pv_df.columns else None
        except Exception:
            out["ml_candidate_pv_ref"] = None
        if conf >= config.get("ml_auto_threshold", 0.95):
            out["reconciliation_status"] = "ML_AutoMatch"
            out["reason"] = f"ML auto-matched (conf={conf:.3f})"
            pairwise_auto.append(out)
        elif conf >= config.get("ml_suggest_threshold", 0.75):
            out["reconciliation_status"] = "ML_Suggested"
            out["reason"] = f"ML suggested (conf={conf:.3f})"
            pairwise_suggested.append(out)
        else:
            pairwise_still.append(r.to_dict())

    auto_df = pd.DataFrame(auto_matches + pairwise_auto)
    suggested_df = pd.DataFrame(suggested_matches + pairwise_suggested)
    still_df = pd.DataFrame(pairwise_still)
    return auto_df, suggested_df, still_df