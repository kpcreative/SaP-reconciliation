
import os, argparse
import pandas as pd
from pick_col import pick_column
from ml.features import compute_features_for_pair
from ml.ml_candidates import build_ml_candidate_pool   # NEW IMPORT

MATCHED_STATUSES = {"Matched ✅"}
EXCLUDE_STATUSES = {"Chargeback","Chargeback_Pending"}

def parse_refs(s: str):
    if pd.isna(s) or not s: return []
    return [x.strip() for x in str(s).split(",") if x.strip()]

def main(args):
    os.makedirs("data", exist_ok=True)
    sales = pd.read_csv(args.sales)
    pv = pd.read_csv(args.pv)
    recon = pd.read_csv(args.recon)
    pv_ref_col = pick_column(pv, ['Payment Gateway  reference ', 'Payment Gateway reference'])

    rows = []
    abs_tol = args.abs_tolerance
    rel_tol = args.rel_tolerance

    for _, rec in recon.iterrows():
        status = str(rec.get("reconciliation_status","")).strip()
        if status in EXCLUDE_STATUSES:
            continue
        sale_idx = rec.get("sale row_index")
        if pd.isna(sale_idx): continue
        sale_idx = int(sale_idx)
        if sale_idx not in sales.index: continue
        sale_row = sales.loc[sale_idx]

        # POSITIVES
        positive_pv_ids = set()
        if status in MATCHED_STATUSES and pv_ref_col and pd.notna(rec.get("matched_pg_references")):
            for ref in parse_refs(rec["matched_pg_references"]):
                hits = pv[pv[pv_ref_col].astype(str).str.strip() == ref]
                if hits.empty: continue
                pid = hits.index[0]
                feat = compute_features_for_pair(
                    sale_row, pv.loc[pid],
                    sales_df=sales, pv_df=pv,
                    config={"abs_tolerance": abs_tol, "rel_tolerance": rel_tol, "date_window_days": args.date_window_days}
                )
                if not (feat["amount_within_abs_tol"] or feat["amount_within_rel_tol"]):
                    continue
                feat["sale_row_index"] = sale_idx
                feat["pv_row_id"] = pid
                feat["label"] = 1
                rows.append(feat)
                positive_pv_ids.add(pid)

        # ML candidate pool (broader)
        ml_pool = build_ml_candidate_pool(
            sale_row, pv, sales_df=sales,
            config={"abs_tolerance": abs_tol, "rel_tolerance": rel_tol, "date_window_days": args.date_window_days},
            max_random=30
        )
        if ml_pool is None or ml_pool.empty:
            continue

        neg_added = 0
        needed = args.neg_per_sale

        for pv_idx, pv_row in ml_pool.iterrows():
            if neg_added >= needed:
                break
            if pv_idx in positive_pv_ids:
                continue
            feat = compute_features_for_pair(
                sale_row, pv_row, sales_df=sales, pv_df=pv,
                config={"abs_tolerance": abs_tol, "rel_tolerance": rel_tol, "date_window_days": args.date_window_days}
            )
            tol_ok = (feat["amount_within_abs_tol"] or feat["amount_within_rel_tol"])
            cand_type = pv_row.get("ml_candidate_type","")
            if tol_ok and feat["currency_match"] == 1 and cand_type in {"direct_pg_ref","bridged_pg_ref"}:
                continue
            feat["sale_row_index"] = sale_idx
            feat["pv_row_id"] = pv_idx
            feat["label"] = 0
            rows.append(feat)
            neg_added += 1

        if neg_added == 0:
            extra = ml_pool[~ml_pool.index.isin(list(positive_pv_ids))].head(args.neg_per_sale)
            for pv_idx, pv_row in extra.iterrows():
                feat = compute_features_for_pair(
                    sale_row, pv_row, sales_df=sales, pv_df=pv,
                    config={"abs_tolerance": abs_tol, "rel_tolerance": rel_tol, "date_window_days": args.date_window_days}
                )
                feat["sale_row_index"] = sale_idx
                feat["pv_row_id"] = pv_idx
                feat["label"] = 0
                rows.append(feat)

    # ---------- AGGREGATED LABEL BLOCK (ADD HERE) ----------
    if args.enable_aggregated_labels:
        sales_amount_map = {}
        from loaders import to_cents
        for idx, srow in sales.iterrows():
            raw = (srow.get('FOP 1 Amount ') or srow.get('FOP 1 Amount') or
                   srow.get('Total fare ') or srow.get('Total fare'))
            sales_amount_map[idx] = to_cents(raw)

        pnr_col = 'PNR ' if 'PNR ' in sales.columns else ('PNR' if 'PNR' in sales.columns else None)
        if pnr_col:
            grouped = sales.groupby(pnr_col)
            existing_pairs = {(r["sale_row_index"], r["pv_row_id"]) for r in rows}
            for pnr_val, grp in grouped:
                if len(grp) < 2:
                    continue
                sale_sum = 0
                valid = True
                for gi, grow in grp.iterrows():
                    a = sales_amount_map.get(gi)
                    if a is None:
                        valid = False
                        break
                    sale_sum += a
                if not valid or sale_sum == 0:
                    continue
                pv_amt_col = pick_column(pv, [' Sale Amount ', 'Sale Amount', 'Sale amount'])
                if not pv_amt_col:
                    continue
                candidate_pv = []
                for pv_idx, pv_row in pv.iterrows():
                    pv_amt = to_cents(pv_row.get(pv_amt_col))
                    if pv_amt is None:
                        continue
                    if abs(pv_amt - sale_sum) <= int(round(args.abs_tolerance * 100)):
                        candidate_pv.append((pv_idx, pv_row))
                if not candidate_pv:
                    continue
                for pv_idx, pv_row in candidate_pv:
                    for gi, grow in grp.iterrows():
                        if (gi, pv_idx) in existing_pairs:
                            continue
                        feat = compute_features_for_pair(
                            grow, pv_row,
                            sales_df=sales, pv_df=pv,
                            config={"abs_tolerance": args.abs_tolerance,
                                    "rel_tolerance": args.rel_tolerance,
                                    "date_window_days": args.date_window_days}
                        )
                        if feat.get("aggregated_candidate") == 1 or feat.get("pv_equals_pnr_total") == 1:
                            feat["sale_row_index"] = gi
                            feat["pv_row_id"] = pv_idx
                            feat["label"] = 1
                            feat["aggregated_label"] = 1
                            rows.append(feat)
                            existing_pairs.add((gi, pv_idx))
    # -------------------------------------------------------

    out = pd.DataFrame(rows).drop_duplicates(subset=["sale_row_index","pv_row_id"])
    out.to_csv(args.out, index=False)
    pos = out[out.label==1]; neg = out[out.label==0]
    print(f"Rebuilt training pairs: {len(out)} -> {args.out}")
    print(f"Positives={len(pos)} Negatives={len(neg)} Pos%={len(pos)/max(len(out),1):.2%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sales", default="data/sales.csv")
    ap.add_argument("--pv", default="data/pv.csv")
    ap.add_argument("--recon", default="data/reconciliation_results.csv")
    ap.add_argument("--out", default="data/training_pairs.csv")
    ap.add_argument("--neg_per_sale", type=int, default=6)
    ap.add_argument("--date_window_days", type=int, default=7)
    ap.add_argument("--abs_tolerance", type=float, default=1.0)
    ap.add_argument("--rel_tolerance", type=float, default=0.005)
    ap.add_argument("--enable_aggregated_labels", action="store_true")  # NEW FLAG
    args = ap.parse_args()
    main(args)