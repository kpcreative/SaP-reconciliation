# ml/generate_training_pairs.py
import os
import pandas as pd
import argparse
import ast
from pick_col import pick_column
from ml.features import compute_features_for_pair
from candidate import build_pv_candidates_for_sale

def main(args):
    os.makedirs("data", exist_ok=True)

    # ✅ Load only the 3 required inputs
    sales_df = pd.read_csv(args.sales)
    pv_df = pd.read_csv(args.pv)
    recon_df = pd.read_csv(args.recon)

    pv_ref_col = pick_column(
        pv_df,
        ['Payment Gateway  reference ', 'Payment Gateway reference','Payment Gateway  reference ']
    )

    rows = []
    for _, r in recon_df.iterrows():
        sale_idx = (
            r.get("sale row_index")
            or r.get("sale_row_index")
            or r.get("sale_rowindex")
        )
        if pd.isna(sale_idx) or sale_idx is None:
            continue
        sale_idx = int(sale_idx)
        if sale_idx not in sales_df.index:
            continue

        sale_row = sales_df.loc[sale_idx]

        # ----------------
        # Positives
        # ----------------
        matched_ids = []
        if "matched_pg_ids" in r and pd.notna(r["matched_pg_ids"]):
            try:
                mid = r["matched_pg_ids"]
                if isinstance(mid, str):
                    matched_ids = ast.literal_eval(mid)
                else:
                    matched_ids = [int(mid)]
            except Exception:
                try:
                    matched_ids = [int(r["matched_pg_ids"])]
                except Exception:
                    matched_ids = []

        if not matched_ids and "matched_pg_references" in r and pd.notna(r["matched_pg_references"]):
            refs = [
                x.strip()
                for x in str(r["matched_pg_references"]).split(",")
                if x.strip()
            ]
            for ref in refs:
                matches = (
                    pv_df[pv_df[pv_ref_col].astype(str).str.strip() == ref]
                    if pv_ref_col
                    else pd.DataFrame()
                )
                
                for idx, _ in matches.iterrows():
                    matched_ids.append(int(idx))
                    # print("Found by reference", ref, "->", idx)

        for pid in matched_ids:
            try:
                pv_row = pv_df.loc[pid]
            except Exception:
                continue
            feat = compute_features_for_pair(sale_row, pv_row, sales_df=sales_df, pv_df=pv_df)
            feat["sale_row_index"] = sale_idx
            feat["pv_row_id"] = int(pid)
            feat["label"] = 1
            rows.append(feat)

        # ----------------
        # Negatives
        # ----------------
        try:
            candidates = build_pv_candidates_for_sale(
                sale_row, pv_df,
                args.date_window_days,
                int(args.abs_tolerance * 100)
            )
        except Exception:
            candidates = pd.DataFrame()

        neg_count = 0
        if candidates is not None and not candidates.empty:
            for pv_idx, pv_row in candidates.iterrows():
                if neg_count >= args.neg_per_sale:
                    break
                if pv_idx in matched_ids:
                    continue
                feat = compute_features_for_pair(sale_row, pv_row, sales_df=sales_df, pv_df=pv_df)
                feat["sale_row_index"] = sale_idx
                feat["pv_row_id"] = int(pv_idx)
                feat["label"] = 0
                rows.append(feat)
                neg_count += 1

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print("✅ Wrote", args.out, "rows:", len(out_df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sales", default="data/sales.csv")
    parser.add_argument("--pv", default="data/pv.csv")
    parser.add_argument("--recon", default="data/reconciliation_results.csv")
    parser.add_argument("--out", default="data/training_pairs.csv")
    parser.add_argument("--neg_per_sale", type=int, default=3)
    parser.add_argument("--date_window_days", type=int, default=7)
    parser.add_argument("--abs_tolerance", type=float, default=1.0)
    args = parser.parse_args()
    main(args)
