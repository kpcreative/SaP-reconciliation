import os
import pandas as pd
import argparse
from bridge_map import rebuild_pnr_pgref_map
from pick_col import pick_column
from ml.pnr_features import compute_pnr_features

def main(args):
    os.makedirs("data", exist_ok=True)

    # ✅ Load sales.csv directly
    if not os.path.exists(args.sales):
        raise FileNotFoundError(f"Sales file not found: {args.sales}")
    sales = pd.read_csv(args.sales)

    pv = pd.read_csv(args.pv)
    recon = pd.read_csv(args.recon)

    # optional: only if you still want mapping logic from XPP
    # xpp = pd.read_csv(args.xpp) if os.path.exists(args.xpp) else pd.DataFrame()
    # rebuild_pnr_pgref_map(xpp)

    pv_ref_col = pick_column(pv, ['Payment Gateway  reference ', 'Payment Gateway reference'])

    rows = []
    all_pnrs = sales['PNR '].dropna().astype(str).unique().tolist()

    for pv_idx, pv_row in pv.reset_index().iterrows():
        matched_pnrs = set()
        for _, r in recon.iterrows():
            if pd.notna(r.get("matched_pg_ids")):
                v = r.get("matched_pg_ids")
                try:
                    import ast
                    lst = ast.literal_eval(v) if isinstance(v, str) and v.strip().startswith("[") else [int(v)]
                    if pv_idx in lst:
                        pn = r.get("PNR") or r.get("PNR ")
                        if pd.notna(pn):
                            matched_pnrs.add(str(pn).strip())
                except Exception:
                    pass
            if pd.notna(r.get("matched_pg_references")):
                refs = [x.strip() for x in str(r.get("matched_pg_references")).split(",") if x.strip()]
                pv_ref = str(pv_row.get(pv_ref_col)).strip() if pv_ref_col else None
                if pv_ref and pv_ref in refs:
                    pn = r.get("PNR") or r.get("PNR ")
                    if pd.notna(pn):
                        matched_pnrs.add(str(pn).strip())

        # positives
        for pnr in matched_pnrs:
            feat = compute_pnr_features(pnr, sales, pv_row, pv_df=pv)
            feat["pv_row_id"] = int(pv_idx)
            feat["pnr"] = pnr
            feat["label"] = 1
            rows.append(feat)

        # negatives
        neg_added = 0
        for candidate_pnr in all_pnrs:
            if neg_added >= args.neg_per_pv:
                break
            if candidate_pnr in matched_pnrs:
                continue
            feat = compute_pnr_features(candidate_pnr, sales, pv_row, pv_df=pv)
            feat["pv_row_id"] = int(pv_idx)
            feat["pnr"] = candidate_pnr
            feat["label"] = 0
            rows.append(feat)
            neg_added += 1

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("Wrote", args.out, "rows:", len(out))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sales", default="data/sales.csv")  # ✅ NEW ARG
    parser.add_argument("--pv", default="data/pv.csv")
    parser.add_argument("--recon", default="data/reconciliation_results.csv")
    parser.add_argument("--out", default="data/training_pnr_pairs.csv")
    parser.add_argument("--neg_per_pv", type=int, default=3)
    args = parser.parse_args()
    main(args)
