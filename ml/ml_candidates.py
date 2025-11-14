
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from pick_col import pick_column
from loaders import to_cents
from bridge_map import PNR_TO_PGREF_MAP

def build_ml_candidate_pool(
    sale_row: pd.Series,
    pv_df: pd.DataFrame,
    sales_df: Optional[pd.DataFrame],
    config: Dict[str, Any],
    max_random: int = 20,
    near_rel_window: float = 0.12,
    far_rel_min: float = 0.30
) -> pd.DataFrame:
    """
    Broader candidate pool for ML training (NOT used by rules).
    Returns DataFrame with 'ml_candidate_type' indicating origin.

    Strategy:
      1. Direct PG reference matches (if any).
      2. Bridged PG reference matches (via PNR map).
      3. Near-amount (within near_rel_window but outside tolerance).
      4. Far-amount (very different amounts, > far_rel_min rel diff).
      5. Random fallback rows.

    Each added with tag in 'ml_candidate_type'.
    """
    if pv_df is None or pv_df.empty:
        return pv_df.head(0)

    abs_tol = config.get("abs_tolerance", 1.0)
    rel_tol = config.get("rel_tolerance", 0.005)
    abs_tol_cents = int(round(abs_tol * 100))

    pv_ref_col = pick_column(pv_df, ['Payment Gateway  reference ', 'Payment Gateway reference'])
    pv_amt_col = pick_column(pv_df, [' Sale Amount ', 'Sale Amount', 'Sale amount'])
    pv_currency_col = pick_column(pv_df, [' Currency', 'Currency', 'Currency of Total fare'])
    pv_date_col = pick_column(pv_df, ['Date of Payment received', 'Date of payment received'])

    if not pv_amt_col:
        return pv_df.head(0)

    sale_pg_ref = sale_row.get('Payment Gateway  reference ')
    sale_pnr = sale_row.get('PNR ') or sale_row.get('PNR')
    sale_amt_raw = sale_row.get('FOP 1 Amount ') or sale_row.get('FOP 1 Amount') or sale_row.get('Total fare ')
    sale_amt_cents = to_cents(sale_amt_raw) if sale_amt_raw is not None else None

    rows = []
    used_idx = set()

    # Helper to add rows with type
    def add(df: pd.DataFrame, tag: str):
        nonlocal rows, used_idx
        if df is None or df.empty:
            return
        for idx, r in df.iterrows():
            if idx in used_idx:
                continue
            r2 = r.copy()
            r2["ml_candidate_type"] = tag
            rows.append(r2)
            used_idx.add(idx)

    # 1. Direct PG reference matches
    if sale_pg_ref and pv_ref_col:
        direct = pv_df[pv_df[pv_ref_col].astype(str).str.strip().str.upper() ==
                       str(sale_pg_ref).strip().upper()]
        add(direct, "direct_pg_ref")

    # 2. Bridged PNR references
    if (not sale_pg_ref) and sale_pnr and pv_ref_col and PNR_TO_PGREF_MAP:
        bridged = PNR_TO_PGREF_MAP.get(str(sale_pnr).strip(), set())
        if bridged:
            bridged_df = pv_df[pv_df[pv_ref_col].isin(list(bridged))]
            add(bridged_df, "bridged_pg_ref")

    # If we don't know sale amount, skip amount-based sampling
    if sale_amt_cents is not None:
        # Precompute rel diff
        tmp = pv_df.copy()
        tmp["__pv_amt_cents"] = tmp[pv_amt_col].apply(lambda x: to_cents(x))
        tmp = tmp[tmp["__pv_amt_cents"].notna()]
        tmp["__abs_diff"] = (tmp["__pv_amt_cents"] - sale_amt_cents).abs()
        tmp["__rel_diff"] = tmp["__abs_diff"] / max(sale_amt_cents, 1)

        # 3. Near-amount outside tolerance but within near_rel_window
        near = tmp[
            (~(tmp["__abs_diff"] <= abs_tol_cents) & ~(tmp["__rel_diff"] <= rel_tol)) &
            (tmp["__rel_diff"] <= near_rel_window)
        ].sort_values("__rel_diff").head(10)
        add(near, "near_amount")

        # 4. Far-amount (very different)
        far = tmp[tmp["__rel_diff"] >= far_rel_min].sample(
            min(10, len(tmp[tmp["__rel_diff"] >= far_rel_min])),
            random_state=42
        ) if (tmp["__rel_diff"] >= far_rel_min).any() else tmp.head(0)
        add(far, "far_amount")

    # 5. Random fallback (ensures negatives even if narrow upstream)
    remaining = pv_df[~pv_df.index.isin(used_idx)]
    if not remaining.empty:
        rand = remaining.sample(min(max_random, len(remaining)), random_state=42)
        add(rand, "random_pool")

    if not rows:
        return pv_df.head(0)
    return pd.DataFrame(rows)
