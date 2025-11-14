from typing import Dict, Set
import pandas as pd
from pick_col import pick_column
import streamlit as st
# Shared mutable mapping (module-level singleton)
PNR_TO_PGREF_MAP: Dict[str, Set[str]] = {}

def rebuild_pnr_pgref_map(xpp_df: pd.DataFrame) -> Dict[str, Set[str]]:
    """
    Rebuild the global PNR -> set(Payment Gateway reference) map from XPP sheet.
    Returns the mapping for convenience.
    """
    PNR_TO_PGREF_MAP.clear()
    if xpp_df is None or xpp_df.empty:
        return PNR_TO_PGREF_MAP

  
    # Try multiple name variants without trailing spaces
    pnr_col = pick_column(xpp_df, ['PNR '])
    pgref_col = pick_column(xpp_df, ['Payment Gateway  reference ', "Payment Gateway reference"])
    txn_col=pick_column(xpp_df, ['Transaction type', 'Transaction Id'])
    if not pnr_col or not pgref_col or not txn_col:
        return PNR_TO_PGREF_MAP

    for _, row in xpp_df.iterrows():
        pnr_val = row.get(pnr_col)
        ref_val = row.get(pgref_col)
        txn_val=row.get(txn_col)
       
        if pd.notna(pnr_val) and pd.notna(ref_val) and str(txn_val).strip().lower()=='sale':
            key = str(pnr_val).strip()
            PNR_TO_PGREF_MAP.setdefault(key, set()).add(str(ref_val).strip())
    return PNR_TO_PGREF_MAP



    