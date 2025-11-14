from __future__ import annotations

import argparse
import itertools
import math
import sys
import json
from dataclasses import dataclass
from turtle import st
from typing import List, Dict, Any, Optional, Tuple, Set
import pandas as pd
from datetime import datetime, timedelta
import streamlit as st

from safe_date_parse import safe_date_parse
from pick_col import pick_column
# from normalize import normalize_name  
from loaders import to_cents
from bridge_map import PNR_TO_PGREF_MAP 
# from candidate import build_pv_candidates_for_sale,_extract_sale_amount_and_currency
############################################################
# candidates section
############################################################


def _extract_sale_amount_and_currency(row: pd.Series) -> Tuple[Optional[int], Optional[str]]:
    amount_cols = [ 'FOP 1 Amount ', "FOP 1 amount"]
    currency_cols = [ 'FOP 1 currency', "FOP 1 Currency"]
    amount_col = None
    for c in amount_cols:
        if c in row.index and pd.notna(row[c]):
            amount_col = c
            break
    currency_col = None
    for c in currency_cols:
        if c in row.index and pd.notna(row[c]):
            currency_col = c
            break
    amount_cents = to_cents(row[amount_col]) if amount_col else None
    currency = str(row[currency_col]).strip() if currency_col and pd.notna(row[currency_col]) else None
    return amount_cents, currency


def build_pv_candidates_for_sale(sale_row: pd.Series, pv_df: pd.DataFrame, date_window_days: int,
                                 amount_tolerance_cents: int) -> pd.DataFrame:

    # Prepare needed columns
    pv = pv_df.copy()
    pv_ref_col = pick_column(pv, ['Payment Gateway  reference ', "Payment Gateway reference"])
    pv_approval_col = pick_column(pv, ['Approval Code ', "Approval code"])
    # pv_pnr_col = pick_column(pv, ["PNR"])  # PV may not contain PNR in real life; sample might not have.
    pv_card_col = pick_column(pv, ['Card Type', "Card type"])
    pv_amount_col = pick_column(pv, [' Sale Amount ', "Sale amount"])
    pv_date_col = pick_column(pv, [ 'Date of Payment received', "Date of payment received"])

    sale_pnr = sale_row.get('PNR ')
    sale_pg_ref = sale_row.get('Payment Gateway  reference ')  # XPP sheet may have
    sale_ticket = sale_row.get('Ticket number ')
    sale_original_doc = sale_row.get('Original Document Number')
    sale_card_type = sale_row.get('Card Type')
    fop1_approval = sale_row.get('FOP 1 Approval Code ')
    fop2_approval = sale_row.get('FOP 2 Approval Code ')

    sale_date = sale_row.get('Date of issue ')
    # sale_date = pd.to_datetime(sale_date, errors="coerce")
    amount_cents, _ = _extract_sale_amount_and_currency(sale_row)

    candidates = pd.DataFrame(columns=pv.columns)
    attempted_keys = []

 
    # st.write("PNR_TO_PGREF_MAP keys:", PNR_TO_PGREF_MAP.get(str(sale_pnr).strip()))
    if pd.notna(sale_pg_ref) and pv_ref_col:
        # subset ban jata hai jiska jiska payment gateway same hga uska 
        subset = pv[pv[pv_ref_col] == sale_pg_ref]
        # i.e payment gateway reference hua 
        attempted_keys.append("pg_reference") 
        if not subset.empty:
            return subset.assign(_attempted_keys=[",".join(attempted_keys)] * len(subset))

    # 2) Bridged PG reference(s) via PNR (for HOT rows which lack PG reference but share PNR with XPP)
    #    We look up the PNR in the global PNR_TO_PGREF_MAP constructed earlier from XPP sheet.
    if (pd.isna(sale_pg_ref)) and sale_pnr and pv_ref_col and PNR_TO_PGREF_MAP:
        # print("Sale PNR:", repr(sale_pnr))
        bridged_refs = PNR_TO_PGREF_MAP.get(str(sale_pnr).strip())
    

        if bridged_refs:
            subset = pv[pv[pv_ref_col].isin(list(bridged_refs))]
            
            attempted_keys.append("bridged_pnr_pgref")
            if not subset.empty:
                # subset = date_filter(subset)
                if not subset.empty:
                    return subset.assign(_attempted_keys=[",".join(attempted_keys)] * len(subset))


    empty_df = pd.DataFrame(columns=pv.columns)
    # Preserve attempted key info (may be blank) for audit consistency.
    if attempted_keys:
        empty_df["_attempted_keys"] = []  # no rows, just column placeholder
    return empty_df
