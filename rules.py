############################################################
# rules section
############################################################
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

# from rules import (_base_result, rule_chargeback, rule_exact_gross, rule_exact_net,
#                    rule_fee_adjusted, rule_aggregated_partials, rule_duplicate_payments,
#                    rule_net_settlement, rule_over_under_payment, rule_multiple_matches, rule_currency_mismatch)
from safe_date_parse import safe_date_parse
from pick_col import pick_column
from normalize import normalize_name  
from loaders import load_data, apply_date_filter,to_cents, within_tolerance
from candidate import build_pv_candidates_for_sale,_extract_sale_amount_and_currency

RuleResult = Dict[str, Any]


def _base_result(status: str, reason: str, matched: List[int] | None = None,
                 matched_amount_cents: Optional[int] = None, meta: Optional[Dict[str, Any]] = None) -> RuleResult:
    return {
        "status": status,
        "reason": reason,
        "matched_pg_ids": matched or [],
        "matched_amount_cents": matched_amount_cents,
        "meta": meta or {}
    }

# ```python
# // filepath: [rules.py](http://_vscodecontentref_/0)
# --- PATCH: replace existing rule_chargeback with this version ---
def rule_chargeback(
    sale_row: pd.Series,
    candidates: pd.DataFrame,
    config: Dict[str, Any],
    full_pv: Optional[pd.DataFrame] = None
) -> RuleResult | None:
    """
    Detect chargeback for a sale.
    Enhancement: when chargeback amount matches, include BOTH the original payment PV row
    (matched_cand) AND the chargeback PV row(s) in matched_pg_ids.
    """
    if candidates is None or candidates.empty:
        return None

    sale_amount_cents, _ = _extract_sale_amount_and_currency(sale_row)
    if sale_amount_cents is None:
        return None

    # Pick columns (tolerant to stray spaces)
    sale_amt_col = pick_column(candidates, ['Sale Amount', ' Sale Amount ', 'Sale amount'])
    if not sale_amt_col:
        return None

    # Original payment row (positive) matching sale amount
    try:
        matched_cand = candidates.loc[
            (pd.to_numeric(candidates[sale_amt_col], errors="coerce") * 100).round().astype("Int64") == sale_amount_cents
        ].iloc[:1]
    except Exception:
        return None

    if matched_cand.empty:
        return None

    if full_pv is None or full_pv.empty:
        return None

    cb_col = pick_column(full_pv, ['CB Indicator', 'CB indicator'])
    if not cb_col:
        return None

    pg_ref_col = pick_column(candidates, ['Payment Gateway  reference ', 'Payment Gateway  reference', 'Payment Gateway reference'])
    if not pg_ref_col:
        return None

    cb_flags = {"Y", "YES", "1"}
    chargebacks = full_pv[
        full_pv[cb_col].astype(str).str.strip().str.upper().isin(cb_flags)
    ]
    if chargebacks.empty:
        return None

    ref_values = matched_cand[pg_ref_col].astype(str).str.strip().unique().tolist()
    sale_amt_variants_col = pick_column(chargebacks, ['Sale Amount', ' Sale Amount ', 'Sale amount'])
    if not sale_amt_variants_col:
        return None

    # Chargeback rows whose absolute amount equals original (in cents)
    chargebacks['_tmp_amt_cents_'] = (
        pd.to_numeric(chargebacks[sale_amt_variants_col], errors="coerce").abs() * 100
    ).round().astype("Int64")

    cb_for_this_sale = chargebacks[
        (chargebacks[pg_ref_col].astype(str).str.strip().isin(ref_values)) &
        (chargebacks['_tmp_amt_cents_'] == sale_amount_cents)
    ]

    if not cb_for_this_sale.empty:
        matched_ids = cb_for_this_sale.index.tolist() + matched_cand.index.tolist()
        return _base_result(
            "Chargeback",
            "Chargeback detected",
            matched=matched_ids,
            matched_amount_cents=sale_amount_cents,
            meta={
                "chargeback_rows": cb_for_this_sale.index.tolist(),
                "original_payment_row": matched_cand.index.tolist()
            }
        )

    # Pending: chargeback exists for PG ref but amount mismatch
    cb_pending = chargebacks[
        (chargebacks[pg_ref_col].astype(str).str.strip().isin(ref_values)) &
        (chargebacks['_tmp_amt_cents_'] != sale_amount_cents)
    ]
    if not cb_pending.empty:
        return _base_result(
            "Chargeback_Pending",
            "Chargeback pending (amount mismatch)",
            matched=cb_pending.index.tolist(),  # keep only CB rows here
            matched_amount_cents=sale_amount_cents,
            meta={
                "chargeback_rows": cb_pending.index.tolist(),
                "original_payment_row": matched_cand.index.tolist(),
                "expected_amount_cents": sale_amount_cents
            }
        )

    return None


def rule_exact_gross(sale_row: pd.Series, candidates: pd.DataFrame, config: Dict[str, Any], full_pv=None) -> RuleResult | None:
    if candidates.empty:
        
        return _base_result("Unmatched_Sale", "No candidate rows available", matched=[], matched_amount_cents=None)

    sale_amount_cents, _ = _extract_sale_amount_and_currency(sale_row)
    if sale_amount_cents is None:
        return None

    pv_amount_col = pick_column(candidates, [' Sale Amount ', "Sale amount"])
    date_col = pick_column(candidates, ['Date of Payment received'])
    if not pv_amount_col:
        return None

    sale_date = pd.to_datetime(sale_row.get('Date of issue '), errors="coerce")




    first_idx = candidates.index[0]
    first_row = candidates.iloc[0]
    
    amt_cents = to_cents(first_row[pv_amount_col])
    if within_tolerance(amt_cents, sale_amount_cents, config["abs_tolerance"], config["rel_tolerance"]):
   
        lag_reason = ""
        if date_col and sale_date is not pd.NaT:
            pay_date = pd.to_datetime(first_row[date_col], errors="coerce")
            if pay_date is not pd.NaT:
                lag_days = (pay_date - sale_date).days
                if 1 <= abs(lag_days) <= 7:
                    lag_reason = f"; settlement_lag={lag_days}d"
        # st.write(first_row["pv_row_id"])
        return _base_result(
            "Exact_Gross",
            f"Exact gross amount match{lag_reason}",
            matched=[int(first_row["pv_row_id"])],   # only the first candidate index
           
            matched_amount_cents=amt_cents,
            meta={"lags": {first_idx: lag_days} if date_col else {}}
        )
    else:
        # if first candidate does not match → treat as unmatched
        # st.write(first_row["pv_row_id"])
        # return _base_result(
        #     "Unmatched_Sale",
        #     "Amount did not match",
        #     matched=[int(first_row["pv_row_id"])],
        #     matched_amount_cents=amt_cents
        # )
        None






def rule_unmatched_sales(sale_row: pd.Series, candidates: pd.DataFrame, config: Dict[str, Any], full_pv=None) -> RuleResult:
    return _base_result("Unmatched_Sale", "No PV candidates matched")
