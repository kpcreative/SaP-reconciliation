from typing import Dict, Any, Optional
import pandas as pd
from pick_col import pick_column
from loaders import to_cents
from ml.features import _safe_str
from bridge_map import PNR_TO_PGREF_MAP
import streamlit as st
def compute_pnr_features(pnr: str,
                         sales_df: pd.DataFrame,
                         pv_row: pd.Series,
                         pv_df: Optional[pd.DataFrame] = None,
                         config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if config is None:
        config = {"abs_tolerance": 1.0, "rel_tolerance": 0.02}

    pnr_sales = sales_df[sales_df['PNR '].astype(str).str.strip() == str(pnr).strip()]
    # st.write("pnr_sales", pnr_sales)
    ticket_count = len(pnr_sales)
    pnr_sale_amt_cents = None
    if ticket_count > 0:
        cents = []
        for _, r in pnr_sales.iterrows():
            from candidate import _extract_sale_amount_and_currency
            amt, _ = _extract_sale_amount_and_currency(r)
            if amt is not None:
                cents.append(int(amt))
        if cents:
            pnr_sale_amt_cents = int(sum(cents))
            # st.write("pnr_sale_amt_cents", pnr_sale_amt_cents)

    pv_amt_col = pick_column(pd.DataFrame([pv_row]), [' Sale Amount ', 'Sale Amount', 'Sale amount'])
    pv_amt_cents = to_cents(pv_row[pv_amt_col]) if pv_amt_col and pv_amt_col in pv_row.index else None

    pnr_vs_pv_abs = None
    pnr_vs_pv_rel = None
    if pnr_sale_amt_cents is not None and pv_amt_cents is not None:
        pnr_vs_pv_abs = abs(int(pnr_sale_amt_cents) - int(pv_amt_cents))
        # st.write("pnr_vs_pv_abs", pnr_vs_pv_abs)
        denom = max(abs(int(pnr_sale_amt_cents)), 1)
        # st.write("denom", denom)
        pnr_vs_pv_rel = pnr_vs_pv_abs / denom
        # st.write("pnr_vs_pv_rel", pnr_vs_pv_rel)

    # date range
    sale_dates = []
    for _, r in pnr_sales.iterrows():
        d = r.get('Date of issue ') or r.get('Date of Issue')
        if pd.notna(d):
            try:
                sale_dates.append(pd.to_datetime(d))
            except Exception:
                pass
    pnr_min_date = min(sale_dates).date() if sale_dates else None
    pnr_max_date = max(sale_dates).date() if sale_dates else None
    # st.write(pv_df)
    # st.write("pv_row", pv_row  )
    pv_date_col = None
    if pv_df is not None:
        pv_date_col = pick_column(pv_df, ['Date of Payment received', 'Date of payment received'])
    pv_date = pv_row.get(pv_date_col) if pv_date_col in pv_row.index else pv_row.get('Date of Payment received') if 'Date of Payment received' in pv_row.index else None

    lag_to_min = None
    lag_to_max = None
    if pv_date and pnr_min_date:
        try:
            lag_to_min = (pd.to_datetime(pv_date).date() - pnr_min_date).days
            lag_to_max = (pd.to_datetime(pv_date).date() - pnr_max_date).days
        except Exception:
            lag_to_min = None

    pv_ref = _safe_str(pv_row.get('Payment Gateway  reference ') or pv_row.get('Payment Gateway reference') or "")
    bridged = 1 if pnr and PNR_TO_PGREF_MAP and pv_ref and pv_ref in PNR_TO_PGREF_MAP.get(str(pnr).strip(), set()) else 0

    pv_currency = _safe_str(pv_row.get(' Currency') or pv_row.get('Currency') or pv_row.get(' Currency '))
    sale_currency = None
    if ticket_count > 0:
        sale_currency = _safe_str(pnr_sales.iloc[0].get('FOP 1 currency') or pnr_sales.iloc[0].get('Currency of Total fare'))
    currency_match = 1 if sale_currency and pv_currency and sale_currency.strip().upper() == pv_currency.strip().upper() else 0

    features = {
        "ticket_count_in_pnr": int(ticket_count),
        "pnr_sale_amount_cents": int(pnr_sale_amt_cents) if pnr_sale_amt_cents is not None else None,
        "pv_amount_cents": int(pv_amt_cents) if pv_amt_cents is not None else None,
        "pnr_vs_pv_abs": int(pnr_vs_pv_abs) if pnr_vs_pv_abs is not None else None,
        "pnr_vs_pv_rel": float(pnr_vs_pv_rel) if pnr_vs_pv_rel is not None else None,
        "lag_to_min": int(lag_to_min) if lag_to_min is not None else None,
        "lag_to_max": int(lag_to_max) if lag_to_max is not None else None,
        "bridged_pnr": int(bridged),
        "currency_match": int(currency_match),
    }
    return features