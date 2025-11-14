from typing import Dict, Any, Optional
import pandas as pd
from rapidfuzz import fuzz
from pick_col import pick_column
from loaders import to_cents
from candidate import _extract_sale_amount_and_currency
from bridge_map import PNR_TO_PGREF_MAP

DEFAULT_CONFIG = {"abs_tolerance": 1.0, "rel_tolerance": 0.005}

def _safe_str(x):
    try:
        return "" if pd.isna(x) else str(x).strip()
    except Exception:
        return ""

def fuzzy_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    try:
        return fuzz.ratio(a, b) / 100.0
    except Exception:
        return 1.0 if a == b else 0.0

def compute_features_for_pair(
    sale_row: pd.Series,
    pv_row: pd.Series,
    sales_df: Optional[pd.DataFrame] = None,
    pv_df: Optional[pd.DataFrame] = None,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if config is None:
        config = DEFAULT_CONFIG

    # sale amount
    sale_amt_cents, sale_currency = _extract_sale_amount_and_currency(sale_row)
    # st.write("sale_amt_cents", sale_amt_cents)
    # PV amount col detection (use pick_column for robustness)
    pv_amount_col = pick_column(pd.DataFrame([pv_row]), [' Sale Amount ', 'Sale Amount', 'Sale amount'])
    pv_amt_cents = to_cents(pv_row[pv_amount_col]) if pv_amount_col and pv_amount_col in pv_row.index else None
    
    # numeric diffs
    amount_diff_abs = None
    amount_diff_rel = None
    if sale_amt_cents is not None and pv_amt_cents is not None:
        amount_diff_abs = abs(int(sale_amt_cents) - int(pv_amt_cents))
        denom = max(abs(int(sale_amt_cents)), 1)
        amount_diff_rel = amount_diff_abs / denom

    amount_within_abs_tol = False
    amount_within_rel_tol = False
    if sale_amt_cents is not None and pv_amt_cents is not None:
        amount_within_abs_tol = amount_diff_abs <= int(round(config['abs_tolerance'] * 100))
        amount_within_rel_tol = amount_diff_rel <= config['rel_tolerance']
    
    # dates / lag
    sale_date = sale_row.get('Date of issue ') or sale_row.get('Date of Issue') or sale_row.get('Date of issue')
    pv_date_col = None
    if pv_df is not None:
        pv_date_col = pick_column(pv_df, ['Date of Payment received', 'Date of payment received'])
    pv_date = pv_row.get(pv_date_col) if pv_date_col in pv_row.index else pv_row.get('Date of Payment received') or pv_row.get('Date of Issue')
    lag_days = None
    try:
        if sale_date is not None and pv_date is not None:
            sd = pd.to_datetime(sale_date, errors='coerce')
            pdv = pd.to_datetime(pv_date, errors='coerce')
            if pd.notna(sd) and pd.notna(pdv):
                lag_days = (pd.to_datetime(pdv) - pd.to_datetime(sd)).days
    except Exception:
        lag_days = None

    pnr_val = _safe_str(
    sale_row.get("PNR ") or sale_row.get("PNR") or ""
).strip()
    
    sale_pg_ref = PNR_TO_PGREF_MAP.get(str(pnr_val).strip())
    # st.write("sale_pg_ref",type(sale_pg_ref))
    if isinstance(sale_pg_ref, set):
      sale_pg_ref = next(iter(sale_pg_ref), "")  # take first element or "" if empty




    pv_pg_ref = _safe_str(pv_row.get('Payment Gateway  reference ') or pv_row.get('Payment Gateway reference') or "")
    
    same_pg_ref = 1 if sale_pg_ref and pv_pg_ref and sale_pg_ref.strip().upper() == pv_pg_ref.strip().upper() else 0

    sale_pnr = _safe_str(sale_row.get('PNR ') or sale_row.get('PNR'))
    bridged_pnr = 0
    try:
        if sale_pnr and PNR_TO_PGREF_MAP:
            bridged_refs = PNR_TO_PGREF_MAP.get(sale_pnr.strip())
            if bridged_refs and pv_pg_ref.strip() in bridged_refs:
                
                bridged_pnr = 1
                
    except Exception:
        bridged_pnr = 0

    sale_ticket = _safe_str(sale_row.get('Ticket number ') or sale_row.get('Ticket number'))
    ticket_ref_sim = fuzzy_ratio(sale_ticket, pv_pg_ref)

    sale_card = _safe_str(sale_row.get('Card Type') or sale_row.get('Card type') or sale_row.get('FOP 1 currency'))
    pv_card = _safe_str(pv_row.get( 'Card Type') or pv_row.get('Card type'))
    same_card = 1 if sale_card and pv_card and sale_card.strip().upper() == pv_card.strip().upper() else 0

    sale_currency_val = _safe_str(sale_row.get('FOP 1 currency') or sale_row.get( 'Currency of Total fare') or sale_row.get('FOP 1 currency '))
    pv_currency_col = None
    if pv_df is not None:
        pv_currency_col = pick_column(pv_df, [' Currency', 'Currency', ' Currency ', 'Currency of Total fare'])
    pv_currency_val = _safe_str(pv_row.get(pv_currency_col)) if pv_currency_col else _safe_str(pv_row.get('Currency'))
    currency_match = 1 if sale_currency_val and pv_currency_val and sale_currency_val.strip().upper() == pv_currency_val.strip().upper() else 0

    # group / pnr features
    ticket_count_in_pnr = 0
    pnr_total_amount_cents = None
    pnr_total_diff_abs = None
    if sales_df is not None and sale_pnr:
        try:
            pnr_rows = sales_df[sales_df['PNR '].astype(str).str.strip() == sale_pnr]
            ticket_count_in_pnr = len(pnr_rows)
            if not pnr_rows.empty:
                cents = []
                for _, r in pnr_rows.iterrows():
                    amt, _ = _extract_sale_amount_and_currency(r)
                    if amt is not None:
                        cents.append(int(amt))
                if cents:
                    pnr_total_amount_cents = int(sum(cents))
                    if pv_amt_cents is not None:
                        pnr_total_diff_abs = abs(pnr_total_amount_cents - int(pv_amt_cents))
        except Exception:
            ticket_count_in_pnr = 0

    fea = {
        "sale_amount_cents": int(sale_amt_cents) if sale_amt_cents is not None else None,
        "pv_amount_cents": int(pv_amt_cents) if pv_amt_cents is not None else None,
        "amount_diff_abs_cents": int(amount_diff_abs) if amount_diff_abs is not None else None,
        "amount_diff_rel": float(amount_diff_rel) if amount_diff_rel is not None else None,
        "amount_within_abs_tol": int(amount_within_abs_tol),
        "amount_within_rel_tol": int(amount_within_rel_tol),
        "lag_days": int(lag_days) if lag_days is not None else None,
        "same_pg_ref": same_pg_ref,
        "bridged_pnr": bridged_pnr,
        "ticket_ref_sim": float(ticket_ref_sim),
        "same_card": same_card,
        "currency_match": currency_match,
        "ticket_count_in_pnr": int(ticket_count_in_pnr),
        "pnr_total_amount_cents": int(pnr_total_amount_cents) if pnr_total_amount_cents is not None else None,
        "pnr_total_diff_abs": int(pnr_total_diff_abs) if pnr_total_diff_abs is not None else None,
    }
    return fea

def compute_features_for_pairs(
    sale_row: pd.Series,
    candidates_df: pd.DataFrame,
    sales_df: Optional[pd.DataFrame],
    pv_df: Optional[pd.DataFrame],
    config: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    rows = []
    idxs = []
    for pv_idx, pv_row in candidates_df.iterrows():
        f = compute_features_for_pair(sale_row, pv_row, sales_df=sales_df, pv_df=pv_df, config=config)
        rows.append(f)
        idxs.append(pv_idx)
    if not rows:
        return pd.DataFrame(columns=[])
    feat_df = pd.DataFrame(rows, index=idxs)
    return feat_df