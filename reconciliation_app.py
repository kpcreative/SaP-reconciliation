"""Reconciliation Engine for HOT/XPP vs Payment Gateway (PV) data.

Implements prioritized reconciliation rules with tolerance handling and
audit logging. Supports reading a real .xlsb file (3 sheets) or running
against an embedded synthetic sample dataset that exercises each rule.

Run sample (dry-run verbose):
    python reconciliation_app.py --dry-run

Run real file:
    python reconciliation_app.py --file path/to/file.xlsb --start-date 2025-08-01 --end-date 2025-09-01

Dependencies (install if using real .xlsb):
    pip install pandas pyxlsb openpyxl

All monetary comparisons are performed in integer minor units (cents/paise)
to avoid floating point rounding issues.
"""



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
from collections import defaultdict
from rules import (RuleResult, _base_result, rule_chargeback, rule_exact_gross, rule_unmatched_sales)
from safe_date_parse import safe_date_parse
from pick_col import pick_column
from normalize import normalize_name  
from loaders import load_data, apply_date_filter,to_cents, within_tolerance
from candidate import build_pv_candidates_for_sale,_extract_sale_amount_and_currency
from bridge_map import rebuild_pnr_pgref_map, PNR_TO_PGREF_MAP
############################################################
# engine section
############################################################


def _prepare_sales_df(hot_df: pd.DataFrame, xpp_df: pd.DataFrame) -> pd.DataFrame:
    """Unify HOT and XPP into a single sales DataFrame. Keep track of origin."""
    hot = hot_df.copy()
    xpp = xpp_df.copy()
    hot["_source"] = "HOT"
    xpp["_source"] = "XPP"
    sales = pd.concat([hot, xpp], ignore_index=True, sort=False)

    if sales.empty:
      return sales  
    if 'Ticket number ' in sales.columns:
      sales = sales.dropna(subset=['Ticket number '])            # remove NaN
      
    sales = sales[sales['Ticket number '].astype(str).str.strip() != ""]  # remove empty strings
    date_col = pick_column(sales, ['Date of issue ', "Date of Issue"])
    if date_col:
        sales['Date of issue '] = safe_date_parse(sales[date_col])
    # Ensure FOP 1 Amount fallback
    if "FOP 1 Amount " not in sales.columns and 'Total fare ' in sales.columns:
        sales["FOP 1 Amount "] = sales["Total fare "]
    return sales


def reconcile_transactions(hot_df: pd.DataFrame, xpp_df: pd.DataFrame, pv_df: pd.DataFrame,
                           start_date: Optional[str], end_date: Optional[str], date_window_days: int = 7,
                           abs_tolerance: float = 1.0, rel_tolerance: float = 0.005, dry_run: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame,pd.DataFrame]:
    """Reconcile HOT & XPP sales vs PV payments.

    Returns (reconciliation_results_df, unmatched_pg_payments_df).
    """

    # Date filter
    hot_df, xpp_df, pv_df = apply_date_filter(hot_df, xpp_df, pv_df, start_date, end_date)

    # Prepare sales
    # debugg
    sales = _prepare_sales_df(hot_df, xpp_df)
    st.write("Sales Data Sample:")
    st.dataframe(sales, use_container_width=True)
    
    
    rebuild_pnr_pgref_map(xpp_df)
    
    

    pv_date_col = pick_column(pv_df, ['Date of Payment received'])
    if pv_date_col:
        pv_df[pv_date_col] = safe_date_parse(pv_df[pv_date_col])
    # Unique PV id
    pv_df = pv_df.reset_index(drop=False).rename(columns={"index": "pv_row_id"})
    # pv_df.set_index("pv_row_id", inplace=True)
    
    
    
    config = {
        "abs_tolerance": abs_tolerance,
        "rel_tolerance": rel_tolerance,
        "date_window_days": date_window_days,
    }

    consumed_pv_ids: Set[int] = set()
    chargeback_pv_ids: Set[int] = set()
    records = []
    pv_ref_col = pick_column(pv_df, ['Payment Gateway  reference '])
    pv_amount_col = pick_column(pv_df, [' Sale Amount '])
    cb_col = pick_column(pv_df, ['CB Indicator'])
       
    st.write("Payment Validation Data Sample:")
    st.dataframe(pv_df, use_container_width=True)
    seen=defaultdict(int)
    for sale_idx, sale_row in sales.iterrows():
        audit: Dict[str, Any] = {"attempted_rules": [], "candidate_strategy": None}

        candid = build_pv_candidates_for_sale(sale_row, pv_df.drop(index=list(consumed_pv_ids), errors="ignore"),
                                              date_window_days, int(abs_tolerance * 100))
        # st.write(candid)
        seen[sale_row['PNR ']]+=1
       
        if not candid.empty:
            audit["candidate_count"] = len(candid)
        else:
            audit["candidate_count"] = 0
        if not candid.empty:
            audit["candidate_strategy"] = candid.iloc[0].get("_attempted_keys")

       
        result: RuleResult | None = None
        rule_funcs = [
            ("Chargeback", rule_chargeback),
            ("Exact_Gross", rule_exact_gross),
          
        ]
  
        for name, fn in rule_funcs:
            res = fn(sale_row, candid, config, full_pv=pv_df)
            
            
            if res:
                audit["attempted_rules"].append(name)
                result = res
               
                break
            else:
                audit["attempted_rules"].append(name)
           
     
                # ---- existing rule loop ended ----
        if result is None:
            # NEW: try ML suggestion BEFORE marking as final Unmatched
            try:
                
                from ml.inference import load_model, ml_suggest_for_sale
                model_wrapper = load_model()  
            except Exception:
                model_wrapper = None

            if model_wrapper is not None:
                
                ml_sugg = ml_suggest_for_sale(sale_row, candid, model_wrapper, sales, pv_df, config)
                if ml_sugg and ml_sugg.get("confidence", 0) >= 0.95:
                   
                    matched_pv_indices = ml_sugg["pv_indices"]
                    result = _base_result(
                        "Matched ✅",
                        f"ML auto-matched with conf={ml_sugg['confidence']:.3f}",
                        matched=matched_pv_indices,
                        matched_amount_cents=ml_sugg["features"].get("pv_amount_cents") if ml_sugg.get("features") else None,
                        meta={"ml": True, "ml_confidence": ml_sugg["confidence"]}
                    )
                elif ml_sugg and ml_sugg.get("confidence", 0) >= 0.75:
                    # suggested
                    matched_pv_indices = ml_sugg["pv_indices"]
                    result = _base_result(
                        "ML_Suggested",
                        f"ML suggested match conf={ml_sugg['confidence']:.3f}",
                        matched=matched_pv_indices,
                        matched_amount_cents=ml_sugg["features"].get("pv_amount_cents") if ml_sugg.get("features") else None,
                        meta={"ml": True, "ml_confidence": ml_sugg["confidence"]}
                    )
            
            if result is None:
                result = rule_unmatched_sales(sale_row, candid, config)
                audit["attempted_rules"].append("Unmatched_Sale")
        
        status = result["status"]
        matched_ids = result.get("matched_pg_ids", [])


       
        if status in {"Exact_Gross", "Exact_Net", "Fee_Adjusted", "Aggregated_Partials", "Duplicate_Payments", "Net_Settlement", "Overpaid", "Underpaid","Multiple_Matches"} :
           
            
            idx = seen[sale_row['PNR ']] - 1
         
            if 0 <= idx < len(matched_ids):
             consumed_pv_ids.add(matched_ids[idx])
           
            else:
               consumed_pv_ids.add(matched_ids[0])
        if status=="Unmatched_Sale" and len(matched_ids)>0:
            consumed_pv_ids.add(matched_ids[0])
            # consumed_pv_ids.add(matched_ids[seen[sale_row['PNR ']]-1])
        if status == "Chargeback" or status == "Chargeback_Pending":
            chargeback_pv_ids.update(matched_ids)
       
        settlement_lag_days = None
        if status in {"Exact_Gross", "Exact_Net", "Fee_Adjusted", "Net_Settlement","Multiple_Matches"}:
            sale_date = sale_row.get('Date of issue ')
            if not isinstance(sale_date, pd.Timestamp):
                sale_date = pd.to_datetime(sale_date, errors="coerce")
            pay_date = None
            if matched_ids and pv_date_col and matched_ids[0] in pv_df.index:
                pay_date = pv_df.loc[matched_ids[0], pv_date_col]
            if isinstance(sale_date, pd.Timestamp) and isinstance(pay_date, pd.Timestamp):
                settlement_lag_days = (pay_date-sale_date).days
                # st.write("settlement_lag_days:", settlement_lag_days)
                

        reason = result.get("reason", "")
        Corresponding_PG=PNR_TO_PGREF_MAP.get(str(sale_row['PNR ']).strip())
        # st.write("Corresponding_PG:", Corresponding_PG)
        if pd.notna(Corresponding_PG):
   
          if isinstance(Corresponding_PG, set):
             Corresponding_PG = list(Corresponding_PG)[0]

          Corresponding_PG_str = str(Corresponding_PG).strip().upper()
          pv_series = pv_df[pv_ref_col].astype(str).str.strip().str.upper()
          pv_ids_for_pg = pv_df[pv_series == Corresponding_PG_str].index.tolist()
        #   st.write("pv_ids_for_pg:", pv_ids_for_pg)
        else:
          pv_ids_for_pg = []
      
        if seen[sale_row['PNR ']]>=1 and status=="Multiple_Matches":
            reason = reason + f"; This PNR corresponding to Payment Gateway index {pv_ids_for_pg[seen[sale_row['PNR ']]-1]} "
            # st.write("reason:", reason)
        # if settlement_lag_days is not None and "settlement_lag" not in reason:
        #     reason = reason + f"; settlement_lag={settlement_lag_days}d"
        elif status!="Multiple_Matches":
            if len(pv_ids_for_pg)>=1:
            #    reason = reason + f";This PNR corresponding to Payment Gateway index {pv_ids_for_pg[seen[sale_row['PNR ']]-1]} "
                idx = seen[sale_row['PNR ']] - 1
                if 0 <= idx < len(pv_ids_for_pg):
                    reason = reason + f";This PNR corresponding to Payment Gateway index {pv_ids_for_pg[idx]} "
                else:
                  reason = reason + ";No corresponding Payment Gateway index found"

        # Prepare output record
        amount_cents, currency = _extract_sale_amount_and_currency(sale_row)
        matched_refs = []
        matched_amount_display = None
        
        # st.write(matched_ids)
        if matched_ids and pv_ref_col:
            matched_refs = pv_df.loc[matched_ids, pv_ref_col].astype(str).tolist()
            # st.write("matched_refs:", matched_refs )
        if result.get("matched_amount_cents") is not None:
            matched_amount_display = result["matched_amount_cents"] / 100.0
            if status=="Multiple_Matches":
                # For multiple matches, show sum of matched amounts
                idx=seen[sale_row['PNR ']] - 1
                if 0 <= idx < len(matched_ids):
                    if pv_amount_col:
                    #   matched_amount_display += pv_df.loc[matched_ids[idx], pv_amount_col].apply(to_cents).sum() / 100.0
                       value = pv_df.loc[matched_ids[idx], pv_amount_col]
                       if isinstance(value,pd.Series):
                          matched_amount_display = value.apply(to_cents).sum() / 100.0
                       else:
                          matched_amount_display = to_cents(value) / 100.0
                    
                # if pv_amount_col:
                #     matched_amount_display = pv_df.loc[matched_ids, pv_amount_col].apply(to_cents).sum() / 100.0
                    # st.write("matched_amount_display for multiple matches:", matched_amount_display)
        elif matched_ids and pv_amount_col:
            # Fallback show sum of PV sale amounts
            matched_amount_display = pv_df.loc[matched_ids, pv_amount_col].sum()
            st.write("matched_amount_display fallback:", matched_amount_display)

        match_text = status
        if status in {"Exact_Gross", "Exact_Net", "Fee_Adjusted", "Net_Settlement", "Multiple_Matches"}:
            match_text = "Matched ✅"
        elif status == "Unmatched_Sale":
          match_text = "Unmatched ❌"
        record = {
            "sale row_index": sale_idx,
            "Ticket number": sale_row.get('Ticket number ', ""),
            "PNR": sale_row.get('PNR ', ""),
            "Original Document Number": sale_row.get('Original Document Number ', ""),
            "FOP 1 Amount": sale_row.get( 'FOP 1 Amount ', sale_row.get('Total fare ')),
            "FOP 1 currency": sale_row.get('FOP 1 currency', sale_row.get('Currency of Total fare')),
            "Date of issue": sale_row.get('Date of issue '),
            "Date of Payment received": pv_df.loc[matched_ids[0], pv_date_col] if matched_ids and pv_date_col and matched_ids[0] in pv_df.index else None,
            "reconciliation_status": match_text,
            "reason": reason,
            "matched_pg_references": matched_refs,
            "matched_pg_amount_total_for_this_PNR": matched_amount_display,
            "match_key_type": audit.get("candidate_strategy"),
            "settlement_lag_days": settlement_lag_days,
            # "meta": json.dumps(audit if dry_run else {})
        }
        if settlement_lag_days is not None and settlement_lag_days > date_window_days:
          record["reason"] = f"Settlement delay greater than {date_window_days} days Please check "
        records.append(record)
        if dry_run:
            print(f"[DEBUG] Sale row {sale_idx} status={status} reason={reason} candidates={len(candid)} consumed_pv={len(consumed_pv_ids)}")

    reconciliation_results = pd.DataFrame(records)

    
 # ================= LEFTOVER PV (NOT LINKED TO ANY SALE) =================
    pv_ref_col_effective = pick_column(pv_df, ['Payment Gateway  reference ', 'Payment Gateway  reference', 'Payment Gateway reference'])
    pv_amt_col_effective = pick_column(pv_df, [ ' Sale Amount ', 'Sale Amount'])
    pv_curr_col_effective = pick_column(pv_df, [' Currency', 'Currency', ' Currency '])
    pv_date_col_effective = pick_column(pv_df, ['Date of Payment received'])
    pv_cb_col_effective = pick_column(pv_df, ['CB Indicator'])
    pv_gateway_col = pick_column(pv_df, ['Payment Gateway '])

    used_pv_ids = set(consumed_pv_ids) | set(chargeback_pv_ids)
    leftover_mask = ~pv_df.index.isin(used_pv_ids)
    leftover_pv = pv_df.loc[leftover_mask].copy()

    pv_unmatched_rows = []
    if not leftover_pv.empty:
        for pv_id, row in leftover_pv.iterrows():
            pg_ref_val = str(row.get(pv_ref_col_effective, "")).strip() if pv_ref_col_effective else ""
            amt_val = row.get(pv_amt_col_effective)
            cb_flag_raw = row.get(pv_cb_col_effective) if pv_cb_col_effective else ""
            cb_flag_norm = str(cb_flag_raw).strip().upper()

            is_chargeback_like = False
            try:
                amt_num = float(amt_val) if amt_val not in (None, "") else None
                if amt_num is not None and amt_num < 0:
                    is_chargeback_like = True
            except Exception:
                amt_num = None
            if cb_flag_norm in {"Y", "YES", "1"}:
                is_chargeback_like = True

            if is_chargeback_like:
                status = "Unmatched ❌ (Chargeback No Sale)"
                reason = "Chargeback / negative PV entry not linked to any sale"
            else:
                status = "Unmatched ❌ (Extra Payment)"
                reason = "PV payment not linked to any sale"

            pv_unmatched_rows.append({
                "source_type": "PV",
                "pv_row_id": pv_id,
                "row_index": None,
                "Ticket number": None,
                "PNR": None,
                "Payment Gateway reference": pg_ref_val,
                "Payment Gateway": row.get(pv_gateway_col),
                "Date of Payment received": row.get(pv_date_col_effective),
                "Sale Amount": amt_val,
                "Currency": row.get(pv_curr_col_effective),
                "CB Indicator": row.get(pv_cb_col_effective),
                "reconciliation_status": status,
                "reason": reason
            })

    pv_unmatched_df = pd.DataFrame(pv_unmatched_rows)

    # ================= SALES UNMATCHED (Unmatched ❌ / Chargeback_Pending) =================
    if 'reconciliation_status' not in reconciliation_results.columns:
      reconciliation_results['reconciliation_status'] = None
    
    sales_unmatched_mask = reconciliation_results['reconciliation_status'].isin(["Unmatched ❌", "Chargeback_Pending"])
    sales_unmatched_df = reconciliation_results.loc[sales_unmatched_mask].copy()


    
    if not sales_unmatched_df.empty:
            # Helper functions to pick first existing column value
            def _first_val(row, cols):
                for c in cols:
                    if c in row and pd.notna(row[c]):
                        v = row[c]
                        if isinstance(v, str) and v.strip() == "":
                            continue
                        return v
                return None
    
            # Column candidate lists
            pg_ref_candidates = [
                'Payment Gateway  reference ', "Payment Gateway  reference",
                "Payment Gateway reference", "Payment Gateway reference "
            ]
            pg_gateway_candidates = [
                "Payment Gateway ", "Payment Gateway"
            ]
            sale_amount_candidates = [
                "FOP 1 Amount ", "FOP 1 Amount", "Total fare ", "Total fare"
            ]
            currency_candidates = [
                'FOP 1 currency', "Currency of Total fare", "FOP 1 currency ",
                "Currency"
            ]
            sale_date_candidates = [
               'Date of issue ', "Date of issue", "Date of Issue"
            ]
    
            enriched_rows = []
            for _, r in sales_unmatched_df.iterrows():
                pg_ref = _first_val(r, pg_ref_candidates)
    
                # If sales row has no explicit PG ref, try bridge map via its PNR
                if (pg_ref is None or str(pg_ref).strip() == "") and "PNR " in r:
                    bridged = PNR_TO_PGREF_MAP.get(str(r["PNR "]).strip())
                    if bridged:
                        # join all possible refs (comma-separated) for transparency
                        pg_ref = ",".join(sorted(bridged))
    
                pg_gateway = _first_val(r, pg_gateway_candidates)
                sale_amt = _first_val(r, sale_amount_candidates)
                currency_val = _first_val(r, currency_candidates)
                sale_dt = _first_val(r, sale_date_candidates)
    
                enriched_rows.append({
                    "source_type": "SALE",
                    "pv_row_id": None,
                    "sale row_index": r.get("row_index"),
                    "Ticket number": r.get("Ticket number ") or r.get("Ticket number"),
                    "PNR": r.get("PNR ") or r.get("PNR"),
                    "Payment Gateway reference": pg_ref,
                    "Payment Gateway": pg_gateway,
                    "Date of Payment received": sale_dt,   # keep sale date here (no PV date)
                    "Sale Amount": sale_amt,
                    "Currency": currency_val,
                    "CB Indicator": None,
                    "reconciliation_status": r.get("reconciliation_status"),
                    "reason": r.get("reason")
                })
    
            sales_unmatched_df = pd.DataFrame(enriched_rows)
    
        # (rest of code continues unchanged below)
    # Ensure PV unmatched has the same column order
    common_cols = [
        "source_type", "pv_row_id", "sale row_index", "Ticket number", "PNR",
        "Payment Gateway reference", "Payment Gateway", "Date of Payment received",
        "Sale Amount", "Currency", "CB Indicator", "reconciliation_status", "reason"
    ]
    if not pv_unmatched_df.empty:
        pv_unmatched_df = pv_unmatched_df.reindex(columns=common_cols)

    # Combine
    unmatched_combined = pd.concat([sales_unmatched_df.reindex(columns=common_cols, fill_value=None),
                                    pv_unmatched_df], ignore_index=True)

    # Final return
    if reconciliation_results.empty and unmatched_combined.empty and sales.empty:
        return None, None , None

    return reconciliation_results, unmatched_combined, sales

    
    # return None,None
 

############################################################
# sample data section
############################################################


def build_sample_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct synthetic datasets covering required scenarios."""
    # HOT sheet sample rows
    hot_rows = [
        # Exact gross (no lag)
        {
            "Date of issue": "2025-09-01", "Date/Time stamp": "2025-09-01 10:00",
            "Transaction type": "SALE", "Ticket number": "T1001", "PNR": "PNR001",
            "Type of document": "TKT", "Currency of Total fare": "INR", "Total fare": 100.00,
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 100.00,
            "FOP 1 Approval Code": "APPR1"
        },
        # Aggregated partial (two PV 120 + 80)
        {
            "Date of issue": "2025-09-03", "Date/Time stamp": "2025-09-03 09:00",
            "Transaction type": "SALE", "Ticket number": "T2002", "PNR": "PNR002",
            "Type of document": "TKT", "Currency of Total fare": "INR", "Total fare": 200.00,
            "Card Type": "MC", "FOP 1 currency": "INR", "FOP 1 Amount": 200.00,
            "FOP 1 Approval Code": "APPR2"
        },
        # Fee adjusted (Net 490 + fee 10)
        {
            "Date of issue": "2025-09-05", "Date/Time stamp": "2025-09-05 12:00",
            "Transaction type": "SALE", "Ticket number": "T3003", "PNR": "PNR003",
            "Type of document": "TKT", "Currency of Total fare": "INR", "Total fare": 500.00,
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 500.00,
            "FOP 1 Approval Code": "APPR3"
        },
        # Currency mismatch (USD vs EUR PV)
        {
            "Date of issue": "2025-09-07", "Date/Time stamp": "2025-09-07 11:30",
            "Transaction type": "SALE", "Ticket number": "T4004", "PNR": "PNR004",
            "Type of document": "TKT", "Currency of Total fare": "USD", "Total fare": 100.00,
            "Card Type": "AMEX", "FOP 1 currency": "USD", "FOP 1 Amount": 100.00,
            "FOP 1 Approval Code": "APPR4"
        },
        # Chargeback
        {
            "Date of issue": "2025-09-08", "Date/Time stamp": "2025-09-08 14:00",
            "Transaction type": "SALE", "Ticket number": "T5005", "PNR": "PNR005",
            "Type of document": "TKT", "Currency of Total fare": "INR", "Total fare": 75.00,
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 75.00,
            "FOP 1 Approval Code": "APPR5"
        },
        # Unmatched sale (no PV)
        {
            "Date of issue": "2025-09-10", "Date/Time stamp": "2025-09-10 10:00",
            "Transaction type": "SALE", "Ticket number": "T6006", "PNR": "PNR006",
            "Type of document": "TKT", "Currency of Total fare": "INR", "Total fare": 999.00,
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 999.00,
            "FOP 1 Approval Code": "APPR6"
        },
    ]
    hot_df = pd.DataFrame(hot_rows)

    # XPP sheet sample rows (some scenarios)
    xpp_rows = [
        # Exact gross with 3-day lag
        {
            "Date of issue": "2025-09-02", "Date/Time stamp": "2025-09-02 10:00",
            "Transaction type": "SALE", "Merchant ID": "M1", "Payment Gateway  reference": "PGREF-LAG",
            "Payment Gateway": "GW1", "PNR": "PNR010", "Type of document": "TKT",
            "Currency of Total fare": "INR", "Total fare": 150.00, "Original Document Number": "OD010",
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 150.00, "FOP 1 Approval Code": "APPRLAG"
        },
        # Duplicate payments (two 25 + 25)
        {
            "Date of issue": "2025-09-04", "Date/Time stamp": "2025-09-04 11:00",
            "Transaction type": "SALE", "Merchant ID": "M1", "Payment Gateway  reference": "PGREF-DUP",
            "Payment Gateway": "GW1", "PNR": "PNR011", "Type of document": "TKT",
            "Currency of Total fare": "INR", "Total fare": 50.00, "Original Document Number": "OD011",
            "Card Type": "VISA", "FOP 1 currency": "INR", "FOP 1 Amount": 50.00, "FOP 1 Approval Code": "APPRDUP"
        },
        # Net only (PV net equals sale net, PV sale amount higher)
        {
            "Date of issue": "2025-09-06", "Date/Time stamp": "2025-09-06 09:00",
            "Transaction type": "SALE", "Merchant ID": "M2", "Payment Gateway  reference": "PGREF-NET",
            "Payment Gateway": "GW1", "PNR": "PNR012", "Type of document": "TKT",
            "Currency of Total fare": "INR", "Total fare": 300.00, "Original Document Number": "OD012",
            "Card Type": "MC", "FOP 1 currency": "INR", "FOP 1 Amount": 300.00, "FOP 1 Approval Code": "APPRNET"
        },
    ]
    xpp_df = pd.DataFrame(xpp_rows)

    # PV sheet sample rows
    pv_rows = [
        # Exact gross (T1001)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-EXACT", "Card Type": "VISA", "Approval Code": "APPR1",
         " Currency": "INR", "Sale Amount": 100.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 100.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-01", "Date of Payment received": "2025-09-01"},
        # Exact gross with 3-day lag for XPP row (150)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-LAG", "Card Type": "VISA", "Approval Code": "APPRLAG",
         " Currency": "INR", "Sale Amount": 150.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 150.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-02", "Date of Payment received": "2025-09-05"},
        # Aggregated partial 120
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-PART1", "Card Type": "MC", "Approval Code": "APPR2",
         " Currency": "INR", "Sale Amount": 120.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 120.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-03", "Date of Payment received": "2025-09-03"},
        # Aggregated partial 80
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-PART2", "Card Type": "MC", "Approval Code": "APPR2",
         " Currency": "INR", "Sale Amount": 80.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 80.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-03", "Date of Payment received": "2025-09-03"},
        # Fee adjusted (500 sale; net 490 fee 10)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-FEE", "Card Type": "VISA", "Approval Code": "APPR3",
         " Currency": "INR", "Sale Amount": 500.00, "MSF %": 0.02, "MSF Amount": 10.00, "Net Amount Payable": 490.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-05", "Date of Payment received": "2025-09-05"},
        # Duplicate payments 25 + 25 for sale 50
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-DUP-A", "Card Type": "VISA", "Approval Code": "APPRDUP",
         " Currency": "INR", "Sale Amount": 25.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 25.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-04", "Date of Payment received": "2025-09-04"},
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-DUP-B", "Card Type": "VISA", "Approval Code": "APPRDUP",
         " Currency": "INR", "Sale Amount": 25.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 25.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-04", "Date of Payment received": "2025-09-04"},
        # Net only match (sale 300, pv sale 310 net 300)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-NET", "Card Type": "MC", "Approval Code": "APPRNET",
         " Currency": "INR", "Sale Amount": 310.00, "MSF %": 0.032258, "MSF Amount": 10.00, "Net Amount Payable": 300.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-06", "Date of Payment received": "2025-09-06"},
        # Currency mismatch (EUR for sale USD)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-CURR", "Card Type": "AMEX", "Approval Code": "APPR4",
         " Currency": "EUR", "Sale Amount": 100.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 100.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-07", "Date of Payment received": "2025-09-07"},
        # Chargeback (negative amount or CB Indicator Y)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-CB", "Card Type": "VISA", "Approval Code": "APPR5",
         " Currency": "INR", "Sale Amount": -75.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": -75.00,
         "CB Indicator": "Y", "Date of Issue": "2025-09-08", "Date of Payment received": "2025-09-08"},
        # Unmatched PV (no corresponding sale)
        {"Payment Gateway": "GW1", "Payment Gateway  reference": "PGREF-UNMATCH", "Card Type": "VISA", "Approval Code": "APPRX",
         " Currency": "INR", "Sale Amount": 42.00, "MSF %": 0.0, "MSF Amount": 0.0, "Net Amount Payable": 42.00,
         "CB Indicator": "N", "Date of Issue": "2025-09-09", "Date of Payment received": "2025-09-09"},
    ]
    pv_df = pd.DataFrame(pv_rows)
    return hot_df, xpp_df, pv_df


############################################################
# CLI / Main section
############################################################


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Financial Reconciliation Engine")
    p.add_argument("--file", dest="file", help="Path to .xlsb file (optional, if omitted uses sample data)")
    p.add_argument("--start-date", dest="start_date", help="Filter start date YYYY-MM-DD", default=None)
    p.add_argument("--end-date", dest="end_date", help="Filter end date YYYY-MM-DD", default=None)
    p.add_argument("--date-window-days", dest="date_window_days", type=int, default=7, help="Date window for candidate selection (default 7)")
    p.add_argument("--abs-tolerance", dest="abs_tolerance", type=float, default=1.0, help="Absolute tolerance in currency units (default 1.0)")
    p.add_argument("--rel-tolerance", dest="rel_tolerance", type=float, default=0.005, help="Relative tolerance fraction (default 0.005)")
    p.add_argument("--dry-run", dest="dry_run", action="store_true", help="Enable verbose debug output")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    if args.file:
        print(f"Loading real file: {args.file}")
        hot_df, xpp_df, pv_df = load_data(args.file)
    else:
        print("Using embedded sample dataset (omit --file to use this mode).")
        hot_df, xpp_df, pv_df = build_sample_data()

    rec_results, unmatched_pv = reconcile_transactions(
        hot_df, xpp_df, pv_df,
        start_date=args.start_date,
        end_date=args.end_date,
        date_window_days=args.date_window_days,
        abs_tolerance=args.abs_tolerance,
        rel_tolerance=args.rel_tolerance,
        dry_run=args.dry_run,
    )

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 180)

    print("\n===== Reconciliation Results (sales) =====")
    print(rec_results)
    print("\n===== Unmatched PV Payments =====")
    print(unmatched_pv)


if __name__ == '__main__':
    main()
