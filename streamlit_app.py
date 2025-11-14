"""Streamlit UI for the Reconciliation Engine.

Launch with:
    streamlit run streamlit_app.py

Install dependencies (if not installed):
    pip install streamlit pandas pyxlsb openpyxl

Features:
 - Choose sample data or upload .xlsb file.
 - Set date filters, tolerances, and window.
 - Run reconciliation and display results with filtering.
 - Download results as CSV.
"""

from __future__ import annotations

import io
import pandas as pd
import streamlit as st
from datetime import datetime
from typing import Optional

# Import logic from reconciliation_app (same directory)
from reconciliation_app import (
    build_sample_data,
    load_data,
    reconcile_transactions,
)


st.set_page_config(page_title="Reconciliation Engine", layout="wide")

st.title("🧮 Financial Reconciliation Engine")
st.markdown("""
This UI allows you to reconcile HOT/XPP sales against Payment Gateway (PV) records.
Use the sidebar to configure parameters and load data.
""")

with st.sidebar:
    st.header("Configuration")
    data_mode = st.radio("Data Source", ["Sample", "Upload .xlsb"], help="Use embedded sample or upload a 3-sheet .xlsb file")
    start_date = st.date_input("Sales Start Date", value=None)
    end_date = st.date_input("Sales End Date", value=None)
    date_window_days = st.slider("Date Window (days)", 1, 14, 7)
    abs_tolerance = st.number_input("Absolute Tolerance (currency units)", value=1.0, min_value=0.0, step=0.1)
    rel_tolerance = st.number_input("Relative Tolerance (fraction)", value=0.005, min_value=0.0, step=0.001, format="%.3f")
    dry_run = st.checkbox("Show debug audit (dry-run)", value=False)
    uploaded_file = None
    if data_mode == "Upload .xlsb":
        uploaded_file = st.file_uploader("Upload .xlsb file", type=["xlsb"], accept_multiple_files=False)
    run_btn = st.button("Run Reconciliation", type="primary")


@st.cache_data(show_spinner=False)
def _load_uploaded_xlsb(file_bytes: bytes):
    """Load uploaded .xlsb into three DataFrames.

    NOTE: The business spec lists sheet indices starting at 1 (HOT=1, XPP=2, PV=3),
    but pandas is 0-based. The engine's original loader (`load_data` in
    `reconciliation_app.py`) uses sheet_name=0,1,2. We mirror that here to
    ensure correct mapping:
        sheet 1 -> HOT
        sheet 2 -> XPP
        sheet 3 -> PV
    All with header=1 (skip first row as per spec).
    """
    buffer = io.BytesIO(file_bytes)
    hot_df = pd.read_excel(buffer, sheet_name=1, header=1, engine="pyxlsb")
    buffer.seek(0)
    xpp_df = pd.read_excel(buffer, sheet_name=2, header=1, engine="pyxlsb")
    buffer.seek(0)
    pv_df = pd.read_excel(buffer, sheet_name=3, header=1, engine="pyxlsb")
    return hot_df, xpp_df, pv_df

def _store_results(rec_results: pd.DataFrame, unmatched_pv: pd.DataFrame):
    st.session_state["rec_results"] = rec_results
    st.session_state["unmatched_pv"] = unmatched_pv
    
def run_recon():
    if data_mode == "Sample":
        hot_df, xpp_df, pv_df = build_sample_data()
    else:
        if not uploaded_file:
            st.warning("Please upload a .xlsb file")
            return
        try:
            hot_df, xpp_df, pv_df = _load_uploaded_xlsb(uploaded_file.read())
           
            for df, col in [
                (hot_df, "Date of issue "),
                (xpp_df, "Date of issue "),
                (pv_df, "Date of Payment received"),
                (pv_df, "Date of Issue"),
            ]:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col], errors="coerce", unit="D", origin="1899-12-30")
        except Exception as e:
            st.error(f"Failed to read uploaded file: {e}")
            return

    sd = start_date.isoformat() if start_date else None
    ed = end_date.isoformat() if end_date else None
    st.session_state["hot_df"] = hot_df
    st.session_state["xpp_df"] = xpp_df
 


    with st.spinner("Reconciling..."):
  
        rec_results, unmatched_pv, sales = reconcile_transactions(
        hot_df, xpp_df, pv_df,
        start_date=sd,
        end_date=ed,
        date_window_days=date_window_days,
        abs_tolerance=abs_tolerance,
        rel_tolerance=rel_tolerance,
        dry_run=dry_run,
    )
    st.session_state["rec_results"] = rec_results
    st.session_state["unmatched_pv"] = unmatched_pv
    st.session_state["sales_df"] = sales
    st.session_state["pv_df"] = pv_df.reset_index(drop=False).rename(columns={"index": "pv_row_id"})  # keep same form as reconcile uses

   
    st.success("Reconciliation complete")

# Run only when button clicked
if run_btn:
    run_recon()

# If we have stored results, display them (even on rerun from filter changes)
if "rec_results" in st.session_state and "unmatched_pv" in st.session_state:
    rec_results = st.session_state["rec_results"]
    unmatched_pv = st.session_state["unmatched_pv"]
    
        # 🚨 Early exit agar empty hai
    if rec_results is None and unmatched_pv is None or rec_results.empty and unmatched_pv.empty:
        st.warning("⚠️ No data to reconcile.")
        st.stop()   # yahin pe execution stop ho jayega
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales Rows", len(rec_results) if not rec_results.empty else 0)
    
    col2.metric("Matched Rows", int((rec_results['reconciliation_status'].isin([
        'Exact_Gross','Exact_Net','Fee_Adjusted','Aggregated_Partials','Duplicate_Payments',
        'Net_Settlement','Overpaid','Underpaid','Multiple_Matches','Chargeback', "Matched ✅"
    ])).sum()))
    col3.metric("Chargebacks", int((rec_results['reconciliation_status'].isin(["Chargeback","Chargeback_Pending"])).sum()))
    col4.metric("Unmatched PV", len(unmatched_pv))

    st.subheader("Sales Reconciliation Results")
    status_filter = st.multiselect(
        "Filter by status",
        sorted(rec_results['reconciliation_status'].unique()),
        default=[]
    )
    display_df = rec_results if not status_filter else rec_results[rec_results['reconciliation_status'].isin(status_filter)]
    st.dataframe(display_df, use_container_width=True)

    st.subheader("Unmatched PV Payments")
    st.dataframe(unmatched_pv, use_container_width=True)
    
    if st.button("Run ML Reconciliation on Unmatched"):
        try:
            from ml.inference import load_model, reconcile_with_ml
            model_wrapper = load_model()
        except Exception as e:
            st.error(f"Could not load ML model: {e}")
            model_wrapper = None

        if model_wrapper is None:
            st.warning("No trained ML model found. Train one with `python -m ml.train` first.")
        else:
            unmatched_combined = st.session_state["unmatched_pv"]
            sales_df = st.session_state.get("sales_df")
            pv_df = st.session_state.get("pv_df")
            config_ml = {"date_window_days": date_window_days, "abs_tolerance": abs_tolerance, "rel_tolerance": rel_tolerance,
                         "ml_auto_threshold": 0.95, "ml_suggest_threshold": 0.75,
                         "pnr_auto_threshold": 0.90, "pnr_suggest_threshold": 0.75,
                         "pnr_amount_rel_tol": 0.02, "pnr_amount_abs_tol": 100}
            auto_df, suggested_df, still_df = reconcile_with_ml(unmatched_combined, sales_df, pv_df, model_wrapper, config_ml)

            st.subheader("ML Auto-matched (high confidence)")
            if not auto_df.empty:
                st.dataframe(auto_df, use_container_width=True)
            else:
                st.info("No auto-matches found by ML.")

            st.subheader("ML Suggested (please confirm)")
            if not suggested_df.empty:
                for i, row in suggested_df.iterrows():
                    cols = st.columns([3,1,1])
                    cols[0].write(row.to_dict())
                    if cols[1].button(f"Confirm {i}"):
                        import csv, os
                        # If PNR suggestion then append to pnr training csv, else pairwise
                        if row.get("reconciliation_status","").startswith("PNR"):
                            out_row = {"pv_row_id": row.get("ml_candidate_pv_index"), "pnr": row.get("PNR"), "label": 1}
                            csv_path = "data/training_pnr_pairs.csv"
                            header = not os.path.exists(csv_path)
                            with open(csv_path, "a", newline="") as fout:
                                writer = csv.DictWriter(fout, fieldnames=["pv_row_id","pnr","label"])
                                if header:
                                    writer.writeheader()
                                writer.writerow(out_row)
                        else:
                            out_row = {"sale_row_index": row.get("sale_row_index"), "pv_row_id": row.get("ml_candidate_pv_index"), "label": 1}
                            csv_path = "data/training_pairs.csv"
                            header = not os.path.exists(csv_path)
                            with open(csv_path, "a", newline="") as fout:
                                writer = csv.DictWriter(fout, fieldnames=["sale_row_index","pv_row_id","label"])
                                if header:
                                    writer.writeheader()
                                writer.writerow(out_row)
                        st.success("Confirmed and logged for retraining.")
                    if cols[2].button(f"Reject {i}"):
                        import csv, os
                        if row.get("reconciliation_status","").startswith("PNR"):
                            out_row = {"pv_row_id": row.get("ml_candidate_pv_index"), "pnr": row.get("PNR"), "label": 0}
                            csv_path = "data/training_pnr_pairs.csv"
                            header = not os.path.exists(csv_path)
                            with open(csv_path, "a", newline="") as fout:
                                writer = csv.DictWriter(fout, fieldnames=["pv_row_id","pnr","label"])
                                if header:
                                    writer.writeheader()
                                writer.writerow(out_row)
                        else:
                            out_row = {"sale_row_index": row.get("sale_row_index"), "pv_row_id": row.get("ml_candidate_pv_index"), "label": 0}
                            csv_path = "data/training_pairs.csv"
                            header = not os.path.exists(csv_path)
                            with open(csv_path, "a", newline="") as fout:
                                writer = csv.DictWriter(fout, fieldnames=["sale_row_index","pv_row_id","label"])
                                if header:
                                    writer.writeheader()
                                writer.writerow(out_row)
                        st.error("Rejected and logged.")
            else:
                st.info("No ML suggestions.")

            st.subheader("Still Unmatched after ML")
            if not still_df.empty:
                st.dataframe(still_df, use_container_width=True)
            else:
                st.success("ML resolved all SALE unmatched rows (if any).")
    # if "rec_results" in st.session_state:
    #  if st.button("Run ML Reconciliation on Unmatched"):
    #     # load model
    #     try:
    #         from ml.inference import load_model, reconcile_with_ml
    #         model_wrapper = load_model()
    #     except Exception as e:
    #         st.error(f"Could not load ML model: {e}")
    #         model_wrapper = None

    #     if model_wrapper is None:
    #         st.warning("No trained ML model found. Train one with `python -m ml.train` first.")
    #     else:
    #         # Run ML only on current unmatched (stored)
    #         unmatched_combined = st.session_state["unmatched_pv"]
    #         sales_df = st.session_state.get("sales_df")
    #         pv_df = st.session_state.get("pv_df")
    #         config_ml = {"date_window_days": date_window_days, "abs_tolerance": abs_tolerance, "rel_tolerance": rel_tolerance,
    #                      "ml_auto_threshold": 0.95, "ml_suggest_threshold": 0.75}

    #         auto_df, suggested_df, still_df = reconcile_with_ml(unmatched_combined, sales_df, pv_df, model_wrapper, config_ml)
    #         st.subheader("ML Auto-matched (high confidence)")
    #         if not auto_df.empty:
    #             st.dataframe(auto_df, use_container_width=True)
    #         else:
    #             st.info("No auto-matches found by ML.")

    #         st.subheader("ML Suggested (please confirm)")
    #         if not suggested_df.empty:
    #             # show suggestions with Confirm/Reject buttons per row
    #             for i, row in suggested_df.iterrows():
    #                 cols = st.columns([2, 1, 1, 2])
    #                 cols[0].write(row.to_dict())
    #                 if cols[1].button(f"Confirm {i}"):
    #                     # append positive label to training file for retraining
    #                     import csv, os
    #                     feats = row.get("ml_features", {})
    #                     out_row = {"sale_row_index": row.get("sale row_index"), "pv_row_id": row.get("ml_candidate_pv_index"), "label": 1}
    #                     # add feature columns if desired
    #                     csv_path = "data/training_pairs.csv"
    #                     header = not os.path.exists(csv_path)
    #                     with open(csv_path, "a", newline="") as fout:
    #                         writer = csv.DictWriter(fout, fieldnames=["sale_row_index","pv_row_id","label"])
    #                         if header:
    #                             writer.writeheader()
    #                         writer.writerow(out_row)
    #                     st.success("Confirmed and logged for retraining.")
    #                 if cols[2].button(f"Reject {i}"):
    #                     import csv, os
    #                     out_row = {"sale_row_index": row.get("sale row_index"), "pv_row_id": row.get("ml_candidate_pv_index"), "label": 0}
    #                     csv_path = "data/training_pairs.csv"
    #                     header = not os.path.exists(csv_path)
    #                     with open(csv_path, "a", newline="") as fout:
    #                         writer = csv.DictWriter(fout, fieldnames=["sale_row_index","pv_row_id","label"])
    #                         if header:
    #                             writer.writeheader()
    #                         writer.writerow(out_row)
    #                     st.error("Rejected and logged.")
    #         else:
    #             st.info("No ML suggestions.")

    #         st.subheader("Still Unmatched after ML")
    #         if not still_df.empty:
    #             st.dataframe(still_df, use_container_width=True)
    #         else:
    #             st.success("ML resolved all SALE unmatched rows (if any).")

    
        # --- Settlement Delay flagged rows ---
    # if "reason" in rec_results.columns:
    #     settlement_delay_df = rec_results[
    #         (rec_results["reconciliation_status"] == "Matched ✅") &
    #         (rec_results["reason"].astype(str).str.lower().str.startswith("Settlement delay"))
    #     ]

    #     if not settlement_delay_df.empty:
    #         st.subheader("⚠️ Settlement Delay Cases")
    #         st.dataframe(settlement_delay_df, use_container_width=True)


    #     else:
    #         st.info("✅ No settlement delay flags found.")

    
        # --- Settlement Delay flagged rows ---
    if "reason" in rec_results.columns:
            matched_statuses = {
                "Exact_Gross","Exact_Net","Fee_Adjusted","Aggregated_Partials",
                "Duplicate_Payments","Net_Settlement","Overpaid","Underpaid",
                "Multiple_Matches","Chargeback","Matched ✅","Late_Settlement",
                "Refund Matched (Past Payment Found)","Refund Matched (Partial)"
            }
            settlement_delay_df = rec_results[
                rec_results["reconciliation_status"].isin(matched_statuses)
                & rec_results["reason"].astype(str).str.contains("settlement delay", case=False, na=False)
            ]
    
            if not settlement_delay_df.empty:
                st.subheader("⚠️ Settlement Delay Cases")
                st.dataframe(settlement_delay_df, use_container_width=True)
                st.download_button(
                    "Download Settlement Delay CSV",
                    settlement_delay_df.to_csv(index=False).encode("utf-8"),
                    file_name="settlement_delay_cases.csv",
                    mime="text/csv"
                )
            else:
              st.info("✅ No settlement delay flags found.")
    

    def to_csv_bytes(df):
        return df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Reconciliation CSV", to_csv_bytes(rec_results),
                       file_name="reconciliation_results.csv", mime="text/csv")
    st.download_button("Download Unmatched PV CSV", to_csv_bytes(unmatched_pv),
                       file_name="unmatched_pv_payments.csv", mime="text/csv")


    if dry_run and "meta" in rec_results.columns:
        st.subheader("Audit Meta (JSON excerpt)")
        st.code(rec_results.head(20)[['row_index','meta']].to_string(index=False))


else:
    if not run_btn:
        st.info("Configure parameters and press 'Run Reconciliation'.")