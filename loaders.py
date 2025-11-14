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

def load_data(xlsb_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load HOT, XPP, PV sheets from a .xlsb file (sheet indices 1,2,3) with header row at index=1.

    Returns (hot_df, xpp_df, pv_df).
    """
    try:
        hot_df = pd.read_excel(xlsb_path, sheet_name=0, header=1, engine="pyxlsb")
        xpp_df = pd.read_excel(xlsb_path, sheet_name=1, header=1, engine="pyxlsb")
        pv_df = pd.read_excel(xlsb_path, sheet_name=2, header=1, engine="pyxlsb")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load xlsb file {xlsb_path}: {e}. Install dependencies with: pip install pandas pyxlsb openpyxl"
        )

    return hot_df, xpp_df, pv_df


def apply_date_filter(hot_df: pd.DataFrame, xpp_df: pd.DataFrame, pv_df: pd.DataFrame,
                      start_date: Optional[str], end_date: Optional[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter datasets by provided start/end date (inclusive). Dates refer to:
    - HOT/XPP: 'Date of issue'
    - PV: 'Date of Payment received'
    """
    if start_date:
        start = pd.to_datetime(start_date)
    else:
        start = None
    if end_date:
        end = pd.to_datetime(end_date)
    else:
        end = None

    def _filter(df: pd.DataFrame, date_col_names: List[str]):
        col = pick_column(df, date_col_names)
        if not col:
            return df
        dates = safe_date_parse(df[col])
        mask = pd.Series([True] * len(df))
        if start is not None:
            mask &= dates >= start
        if end is not None:
            mask &= dates <= end
        return df.loc[mask].copy()

    hot_df_f = _filter(hot_df, ["Date of issue ", "Date of Issue"])
    xpp_df_f = _filter(xpp_df, ["Date of issue ", "Date of Issue"])
    pv_df_f = _filter(pv_df, ["Date of Payment received", "Date of payment received"])
    return hot_df_f, xpp_df_f, pv_df_f


def to_cents(amount: Any) -> Optional[int]:
    """Convert numeric amount to integer minor units (cents/paise). None -> None."""
    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        return None
    try:
        return int(round(float(amount) * 100))
    except Exception:
        return None


def within_tolerance(a_cents: int, b_cents: int, abs_tol: float = 1.0, rel_tol: float = 0.005) -> bool:
    """Return True if two amounts (in cents) are within absolute OR relative tolerance.

    abs_tol: absolute tolerance in major currency units.
    rel_tol: relative fraction (e.g., 0.005 for 0.5%).
    """
    if a_cents is None or b_cents is None:
        return False
    abs_tol_cents = int(round(abs_tol * 100))
    if abs(a_cents - b_cents) <= abs_tol_cents:
        return True
    # Relative
    denom = max(abs(a_cents), abs(b_cents), 1)
    return abs(a_cents - b_cents) / denom <= rel_tol