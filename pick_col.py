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
# from safe_date_parse import safe_date_parse
# from pick_col import pick_column
from normalize import normalize_name  
# from loaders import load_data, apply_date_filter,to_cents, within_tolerance
# from candidate import build_pv_candidates_for_sale,_extract_sale_amount_and_currency
def pick_column(df: pd.DataFrame, candidate_names: List[str]) -> Optional[str]:
    """Pick the first existing column in df matching any of candidate_names.

    Uses robust fallback: exact match first, then normalized fuzzy match.
    Returns the actual column name from df or None.
    """
    existing = list(df.columns)
    # Exact first
    for cand in candidate_names:
        if cand in existing:
            return cand
     
    norm_map = {normalize_name(c): c for c in existing}
    for cand in candidate_names:
        n = normalize_name(cand)
        if n in norm_map:
            return norm_map[n]
    return None
