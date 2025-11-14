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


def safe_date_parse(series: pd.Series) -> pd.Series:
    """Parse dates robustly, returning NaT for failures."""
    return pd.to_datetime(series, errors="coerce", dayfirst=False, infer_datetime_format=True)