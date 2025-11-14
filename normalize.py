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


NORMALIZATION_CACHE: Dict[str, str] = {}


def normalize_name(name: str) -> str:
    """Normalize a column name for fuzzy matching.

    Strips, lowers, removes duplicate spaces and certain punctuation.
    """
    if name is None:
        return ""
    if name in NORMALIZATION_CACHE:
        return NORMALIZATION_CACHE[name]
    original = name
    name = name.strip().lower()
    for ch in ["/", "\\", "-", "(", ")", "%", ":"]:
        name = name.replace(ch, " ")
    name = " ".join(name.split())
    NORMALIZATION_CACHE[original] = name
    return name
