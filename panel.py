"""
panel.py — Build a real housing panel from Zillow Research public CSVs.

Produces a tidy panel across several metros with aligned monthly observations:
    metro, period_index, log_value (ln ZHVI), log_rent (ln ZORI)

This is the dataset the estimation and robustness agents operate on. No API key
is required; the data is Zillow's public CSV feed.
"""

from __future__ import annotations

import csv
import io
import json
import math

import numpy as np
import requests

ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)
ZORI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zori/"
    "Metro_zori_uc_sfrcondomfr_sm_month.csv"
)

# Metros to include in the panel. RegionName prefixes as Zillow labels them.
DEFAULT_METROS = [
    "San Jose, CA",
    "San Francisco, CA",
    "Los Angeles, CA",
    "San Diego, CA",
    "Sacramento, CA",
    "Seattle, WA",
    "Austin, TX",
    "Denver, CO",
    "Phoenix, AZ",
    "Miami, FL",
]


def _fetch_rows(url: str) -> list[dict]:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return list(csv.DictReader(io.StringIO(resp.text)))


def _date_columns(row: dict) -> list[str]:
    return [k for k in row.keys() if k[:1].isdigit()]


def _row_for_metro(rows: list[dict], metro: str) -> dict | None:
    for row in rows:
        if row.get("RegionName", "").strip() == metro:
            return row
    return None


def build_panel(metros: list[str] | None = None) -> dict:
    """Fetch ZHVI + ZORI and build an aligned log panel.

    Returns a dict with parallel arrays (as lists, JSON-serializable):
        metro:      metro name per observation
        period:     integer period index per observation (shared YYYY-MM ordering)
        log_value:  ln(ZHVI)
        log_rent:   ln(ZORI)
        meta:       metros used, date range, n
    """
    metros = metros or DEFAULT_METROS
    zhvi_rows = _fetch_rows(ZHVI_URL)
    zori_rows = _fetch_rows(ZORI_URL)

    metro_out, period_out, lv_out, lr_out = [], [], [], []
    dates_used: set[str] = set()

    for metro in metros:
        zh = _row_for_metro(zhvi_rows, metro)
        zo = _row_for_metro(zori_rows, metro)
        if zh is None or zo is None:
            continue
        # Intersect the dates where both series have a value.
        common_dates = [d for d in _date_columns(zh) if d in zo]
        for d in common_dates:
            vz, vr = zh.get(d), zo.get(d)
            if vz in (None, "") or vr in (None, ""):
                continue
            try:
                value = float(vz)
                rent = float(vr)
            except ValueError:
                continue
            if value <= 0 or rent <= 0:
                continue
            metro_out.append(metro)
            period_out.append(d)
            lv_out.append(math.log(value))
            lr_out.append(math.log(rent))
            dates_used.add(d)

    # Map YYYY-MM strings to a dense integer index, chronologically.
    ordered = sorted(dates_used)
    date_to_idx = {d: i for i, d in enumerate(ordered)}
    period_idx = [date_to_idx[d] for d in period_out]

    return {
        "metro": metro_out,
        "period": period_idx,
        "log_value": lv_out,
        "log_rent": lr_out,
        "meta": {
            "metros": sorted(set(metro_out)),
            "date_min": ordered[0] if ordered else None,
            "date_max": ordered[-1] if ordered else None,
            "n": len(metro_out),
        },
    }


def panel_to_json(panel: dict) -> str:
    return json.dumps(panel)


def panel_from_json(s: str) -> dict:
    return json.loads(s)


def panel_arrays(panel: dict):
    """Convert a panel dict to numpy arrays for econ.py."""
    metros = np.array(panel["metro"])
    # group ids as integers for demeaning/jackknife
    uniq = {m: i for i, m in enumerate(sorted(set(panel["metro"])))}
    groups = np.array([uniq[m] for m in panel["metro"]])
    period = np.array(panel["period"])
    y = np.array(panel["log_value"], dtype=float)
    x = np.array(panel["log_rent"], dtype=float)
    return y, x, groups, period, metros
