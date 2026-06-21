"""
San Jose housing market research helper.

Pulls Zillow Research's public CSVs (no API key required):
  - ZHVI: Zillow Home Value Index (typical home value)
  - ZORI: Zillow Observed Rent Index (typical asking rent)

Both are filtered to the San Jose-Sunnyvale-Santa Clara, CA metro area and
summarized with latest value, month-over-month change, and year-over-year change.
"""

import csv
import io

import requests

ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)
ZORI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zori/"
    "Metro_zori_uc_sfrcondomfr_sm_month.csv"
)
# Zillow's metro RegionName is typically "San Jose, CA". We match leniently so
# the agent keeps working even if Zillow tweaks the exact label.
TARGET_METRO = "San Jose"
TARGET_STATE = "CA"


def _fetch_metro_row(url: str, metro_prefix: str) -> dict | None:
    """Download a Zillow metro-level CSV and return the row for the target metro.

    Matches any RegionName that starts with `metro_prefix` and is in TARGET_STATE,
    so it's robust to naming differences (e.g. "San Jose, CA" vs the full Census title).
    """
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    fallback = None
    for row in reader:
        name = row.get("RegionName", "").strip()
        state = row.get("StateName", "").strip()
        if name.startswith(metro_prefix):
            if state == TARGET_STATE or state == "":
                return row
            fallback = fallback or row
    return fallback


def _date_columns(row: dict):
    # Date columns look like "2000-01-31". Dict preserves CSV column order in Python 3.7+.
    return [k for k in row.keys() if k[:1].isdigit()]


def _numeric_series(row: dict):
    """Return [(date_str, float_value), ...] in chronological order, skipping blanks."""
    out = []
    for d in _date_columns(row):
        v = row.get(d)
        if v not in (None, ""):
            try:
                out.append((d, float(v)))
            except ValueError:
                continue
    return out


def _pct_change(old: float, new: float):
    if not old:
        return None
    return (new - old) / old * 100


def _summarize(series, label: str, unit: str = "$") -> str:
    if len(series) < 2:
        return f"{label}: not enough data available."

    latest_date, latest_val = series[-1]
    prev_date, prev_val = series[-2]
    mom = _pct_change(prev_val, latest_val)

    yoy = None
    if len(series) >= 13:
        _, year_ago_val = series[-13]
        yoy = _pct_change(year_ago_val, latest_val)

    lines = [f"{label} as of {latest_date}: {unit}{latest_val:,.0f}"]
    if mom is not None:
        lines.append(f"  Month-over-month change: {mom:+.2f}%")
    if yoy is not None:
        lines.append(f"  Year-over-year change: {yoy:+.2f}%")
    return "\n".join(lines)


def get_san_jose_housing_report() -> str:
    """Build a plain-text snapshot of the San Jose metro housing market."""
    sections = [
        "San Jose-Sunnyvale-Santa Clara, CA — Housing Market Snapshot",
        "Source: Zillow Research (ZHVI home values, ZORI observed rents)",
    ]

    try:
        zhvi_row = _fetch_metro_row(ZHVI_URL, TARGET_METRO)
        if zhvi_row:
            matched = zhvi_row.get("RegionName", "").strip()
            sections.append(
                f"Region matched: {matched}\n\n"
                + _summarize(_numeric_series(zhvi_row), "Typical Home Value (ZHVI)")
            )
        else:
            sections.append("Typical Home Value (ZHVI): metro not found in current dataset.")
    except Exception as e:  # noqa: BLE001 - surface any fetch/parse failure to the user
        sections.append(f"Typical Home Value (ZHVI): error fetching data ({e}).")

    try:
        zori_row = _fetch_metro_row(ZORI_URL, TARGET_METRO)
        if zori_row:
            sections.append(_summarize(_numeric_series(zori_row), "Typical Observed Rent (ZORI)"))
        else:
            sections.append("Typical Observed Rent (ZORI): metro not found in current dataset.")
    except Exception as e:  # noqa: BLE001
        sections.append(f"Typical Observed Rent (ZORI): error fetching data ({e}).")

    sections.append(
        "\nNote: Zillow updates these files mid-month; ZHVI reflects the 35th-65th "
        "percentile of home values, not a simple median sale price."
    )
    return "\n\n".join(sections)
