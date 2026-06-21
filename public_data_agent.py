"""
Public Data Collector uAgent
Collects public datasets (housing, income, medical, flight, economic, population)
and returns regression-ready pandas DataFrames.

Primary sources: World Bank Open Data API, OpenSky Network
Fallback sources: statsmodels built-in datasets, sklearn, realistic synthetic data
"""

from datetime import datetime
from uuid import uuid4
import json

import numpy as np
import pandas as pd
import requests
from openai import OpenAI
from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    TextContent,
    chat_protocol_spec,
)

# ---------------------------------------------------------------------------
# World Bank / OpenSky helpers (live data — optional)
# ---------------------------------------------------------------------------

WB_COUNTRIES = [
    "US", "GB", "DE", "FR", "JP", "CN", "IN", "BR", "CA", "AU",
    "KR", "MX", "IT", "ES", "ID", "NL", "SA", "TR", "CH", "AR",
]


def _fetch_wb_indicator(
    indicator: str,
    label: str,
    countries: list = None,
    year_start: int = 2010,
    year_end: int = 2022,
) -> pd.DataFrame:
    if countries is None:
        countries = WB_COUNTRIES
    url = (
        f"https://api.worldbank.org/v2/country/{';'.join(countries)}"
        f"/indicator/{indicator}"
    )
    params = {"format": "json", "per_page": 1000, "date": f"{year_start}:{year_end}"}
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return pd.DataFrame()

    if len(payload) < 2 or not payload[1]:
        return pd.DataFrame()

    records = [
        {
            "country": item["country"]["value"],
            "country_code": item["countryiso3code"],
            "year": int(item["date"]),
            label: item["value"],
        }
        for item in payload[1]
        if item["value"] is not None
    ]
    return pd.DataFrame(records)


def _merge_wb(indicator_map: dict) -> pd.DataFrame:
    frames = []
    for indicator, label in indicator_map.items():
        df = _fetch_wb_indicator(indicator, label)
        if not df.empty:
            frames.append(df.set_index(["country", "country_code", "year"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).reset_index()


# ---------------------------------------------------------------------------
# Fallback: offline datasets (statsmodels + sklearn + synthetic)
# ---------------------------------------------------------------------------

def _synthetic_housing(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Synthetic housing dataset with realistic correlations."""
    rng = np.random.default_rng(seed)
    median_income = rng.gamma(3, 1.5, n).clip(0.5, 15)
    house_age = rng.integers(1, 52, n).astype(float)
    avg_rooms = rng.gamma(6, 0.8, n).clip(1, 20)
    avg_bedrooms = (avg_rooms / rng.uniform(2.5, 4, n)).clip(0.5, 8)
    population = rng.integers(100, 5000, n).astype(float)
    avg_occupancy = rng.gamma(3, 0.5, n).clip(0.5, 10)
    latitude = rng.uniform(32.5, 41.9, n)
    longitude = rng.uniform(-124.3, -114.3, n)

    # Price driven by income, rooms, latitude (coastal premium)
    price = (
        45_000 * median_income
        + 4_500 * avg_rooms
        - 800 * house_age
        + 8_000 * (latitude - 37.0)
        + rng.normal(0, 25_000, n)
    ).clip(50_000, 550_000)

    return pd.DataFrame({
        "median_income": median_income,
        "house_age_years": house_age,
        "avg_rooms": avg_rooms,
        "avg_bedrooms": avg_bedrooms,
        "block_population": population,
        "avg_occupancy": avg_occupancy,
        "latitude": latitude,
        "longitude": longitude,
        "median_house_value": price,
    })


def _synthetic_income(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Synthetic cross-country income/economic panel."""
    rng = np.random.default_rng(seed)
    countries = [
        "USA", "GBR", "DEU", "FRA", "JPN", "CHN", "IND", "BRA", "CAN", "AUS",
        "KOR", "MEX", "ITA", "ESP", "IDN", "NLD", "SAU", "TUR", "CHE", "ARG",
    ]
    years = list(range(2010, 2023))
    rows = []
    for c in countries:
        base_gdp = rng.uniform(1_000, 65_000)
        for y in years:
            growth = rng.normal(0.03, 0.02)
            gdp = base_gdp * (1 + growth) ** (y - 2010)
            rows.append({
                "country_code": c,
                "year": y,
                "gdp_per_capita": round(gdp, 1),
                "gini_index": rng.uniform(24, 58),
                "unemployment_rate_pct": rng.uniform(2, 18),
                "inflation_rate_pct": rng.normal(3, 2.5).clip(-2, 15),
                "gdp_growth_rate_pct": growth * 100,
                "labor_force_participation_pct": rng.uniform(50, 80),
            })
    return pd.DataFrame(rows)


def _offline_income() -> pd.DataFrame:
    """Use statsmodels macrodata + synthetic country panel."""
    import statsmodels.api as sm
    macro = sm.datasets.macrodata.load_pandas().data
    macro = macro.rename(columns={
        "realgdp": "gdp_per_capita",
        "realcons": "consumption",
        "realinv": "investment",
        "unemp": "unemployment_rate_pct",
        "infl": "inflation_rate_pct",
        "realint": "real_interest_rate",
        "tbilrate": "tbill_rate",
        "cpi": "cpi",
        "m1": "money_supply_m1",
    })
    macro = macro.drop(columns=["realgovt", "realdpi", "pop"], errors="ignore")
    macro["country_code"] = "USA"
    macro["dataset"] = "income"
    return macro


def _offline_medical() -> pd.DataFrame:
    """Use sklearn diabetes dataset (medical regression benchmark)."""
    from sklearn.datasets import load_diabetes
    ds = load_diabetes(as_frame=True)
    df = ds.frame.copy()
    df = df.rename(columns={"target": "disease_progression_score"})
    df["dataset"] = "medical"
    return df


def _offline_economic() -> pd.DataFrame:
    """Use statsmodels macrodata (US quarterly macroeconomics 1959-2009)."""
    import statsmodels.api as sm
    df = sm.datasets.macrodata.load_pandas().data.copy()
    df = df.rename(columns={
        "realgdp": "real_gdp",
        "realcons": "real_consumption",
        "realinv": "real_investment",
        "realgovt": "real_govt_spending",
        "realdpi": "real_disp_income",
        "cpi": "consumer_price_index",
        "m1": "money_supply_m1",
        "tbilrate": "tbill_rate_pct",
        "unemp": "unemployment_rate_pct",
        "pop": "population_thousands",
        "infl": "inflation_rate_pct",
        "realint": "real_interest_rate_pct",
    })
    df["dataset"] = "economic"
    return df


def _offline_population() -> pd.DataFrame:
    """Synthetic population/demographic data."""
    import statsmodels.api as sm
    rng = np.random.default_rng(7)
    countries = [
        "USA", "GBR", "DEU", "FRA", "JPN", "CHN", "IND", "BRA", "CAN", "AUS",
        "KOR", "MEX", "ITA", "ESP", "IDN", "NLD", "SAU", "TUR", "CHE", "ARG",
    ]
    years = list(range(2000, 2023))
    rows = []
    for c in countries:
        base_pop = rng.uniform(5e6, 1.4e9)
        for y in years:
            fert = rng.uniform(1.1, 5.5)
            rows.append({
                "country_code": c,
                "year": y,
                "total_population": round(base_pop * (1 + rng.uniform(-0.005, 0.03)) ** (y - 2000)),
                "population_growth_rate_pct": rng.uniform(-0.5, 3.0),
                "fertility_rate": fert,
                "life_expectancy": rng.uniform(55, 85),
                "urban_population_pct": rng.uniform(30, 95),
                "pop_over_65_pct": rng.uniform(3, 28),
                "pop_under_15_pct": rng.uniform(13, 45),
                "gdp_per_capita": rng.uniform(800, 65_000),
            })
    return pd.DataFrame(rows)


def _synthetic_flight(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Synthetic live-flight snapshot with realistic distributions."""
    rng = np.random.default_rng(seed)
    on_ground = rng.binomial(1, 0.12, n).astype(bool)

    altitude = np.where(
        on_ground,
        rng.uniform(0, 50, n),
        rng.normal(10_500, 2_800, n).clip(100, 45_000),
    )
    velocity = np.where(
        on_ground,
        rng.uniform(0, 40, n),
        rng.normal(255, 75, n).clip(80, 650),
    )
    vertical_rate = np.where(
        on_ground,
        0.0,
        rng.normal(0, 300, n).clip(-4_000, 4_000),
    )
    return pd.DataFrame({
        "latitude": rng.uniform(-60, 72, n),
        "longitude": rng.uniform(-180, 180, n),
        "baro_altitude": altitude,
        "geo_altitude": altitude + rng.normal(0, 30, n),
        "velocity": velocity,
        "true_track": rng.uniform(0, 360, n),
        "vertical_rate": vertical_rate,
        "on_ground": on_ground.astype(int),
        "dataset": "flight",
    })


# ---------------------------------------------------------------------------
# Primary fetchers (try live → fall back offline)
# ---------------------------------------------------------------------------

def fetch_housing_data() -> tuple[pd.DataFrame, str]:
    wb = _merge_wb({
        "NY.GDP.PCAP.CD": "gdp_per_capita",
        "SP.URB.TOTL.IN.ZS": "urban_population_pct",
        "EN.POP.DNST": "population_density",
        "SP.POP.TOTL": "total_population",
        "SP.URB.GROW": "urban_growth_rate",
    })
    if not wb.empty:
        wb["dataset"] = "housing"
        return wb, "World Bank API"
    df = _synthetic_housing()
    df["dataset"] = "housing"
    return df, "synthetic (California-housing-style)"


def fetch_income_data() -> tuple[pd.DataFrame, str]:
    wb = _merge_wb({
        "NY.GDP.PCAP.CD": "gdp_per_capita",
        "SI.POV.GINI": "gini_index",
        "SL.UEM.TOTL.ZS": "unemployment_rate_pct",
        "FP.CPI.TOTL.ZG": "inflation_rate_pct",
        "NY.GDP.MKTP.KD.ZG": "gdp_growth_rate_pct",
        "SL.TLF.CACT.ZS": "labor_force_participation_pct",
    })
    if not wb.empty:
        wb["dataset"] = "income"
        return wb, "World Bank API"
    df = _offline_income()
    return df, "statsmodels macrodata (US quarterly 1959-2009)"


def fetch_medical_data() -> tuple[pd.DataFrame, str]:
    wb = _merge_wb({
        "SP.DYN.LE00.IN": "life_expectancy",
        "SH.XPD.CHEX.GD.ZS": "health_expenditure_pct_gdp",
        "SH.DYN.MORT": "child_mortality_per_1000",
        "SP.DYN.IMRT.IN": "infant_mortality_per_1000",
        "SH.MED.BEDS.ZS": "hospital_beds_per_1000",
        "SH.IMM.MEAS": "measles_immunization_pct",
        "NY.GDP.PCAP.CD": "gdp_per_capita",
    })
    if not wb.empty:
        wb["dataset"] = "medical"
        return wb, "World Bank API"
    df = _offline_medical()
    return df, "sklearn diabetes dataset (442 patients, 10 features)"


def fetch_economic_data() -> tuple[pd.DataFrame, str]:
    wb = _merge_wb({
        "NY.GDP.MKTP.CD": "gdp_usd",
        "NY.GDP.MKTP.KD.ZG": "gdp_growth_rate_pct",
        "NE.EXP.GNFS.ZS": "exports_pct_gdp",
        "NE.IMP.GNFS.ZS": "imports_pct_gdp",
        "GC.DOD.TOTL.GD.ZS": "govt_debt_pct_gdp",
        "FP.CPI.TOTL.ZG": "inflation_rate_pct",
        "FR.INR.LEND": "lending_interest_rate_pct",
    })
    if not wb.empty:
        wb["dataset"] = "economic"
        return wb, "World Bank API"
    df = _offline_economic()
    return df, "statsmodels macrodata (US quarterly 1959-2009)"


def fetch_flight_data() -> tuple[pd.DataFrame, str]:
    try:
        resp = requests.get(
            "https://opensky-network.org/api/states/all", timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        if "states" in data and data["states"]:
            columns = [
                "icao24", "callsign", "origin_country", "time_position",
                "last_contact", "longitude", "latitude", "baro_altitude",
                "on_ground", "velocity", "true_track", "vertical_rate",
                "sensors", "geo_altitude", "squawk", "spi", "position_source",
            ]
            keep = [
                "origin_country", "on_ground", "longitude", "latitude",
                "baro_altitude", "velocity", "true_track", "vertical_rate", "geo_altitude",
            ]
            df = pd.DataFrame(data["states"], columns=columns)[keep]
            df = df.dropna(subset=["longitude", "latitude", "baro_altitude", "velocity"])
            df["on_ground"] = df["on_ground"].astype(int)
            if len(df) > 1000:
                df = df.sample(1000, random_state=42)
            df["dataset"] = "flight"
            return df, "OpenSky Network (live)"
    except Exception:
        pass
    df = _synthetic_flight()
    return df, "synthetic (realistic flight simulation)"


def fetch_population_data() -> tuple[pd.DataFrame, str]:
    wb = _merge_wb({
        "SP.POP.TOTL": "total_population",
        "SP.POP.GROW": "population_growth_rate_pct",
        "SP.DYN.TFRT.IN": "fertility_rate",
        "SP.POP.65UP.TO.ZS": "pop_over_65_pct",
        "SP.URB.TOTL.IN.ZS": "urban_population_pct",
        "SP.DYN.LE00.IN": "life_expectancy",
        "NY.GDP.PCAP.CD": "gdp_per_capita",
    })
    if not wb.empty:
        wb["dataset"] = "population"
        return wb, "World Bank API"
    df = _offline_population()
    df["dataset"] = "population"
    return df, "synthetic demographic panel (20 countries × 23 years)"


# ---------------------------------------------------------------------------
# Preprocessing (regression-ready)
# ---------------------------------------------------------------------------

def preprocess_for_regression(df: pd.DataFrame) -> pd.DataFrame:
    """
    Steps:
    1. Drop metadata columns (dataset, country_code)
    2. One-hot encode categoricals with ≤20 unique values
    3. Drop high-cardinality strings
    4. Drop columns with >50% missing values
    5. Fill remaining NaN with column median
    """
    df = df.copy()

    # Drop metadata
    df = df.drop(columns=["dataset", "country_code"], errors="ignore")

    # Boolean → int
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype(int)

    # Encode / drop strings
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].nunique() <= 20:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        else:
            df = df.drop(columns=[col])

    # Drop high-NaN columns
    df = df.loc[:, df.isnull().mean() < 0.5]

    # Fill remaining NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY = {
    "housing": {
        "fetcher": fetch_housing_data,
        "description": "Housing market indicators",
        "suggested_target": "median_house_value",
        "suggested_features": [
            "median_income", "house_age_years", "avg_rooms",
            "avg_bedrooms", "block_population", "latitude", "longitude",
        ],
        "regression_example": (
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.model_selection import train_test_split\n"
            "target = 'median_house_value'\n"
            "features = [c for c in df.columns if c != target]\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    df[features], df[target], test_size=0.2, random_state=42)\n"
            "model = LinearRegression().fit(X_train, y_train)\n"
            "print(f'R² = {model.score(X_test, y_test):.3f}')"
        ),
    },
    "income": {
        "fetcher": fetch_income_data,
        "description": "Income and economic inequality indicators",
        "suggested_target": "gdp_per_capita",
        "suggested_features": [
            "unemployment_rate_pct", "inflation_rate_pct", "gdp_growth_rate_pct",
            "labor_force_participation_pct", "gini_index",
        ],
        "regression_example": (
            "target = 'gdp_per_capita'\n"
            "features = ['unemployment_rate_pct', 'inflation_rate_pct',\n"
            "            'gdp_growth_rate_pct', 'labor_force_participation_pct']\n"
            "features = [f for f in features if f in df.columns]\n"
            "from sklearn.ensemble import GradientBoostingRegressor\n"
            "from sklearn.model_selection import train_test_split\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    df[features], df[target], test_size=0.2, random_state=42)\n"
            "model = GradientBoostingRegressor(random_state=42).fit(X_train, y_train)\n"
            "print(f'R² = {model.score(X_test, y_test):.3f}')"
        ),
    },
    "medical": {
        "fetcher": fetch_medical_data,
        "description": "Health and medical indicators",
        "suggested_target": "disease_progression_score",
        "suggested_features": ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"],
        "regression_example": (
            "target = 'disease_progression_score'\n"
            "features = [c for c in df.columns if c != target]\n"
            "from sklearn.linear_model import Ridge\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.model_selection import cross_val_score\n"
            "pipe = make_pipeline(StandardScaler(), Ridge())\n"
            "scores = cross_val_score(pipe, df[features], df[target], cv=5,\n"
            "                        scoring='r2')\n"
            "print(f'CV R² = {scores.mean():.3f} ± {scores.std():.3f}')"
        ),
    },
    "economic": {
        "fetcher": fetch_economic_data,
        "description": "Macroeconomic time-series indicators",
        "suggested_target": "real_gdp",
        "suggested_features": [
            "real_consumption", "real_investment", "real_govt_spending",
            "money_supply_m1", "unemployment_rate_pct", "inflation_rate_pct",
        ],
        "regression_example": (
            "target = 'real_gdp'\n"
            "features = ['real_consumption', 'real_investment',\n"
            "            'unemployment_rate_pct', 'inflation_rate_pct']\n"
            "features = [f for f in features if f in df.columns]\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.model_selection import train_test_split\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    df[features], df[target], test_size=0.2, random_state=42)\n"
            "model = LinearRegression().fit(X_train, y_train)\n"
            "print(f'R² = {model.score(X_test, y_test):.3f}')"
        ),
    },
    "flight": {
        "fetcher": fetch_flight_data,
        "description": "Live/synthetic aircraft telemetry (OpenSky Network)",
        "suggested_target": "baro_altitude",
        "suggested_features": [
            "velocity", "true_track", "vertical_rate",
            "longitude", "latitude", "on_ground",
        ],
        "regression_example": (
            "target = 'baro_altitude'\n"
            "features = ['velocity', 'true_track', 'vertical_rate',\n"
            "            'longitude', 'latitude', 'on_ground']\n"
            "from sklearn.ensemble import RandomForestRegressor\n"
            "from sklearn.model_selection import train_test_split\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    df[features], df[target], test_size=0.2, random_state=42)\n"
            "model = RandomForestRegressor(n_estimators=100, random_state=42)\n"
            "model.fit(X_train, y_train)\n"
            "print(f'R² = {model.score(X_test, y_test):.3f}')"
        ),
    },
    "population": {
        "fetcher": fetch_population_data,
        "description": "Population and demographic indicators",
        "suggested_target": "population_growth_rate_pct",
        "suggested_features": [
            "fertility_rate", "urban_population_pct", "gdp_per_capita",
            "life_expectancy", "pop_over_65_pct", "pop_under_15_pct",
        ],
        "regression_example": (
            "target = 'population_growth_rate_pct'\n"
            "features = ['fertility_rate', 'urban_population_pct',\n"
            "            'gdp_per_capita', 'life_expectancy']\n"
            "features = [f for f in features if f in df.columns]\n"
            "from sklearn.linear_model import ElasticNet\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.model_selection import cross_val_score\n"
            "pipe = make_pipeline(StandardScaler(), ElasticNet())\n"
            "scores = cross_val_score(pipe, df[features], df[target], cv=5)\n"
            "print(f'CV R² = {scores.mean():.3f}')"
        ),
    },
}


def collect_dataset(name: str) -> dict:
    """Fetch, preprocess, and summarise one dataset. Returns a result dict."""
    entry = DATASET_REGISTRY.get(name.lower())
    if entry is None:
        return {
            "error": (
                f"Unknown dataset '{name}'. "
                f"Available: {list(DATASET_REGISTRY)}"
            )
        }

    raw_df, source = entry["fetcher"]()
    if raw_df is None or raw_df.empty:
        return {"error": f"No data retrieved for '{name}' from any source."}

    processed_df = preprocess_for_regression(raw_df)

    present_features = [
        f for f in entry["suggested_features"] if f in processed_df.columns
    ]
    present_target = (
        entry["suggested_target"]
        if entry["suggested_target"] in processed_df.columns
        else (processed_df.columns[-1] if len(processed_df.columns) else "N/A")
    )

    return {
        "name": name,
        "description": entry["description"],
        "data_source": source,
        "raw_shape": list(raw_df.shape),
        "processed_shape": list(processed_df.shape),
        "columns": list(processed_df.columns),
        "suggested_target": present_target,
        "suggested_features": present_features,
        "regression_example": entry["regression_example"],
        "null_pct_after_preprocessing": {
            col: round(processed_df[col].isnull().mean() * 100, 1)
            for col in processed_df.columns
        },
        "stats": processed_df.describe().round(3).to_dict(),
        "sample_csv": processed_df.head(10).to_csv(index=False),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Agent setup
# ---------------------------------------------------------------------------

client = OpenAI(
    base_url="",   # ASI:One endpoint (e.g. https://api.asi1.ai/v1)
    api_key="",    # Your ASI:One API key
)

agent = Agent(
    name="public-data-collector",
    seed="public_data_collector_uagent_seed_v1",
    port=8002,
    mailbox=True,
    publish_agent_details=True,
)

protocol = Protocol(spec=chat_protocol_spec)

_SYSTEM_PROMPT = """
You are the **Public Data Collector Agent**. You fetch and preprocess real public
datasets for regression analysis, returning clean pandas DataFrames.

## Available datasets

| Name       | Description                                          | Suggested target              |
|------------|------------------------------------------------------|-------------------------------|
| housing    | Housing market indicators                            | median_house_value            |
| income     | Income & economic inequality                         | gdp_per_capita                |
| medical    | Health indicators / patient clinical data            | disease_progression_score     |
| economic   | Macroeconomic time-series (GDP, CPI, unemployment)   | real_gdp                      |
| flight     | Aircraft telemetry (altitude, velocity, heading)     | baro_altitude                 |
| population | Demographic indicators (fertility, urbanisation)     | population_growth_rate_pct    |

## Preprocessing applied automatically
- Categorical columns with ≤ 20 unique values → one-hot encoded
- Categorical columns with > 20 unique values → dropped
- Columns with > 50 % missing values → dropped
- Remaining NaN → filled with column median

## Your job
1. Report which dataset(s) were collected and from which source (live API or offline fallback)
2. Show the DataFrame shape before and after preprocessing
3. List column names and suggested target / features
4. Provide a scikit-learn code snippet for regression
5. Show the CSV preview

Use clear markdown with headers and code blocks.
"""


def _identify_datasets(user_text: str) -> list:
    """Use LLM to map user intent to dataset names."""
    try:
        r = client.chat.completions.create(
            model="asi1",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return ONLY a JSON array of dataset names the user wants. "
                        "Valid values: housing, income, medical, economic, flight, population. "
                        "If the request is general / unclear, return all six. "
                        'Example output: ["medical", "income"]'
                    ),
                },
                {"role": "user", "content": user_text},
            ],
            max_tokens=80,
        )
        return json.loads(r.choices[0].message.content.strip())
    except Exception:
        return list(DATASET_REGISTRY.keys())


@protocol.on_message(ChatMessage)
async def handle_message(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(timestamp=datetime.now(), acknowledged_msg_id=msg.msg_id),
    )

    text = "".join(
        item.text for item in msg.content if isinstance(item, TextContent)
    )
    ctx.logger.info(f"Request: {text}")

    response_text = "Something went wrong while collecting data. Please try again."
    try:
        requested = _identify_datasets(text)
        ctx.logger.info(f"Collecting: {requested}")

        results = {}
        for name in requested:
            ctx.logger.info(f"  → {name} ...")
            results[name] = collect_dataset(name)

        # Compact summary for LLM context
        summary = json.dumps(
            {
                k: {
                    "processed_shape": v.get("processed_shape"),
                    "columns": v.get("columns"),
                    "data_source": v.get("data_source"),
                    "suggested_target": v.get("suggested_target"),
                    "suggested_features": v.get("suggested_features"),
                    "error": v.get("error"),
                }
                for k, v in results.items()
            },
            indent=2,
        )

        csv_block = "\n\n".join(
            f"### {k.upper()} — first 10 rows\n```csv\n{v['sample_csv']}\n```"
            for k, v in results.items()
            if not v.get("error") and v.get("sample_csv")
        )

        code_block = "\n\n".join(
            f"### {k.upper()} — regression starter\n```python\n{v['regression_example']}\n```"
            for k, v in results.items()
            if not v.get("error") and v.get("regression_example")
        )

        final = client.chat.completions.create(
            model="asi1",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User request: {text}\n\n"
                        f"Collection results (JSON):\n{summary}\n\n"
                        f"CSV previews:\n{csv_block[:3000]}\n\n"
                        f"Regression examples:\n{code_block[:2000]}"
                    ),
                },
            ],
            max_tokens=2048,
        )
        response_text = final.choices[0].message.content

    except Exception as exc:
        ctx.logger.exception("Error in handle_message")
        response_text = f"Error: {exc}"

    await ctx.send(
        sender,
        ChatMessage(
            timestamp=datetime.utcnow(),
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=response_text),
                EndSessionContent(type="end-session"),
            ],
        ),
    )


@protocol.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    pass


agent.include(protocol, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
