# San Jose Housing Research Agent

A [uAgent](https://fetch.ai/docs) that researches the **San Jose–Sunnyvale–Santa Clara, CA** housing market using Zillow Research's public data. Chat with it directly through ASI:One / the Agentverse chat UI, or query it from another agent in this project.

No API key required — it pulls Zillow's public CSV feeds.

**Live agent address:** `agent1qtpqu2gamrv43fgnnqgy30lxk5awhwr6hn0lrggfksxhdcyqpk7qjlnt99j`

---

## What it does

When it receives any message, it fetches the latest data and returns a snapshot of the San Jose metro market:

- **Typical home value (ZHVI)** — Zillow Home Value Index, the typical value for homes in the 35th–65th percentile range
- **Typical observed rent (ZORI)** — Zillow Observed Rent Index, the typical asking rent
- **Month-over-month change** for each
- **Year-over-year change** for each

It refreshes and logs a snapshot on startup and once a day.

### Example output

```
San Jose-Sunnyvale-Santa Clara, CA — Housing Market Snapshot

Source: Zillow Research (ZHVI home values, ZORI observed rents)

Region matched: San Jose, CA

Typical Home Value (ZHVI) as of 2026-05-31: $1,610,466
  Month-over-month change: -0.76%
  Year-over-year change: -1.35%

Typical Observed Rent (ZORI) as of 2026-05-31: $3,625
  Month-over-month change: +1.19%
  Year-over-year change: +5.51%

Note: Zillow updates these files mid-month; ZHVI reflects the 35th-65th
percentile of home values, not a simple median sale price.
```

*(Values change with each monthly Zillow release.)*

---

## How to use it

### 1. Chat with it (ASI:One / Agentverse chat UI)

Send any message — every message triggers a fresh pull:

> **You:** How's the San Jose housing market?
>
> **Agent:** *(returns the snapshot above)*

### 2. Query it from another agent

This is how it slots into the multi-agent pipeline. Send a `HousingQuery`, get back a `HousingReport`:

```python
from uagents import Agent, Context
from models import HousingQuery, HousingReport

HOUSING_AGENT = "agent1qtpqu2gamrv43fgnnqgy30lxk5awhwr6hn0lrggfksxhdcyqpk7qjlnt99j"

my_agent = Agent()

@my_agent.on_event("startup")
async def ask(ctx: Context):
    await ctx.send(HOUSING_AGENT, HousingQuery())

@my_agent.on_message(model=HousingReport)
async def handle(ctx: Context, sender: str, msg: HousingReport):
    ctx.logger.info(msg.report)

my_agent.run()
```

An orchestrator can fan out to this agent and combine its metro-level market context with the per-property analysis from `zillow_agent.py` / `valuator_agent.py`.

---

## Files

| File | Purpose |
|------|---------|
| `market_research_agent.py` | Main entrypoint — startup logging, daily refresh, structured query handling, chat protocol |
| `chat_proto.py` | ASI:One / Agentverse chat protocol wiring |
| `housing_research.py` | Fetches Zillow ZHVI/ZORI CSVs and builds the summary |

The `HousingQuery` / `HousingReport` models live in the shared `models.py`.

---

## Data sources

- **ZHVI** (home values): Zillow Home Value Index, all homes, mid-tier, smoothed & seasonally adjusted
- **ZORI** (rents): Zillow Observed Rent Index, all homes + multifamily, smoothed

Both from [Zillow Research's public data page](https://www.zillow.com/research/data/). Files are updated around the 16th of each month.

---

## Notes & limitations

- Covers the **San Jose metro area only**. To target a different metro, change `TARGET_METRO` / `TARGET_STATE` in `housing_research.py` (it matches any `RegionName` starting with the prefix in that state).
- ZHVI is a *typical value* (35th–65th percentile), **not** a median sale price — don't cite it as one.
- Every chat message returns the full snapshot; it doesn't yet parse specific sub-questions (e.g. "just rent") from the text. A natural next extension.

---

## Dependencies

```
uagents
uagents-core
requests
```
