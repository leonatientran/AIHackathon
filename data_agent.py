"""
data_agent.py — Stage 1 of the robustness checker (recode of zillow_agent).

Fetches a real multi-metro housing panel from Zillow Research and sends it to
the estimation agent to kick off the pipeline:

    data_agent  --EstimationRequest-->  estimation_agent  --BaselineEstimate-->  robustness_agent

Run locally. Paste the estimation agent's printed address into ESTIMATION_ADDRESS.
"""

import asyncio

from uagents import Agent, Context

from models import EstimationRequest
from panel import build_panel, panel_to_json

# Printed by estimation_agent.py on startup. (Not needed if you run via bureau.py.)
ESTIMATION_ADDRESS = "agent1..."

QUESTION = "What is the price-rent elasticity of home values across US metros?"

data_agent = Agent(
    name="data_agent",
    port=8000,
    seed="robustness_data_agent_seed_v1",
    endpoint=["http://127.0.0.1:8000/submit"],
)


@data_agent.on_event("startup")
async def kickoff(ctx: Context):
    await asyncio.sleep(2)
    ctx.logger.info("Fetching Zillow ZHVI + ZORI panel across metros...")
    try:
        panel = build_panel()
    except Exception as e:  # noqa: BLE001
        ctx.logger.exception(f"Failed to build panel: {e}")
        return

    meta = panel["meta"]
    ctx.logger.info(
        f"Panel built: {meta['n']} obs across {len(meta['metros'])} metros "
        f"({meta['date_min']} to {meta['date_max']})."
    )
    await ctx.send(
        ESTIMATION_ADDRESS,
        EstimationRequest(panel_json=panel_to_json(panel), question=QUESTION),
    )
    ctx.logger.info("Sent panel to estimation agent.")


if __name__ == "__main__":
    data_agent.run()
