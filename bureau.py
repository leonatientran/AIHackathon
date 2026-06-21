"""
bureau.py — Run the whole robustness-checker pipeline in ONE process.

For demos this is far easier than launching three terminals and pasting
addresses. The Bureau wires the agents together on a shared event loop; we
resolve their addresses programmatically so no manual copy-paste is needed.

    python bureau.py
"""

import asyncio

from uagents import Bureau, Agent, Context

from models import EstimationRequest, BaselineEstimate, RobustnessReport
from panel import build_panel, panel_to_json, panel_from_json, panel_arrays
from econ import simple_slope, robustness_battery
from robustness_agent import _format_report

# --- define the three agents (no network endpoints needed inside a Bureau) ---
data_agent = Agent(name="data_agent", seed="robustness_data_agent_seed_v1")
estimation_agent = Agent(name="estimation_agent", seed="robustness_estimation_agent_seed_v1")
robustness_agent = Agent(name="robustness_agent", seed="robustness_check_agent_seed_v1")

QUESTION = "What is the price-rent elasticity of home values across US metros?"


@data_agent.on_event("startup")
async def kickoff(ctx: Context):
    await asyncio.sleep(1)
    ctx.logger.info("Fetching Zillow ZHVI + ZORI panel...")
    panel = build_panel()
    meta = panel["meta"]
    ctx.logger.info(
        f"Panel: {meta['n']} obs, {len(meta['metros'])} metros, "
        f"{meta['date_min']}..{meta['date_max']}"
    )
    await ctx.send(
        estimation_agent.address,
        EstimationRequest(panel_json=panel_to_json(panel), question=QUESTION),
    )


@estimation_agent.on_message(model=EstimationRequest)
async def estimate(ctx: Context, sender: str, msg: EstimationRequest):
    y, x, groups, period, metros = panel_arrays(panel_from_json(msg.panel_json))
    beta, se = simple_slope(y, x, robust=True)
    ctx.logger.info(f"Baseline elasticity = {beta:.3f} (SE {se:.3f})")
    await ctx.send(
        robustness_agent.address,
        BaselineEstimate(
            panel_json=msg.panel_json,
            question=msg.question,
            coefficient=float(beta),
            std_error=float(se),
            spec="pooled_ols_log_value_on_log_rent_HC1",
        ),
    )


@robustness_agent.on_message(model=BaselineEstimate)
async def check(ctx: Context, sender: str, msg: BaselineEstimate):
    y, x, groups, period, metros = panel_arrays(panel_from_json(msg.panel_json))
    specs, summary = robustness_battery(y, x, groups, time_index=period, seed=0)
    ctx.logger.info("\n" + _format_report(msg.question, msg.coefficient, specs, summary))


bureau = Bureau()
bureau.add(data_agent)
bureau.add(estimation_agent)
bureau.add(robustness_agent)

if __name__ == "__main__":
    bureau.run()
