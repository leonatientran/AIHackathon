"""
estimation_agent.py — Stage 2 of the robustness checker.

Receives the panel, runs the BASELINE specification (pooled OLS of log home
value on log rent), and forwards the point estimate plus the panel to the
robustness agent.

Run locally. Paste the robustness agent's printed address into ROBUSTNESS_ADDRESS.
"""

from uagents import Agent, Context

from models import EstimationRequest, BaselineEstimate
from panel import panel_from_json, panel_arrays
from econ import simple_slope

ROBUSTNESS_ADDRESS = "agent1..."

estimation_agent = Agent(
    name="estimation_agent",
    port=8001,
    seed="robustness_estimation_agent_seed_v1",
    endpoint=["http://127.0.0.1:8001/submit"],
)

print(f"\n--> ESTIMATION agent address (paste into data_agent): {estimation_agent.address}\n")


@estimation_agent.on_message(model=EstimationRequest)
async def estimate(ctx: Context, sender: str, msg: EstimationRequest):
    ctx.logger.info(f"Received estimation request: {msg.question}")
    panel = panel_from_json(msg.panel_json)
    y, x, groups, period, metros = panel_arrays(panel)

    # Baseline spec: pooled OLS, log(value) ~ log(rent), HC1 robust SE.
    beta, se = simple_slope(y, x, robust=True)
    ctx.logger.info(f"Baseline price-rent elasticity: {beta:.3f} (SE {se:.3f})")

    await ctx.send(
        ROBUSTNESS_ADDRESS,
        BaselineEstimate(
            panel_json=msg.panel_json,
            question=msg.question,
            coefficient=float(beta),
            std_error=float(se),
            spec="pooled_ols_log_value_on_log_rent_HC1",
        ),
    )
    ctx.logger.info("Forwarded baseline estimate to robustness agent.")


if __name__ == "__main__":
    estimation_agent.run()
