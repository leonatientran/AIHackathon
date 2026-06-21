"""
robustness_agent.py — Stage 3 of the robustness checker (recode of valuator_agent).

Receives the baseline estimate and the panel, then re-runs the estimate under a
battery of perturbations (metro fixed effects, time-window splits, outlier
trimming, jackknife-by-metro, and a permutation placebo). Reports how stable the
coefficient is and an overall robustness score.
"""

import json

from uagents import Agent, Context

from models import BaselineEstimate, RobustnessReport
from panel import panel_from_json, panel_arrays
from econ import robustness_battery
from report import format_report

robustness_agent = Agent(
    name="robustness_agent",
    port=8002,
    seed="robustness_check_agent_seed_v1",
    endpoint=["http://127.0.0.1:8002/submit"],
)

print(f"\n--> ROBUSTNESS agent address (paste into estimation_agent): {robustness_agent.address}\n")


@robustness_agent.on_message(model=BaselineEstimate)
async def check(ctx: Context, sender: str, msg: BaselineEstimate):
    ctx.logger.info(
        f"Received baseline {msg.coefficient:.3f} for: {msg.question}. Running battery..."
    )
    panel = panel_from_json(msg.panel_json)
    y, x, groups, period, metros = panel_arrays(panel)

    specs, summary = robustness_battery(y, x, groups, time_index=period, seed=0)
    report_text = format_report(msg.question, msg.coefficient, specs, summary)
    ctx.logger.info("\n" + report_text)

    # If a coordinator is listening, this is where you'd ctx.send the report.
    _ = RobustnessReport(
        question=msg.question,
        baseline_coef=msg.coefficient,
        robustness_score=summary["robustness_score"],
        fe_survives=summary["fe_survives"],
        sign_consistent=summary["sign_consistent"],
        specs_json=json.dumps(specs),
        summary_text=report_text,
    )


if __name__ == "__main__":
    robustness_agent.run()
