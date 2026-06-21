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

robustness_agent = Agent(
    name="robustness_agent",
    port=8002,
    seed="robustness_check_agent_seed_v1",
    endpoint=["http://127.0.0.1:8002/submit"],
)

print(f"\n--> ROBUSTNESS agent address (paste into estimation_agent): {robustness_agent.address}\n")


def _format_report(question, baseline, specs, summary) -> str:
    lines = [
        "ROBUSTNESS CHECK",
        f"Question: {question}",
        f"Baseline coefficient: {baseline:.3f}",
        "",
        "Specifications:",
    ]
    for s in specs:
        flag = "ok " if s["significant"] else "ns "
        lines.append(f"  [{flag}] {s['spec']:<22} coef={s['coef']:+.3f}  ({s['note']})")
    lines += [
        "",
        f"Fixed-effects survives: {summary['fe_survives']}",
        f"Sign consistent across specs: {summary['sign_consistent']}",
        f"Significant in {summary['significant_share']*100:.0f}% of specs",
        f"Coefficient range: [{summary['coef_min']:.3f}, {summary['coef_max']:.3f}]",
        f"Permutation placebo p-value: {summary['permutation_p']:.3f}",
        f"ROBUSTNESS SCORE: {summary['robustness_score']}/100",
    ]
    verdict = (
        "ROBUST" if summary["robustness_score"] >= 75
        else "FRAGILE" if summary["robustness_score"] >= 50
        else "NOT ROBUST (likely confounded)"
    )
    lines.append(f"VERDICT: {verdict}")
    return "\n".join(lines)


@robustness_agent.on_message(model=BaselineEstimate)
async def check(ctx: Context, sender: str, msg: BaselineEstimate):
    ctx.logger.info(
        f"Received baseline {msg.coefficient:.3f} for: {msg.question}. Running battery..."
    )
    panel = panel_from_json(msg.panel_json)
    y, x, groups, period, metros = panel_arrays(panel)

    specs, summary = robustness_battery(y, x, groups, time_index=period, seed=0)
    report_text = _format_report(msg.question, msg.coefficient, specs, summary)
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
