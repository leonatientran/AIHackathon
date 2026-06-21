"""
report.py — Formats a robustness report as readable text.

Kept separate from any agent module so it can be imported without constructing
a uAgent (which would otherwise try to grab an event loop at import time).
"""


def format_report(question, baseline, specs, summary) -> str:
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
