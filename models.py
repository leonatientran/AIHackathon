from uagents import Model


# ── Robustness-checker pipeline models ──────────────────────────────────────
class EstimationRequest(Model):
    """data_agent -> estimation_agent: the panel plus the spec to estimate."""
    panel_json: str
    question: str


class BaselineEstimate(Model):
    """estimation_agent -> robustness_agent: baseline coefficient + the panel."""
    panel_json: str
    question: str
    coefficient: float
    std_error: float
    spec: str


class RobustnessReport(Model):
    """robustness_agent -> coordinator/log: the verdict."""
    question: str
    baseline_coef: float
    robustness_score: float
    fe_survives: bool
    sign_consistent: bool
    specs_json: str
    summary_text: str
