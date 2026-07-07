"""
arbitration/score_fix.py

Pure deterministic arbitration scoring for GenesisOS.
NO LLM calls. NO network calls except reading arbitration/config.yaml from disk.
Weights and thresholds are loaded exclusively from arbitration/config.yaml —
never hardcode w1/w2/w3/threshold/latency_budget_ms anywhere else.
"""

import os
import re
import yaml
from typing import TypedDict, List, Literal

from radon.complexity import cc_visit
from radon.exceptions import SyntaxError as RadonSyntaxError

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

Severity = Literal["critical", "high", "medium", "low", "info"]

SEVERITY_WEIGHTS = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "info": 0,
}


class QAFinding(TypedDict):
    file: str
    line: int
    severity: Severity
    category: str
    description: str


class PullRequest(TypedDict):
    diff: str
    findings: List[QAFinding]


class ArbitrationScore(TypedDict):
    complexity_delta: float
    lint_severity_score: float
    latency_overage_ms: float
    weighted_score: float
    threshold: float
    decision: Literal["commit", "escalate_to_pm"]


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    required_keys = {"w1", "w2", "w3", "threshold", "latency_budget_ms"}
    missing = required_keys - config.keys()
    if missing:
        raise ValueError(f"arbitration/config.yaml missing required keys: {missing}")
    return config


def _extract_added_lines(diff: str) -> str:
    """Extract added lines (prefixed with '+', excluding '+++' file headers) from a unified diff."""
    added_lines = []
    for line in diff.splitlines():
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            added_lines.append(line[1:])
    return "\n".join(added_lines)


def _compute_complexity_delta(diff: str) -> float:
    """
    Compute cyclomatic complexity of added lines using radon.
    Attempts to parse the added-lines block as standalone Python; if it is not
    syntactically valid on its own (common for partial diffs), falls back to
    counting complexity-relevant keywords as a conservative approximation.
    """
    added_source = _extract_added_lines(diff)
    if not added_source.strip():
        return 0.0

    try:
        blocks = cc_visit(added_source)
        return float(sum(block.complexity for block in blocks))
    except (RadonSyntaxError, SyntaxError):
        pass

    keywords = (
        r"\b(if|elif|else|for|while|except|with|and|or|assert|case)\b"
    )
    matches = re.findall(keywords, added_source)
    return float(len(matches))


def _compute_lint_severity_score(findings: List[QAFinding]) -> float:
    return float(sum(SEVERITY_WEIGHTS.get(f["severity"], 0) for f in findings))


def score_and_decide(
    qa_finding: PullRequest,
    pull_request: PullRequest,
    measured_latency_ms: float,
) -> ArbitrationScore:
    """
    Deterministic arbitration scoring. No LLM calls, no network calls
    (except the local config.yaml read performed here).

    qa_finding and pull_request are both expected to carry 'diff' and 'findings'
    keys in practice; findings are read from pull_request['findings'] as the
    canonical source, per the PullRequest/QAFinding contract.
    """
    config = _load_config()
    w1 = config["w1"]
    w2 = config["w2"]
    w3 = config["w3"]
    threshold = config["threshold"]
    latency_budget_ms = config["latency_budget_ms"]

    diff = pull_request.get("diff", "")
    findings = pull_request.get("findings", [])

    complexity_delta = _compute_complexity_delta(diff)
    lint_severity_score = _compute_lint_severity_score(findings)
    latency_overage_ms = max(0.0, measured_latency_ms - latency_budget_ms)

    weighted_score = (
        (w1 * complexity_delta)
        + (w2 * lint_severity_score)
        + (w3 * latency_overage_ms)
    )

    decision: Literal["commit", "escalate_to_pm"] = (
        "commit" if weighted_score < threshold else "escalate_to_pm"
    )

    return ArbitrationScore(
        complexity_delta=complexity_delta,
        lint_severity_score=lint_severity_score,
        latency_overage_ms=latency_overage_ms,
        weighted_score=weighted_score,
        threshold=threshold,
        decision=decision,
    )


if __name__ == "__main__":

    def test_clean_pr_commits():
        pr: PullRequest = {
            "diff": "+++ b/app.py\n+def add(a, b):\n+    return a + b\n",
            "findings": [],
        }
        result = score_and_decide(pr, pr, measured_latency_ms=500.0)
        assert result["decision"] == "commit", f"expected commit, got {result}"
        assert result["weighted_score"] < result["threshold"]
        print("test_clean_pr_commits PASSED:", result)

    def test_high_severity_pr_escalates():
        pr: PullRequest = {
            "diff": (
                "+++ b/app.py\n"
                "+def risky(a, b, c):\n"
                "+    if a:\n"
                "+        if b:\n"
                "+            if c:\n"
                "+                return 1\n"
                "+    return 0\n"
            ),
            "findings": [
                {
                    "file": "app.py",
                    "line": 2,
                    "severity": "critical",
                    "category": "security",
                    "description": "unvalidated input reaches eval sink",
                },
                {
                    "file": "app.py",
                    "line": 4,
                    "severity": "high",
                    "category": "correctness",
                    "description": "unhandled null branch",
                },
            ],
        }
        result = score_and_decide(pr, pr, measured_latency_ms=500.0)
        assert result["decision"] == "escalate_to_pm", f"expected escalate_to_pm, got {result}"
        print("test_high_severity_pr_escalates PASSED:", result)

    def test_borderline_at_exactly_threshold():
        # Decision rule is strictly "commit if weighted_score < threshold".
        # A weighted_score exactly equal to threshold therefore does NOT commit —
        # it escalates. This test pins that exact boundary behavior so the
        # strictly-less-than semantics never silently drift.
        config = _load_config()
        threshold = config["threshold"]
        w2 = config["w2"]

        # Construct findings whose lint_severity_score * w2 lands exactly on threshold,
        # with zero complexity delta and zero latency overage.
        target_lint_score = threshold / w2
        assert target_lint_score == int(target_lint_score), (
            "config weights do not divide evenly for this test; adjust test construction"
        )
        num_medium_findings = int(target_lint_score / SEVERITY_WEIGHTS["medium"])
        remainder = int(target_lint_score) - (num_medium_findings * SEVERITY_WEIGHTS["medium"])

        findings: List[QAFinding] = [
            {
                "file": "app.py",
                "line": i + 1,
                "severity": "medium",
                "category": "style",
                "description": "minor issue",
            }
            for i in range(num_medium_findings)
        ]
        for i in range(remainder):
            findings.append(
                {
                    "file": "app.py",
                    "line": 100 + i,
                    "severity": "low",
                    "category": "style",
                    "description": "trivial issue",
                }
            )

        pr: PullRequest = {"diff": "+++ b/app.py\n", "findings": findings}
        result = score_and_decide(pr, pr, measured_latency_ms=0.0)
        assert result["weighted_score"] == threshold, (
            f"test setup did not land exactly on threshold: {result}"
        )
        assert result["decision"] == "escalate_to_pm", (
            f"expected escalate_to_pm at exactly threshold (strictly-less-than rule), got {result}"
        )
        print("test_borderline_at_exactly_threshold PASSED:", result)

    test_clean_pr_commits()
    test_high_severity_pr_escalates()
    test_borderline_at_exactly_threshold()
    print("All arbitration/score_fix.py unit tests passed.")