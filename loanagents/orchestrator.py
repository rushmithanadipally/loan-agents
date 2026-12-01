"""Runs the agents in order and returns a report. Stops early when documents are missing."""
import json
from pathlib import Path

from .agents import Case, DecisionAgent, DocumentReviewAgent, IncomeAgent, RiskAgent
from .llm import get_llm


def process_application(folder: str, llm=None) -> dict:
    llm = llm or get_llm()
    case = Case(folder=Path(folder))
    if not case.folder.exists():
        raise FileNotFoundError(f"Application folder not found: {folder}")
    DocumentReviewAgent().run(case)
    if not any(f.status == "missing" for f in case.findings):
        IncomeAgent().run(case)
        RiskAgent().run(case)
    DecisionAgent(llm).run(case)
    return {
        "applicant": case.application.get("applicant", case.folder.name),
        "recommendation": case.metrics["recommendation"],
        "rationale": case.metrics["rationale"],
        "metrics": {k: v for k, v in case.metrics.items() if k not in {"rationale", "recommendation"}},
        "trace": [{"agent": f.agent, "status": f.status, "message": f.message} for f in case.findings],
    }


def report_text(report: dict) -> str:
    return json.dumps(report, indent=2)
