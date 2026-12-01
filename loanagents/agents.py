"""Specialist agents. Each takes the shared case state, does one job, and records a Finding.

Agents are intentionally narrow: document review, income verification, risk, decision.
Rules come from the lending policy; arithmetic comes from tools.py; the LLM is used only
for language (explanations and chat), not for the numbers or the decision logic.
"""
from dataclasses import dataclass, field
from pathlib import Path

from . import prompts, tools

REQUIRED_DOCS = {
    "application": "application.txt",
    "pay stub": "paystub.txt",
    "bank statement": "bank_statement.txt",
    "government ID": "id.txt",
}


@dataclass
class Finding:
    agent: str
    status: str  # "pass", "refer", "fail", "missing"
    message: str


@dataclass
class Case:
    folder: Path
    application: dict = field(default_factory=dict)
    paystub: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def add(self, agent: str, status: str, message: str) -> None:
        self.findings.append(Finding(agent, status, message))


class DocumentReviewAgent:
    name = "document_review"

    def run(self, case: Case) -> None:
        missing = [label for label, fn in REQUIRED_DOCS.items() if not (case.folder / fn).exists()]
        if (case.folder / "application.txt").exists():
            case.application = tools.parse_kv((case.folder / "application.txt").read_text())
            if case.application.get("signed", "").lower() != "yes":
                missing.append("signature on application")
        if (case.folder / "paystub.txt").exists():
            case.paystub = tools.parse_kv((case.folder / "paystub.txt").read_text())
        if missing:
            case.add(self.name, "missing", "Missing required items: " + ", ".join(missing) + ".")
        else:
            case.add(self.name, "pass", "All four required documents are present and the application is signed.")


class IncomeAgent:
    name = "income_verification"

    def run(self, case: Case) -> None:
        stated = tools.to_number(case.application.get("stated monthly gross income"))
        verified = tools.to_number(case.paystub.get("monthly gross income"))
        if stated is None or verified is None:
            case.add(self.name, "missing", "Could not compare stated income to the pay stub.")
            return
        case.metrics["verified_monthly_income"] = verified
        gap = abs(stated - verified) / verified * 100
        case.metrics["income_gap_pct"] = round(gap, 1)
        if gap <= 10:
            case.add(self.name, "pass", f"Stated income {stated:.0f} matches pay stub {verified:.0f} (gap {gap:.1f}%).")
        else:
            case.add(self.name, "refer", f"Stated income {stated:.0f} differs from pay stub {verified:.0f} by {gap:.1f}%, above the 10% limit.")


class RiskAgent:
    name = "risk"

    def run(self, case: Case) -> None:
        a = case.application
        income = case.metrics.get("verified_monthly_income")
        amount = tools.to_number(a.get("loan amount"))
        months = tools.to_number(a.get("term months"))
        rate = tools.to_number(a.get("annual interest rate percent"))
        debt = tools.to_number(a.get("monthly debt payments"))
        score = tools.to_number(a.get("credit score"))
        if None in (income, amount, months, rate, debt, score):
            case.add(self.name, "missing", "Not enough data to assess risk.")
            return
        payment = tools.monthly_payment(amount, rate, int(months))
        ratio = tools.dti(debt, payment, income)
        case.metrics.update(new_payment=payment, dti_pct=ratio, credit_score=score, loan_amount=amount)

        if score < 620:
            case.add(self.name, "fail", f"Credit score {score:.0f} is below the 620 minimum.")
        elif score < 660:
            case.add(self.name, "refer", f"Credit score {score:.0f} is in the 620 to 659 referral band.")
        else:
            case.add(self.name, "pass", f"Credit score {score:.0f} meets the requirement.")

        if ratio > 43:
            case.add(self.name, "fail", f"DTI {ratio}% (new payment {payment:.2f}) exceeds the 43% maximum.")
        elif ratio >= 36:
            case.add(self.name, "refer", f"DTI {ratio}% (new payment {payment:.2f}) is in the 36 to 43% referral band.")
        else:
            case.add(self.name, "pass", f"DTI {ratio}% (new payment {payment:.2f}) is under 36%.")

        cap = min(0.4 * income * 12, 50000)
        if amount > cap:
            case.add(self.name, "fail", f"Loan {amount:.0f} exceeds the cap of {cap:.0f} (40% of annual income, max 50,000).")
        else:
            case.add(self.name, "pass", f"Loan {amount:.0f} is within the cap of {cap:.0f}.")


class DecisionAgent:
    name = "decision"

    def __init__(self, llm):
        self.llm = llm

    def run(self, case: Case) -> str:
        statuses = {f.status for f in case.findings}
        if "missing" in statuses:
            rec = "incomplete"
        elif "fail" in statuses:
            rec = "decline"
        elif "refer" in statuses:
            rec = "refer to underwriter"
        else:
            rec = "approve"
        case.metrics["recommendation"] = rec
        findings = "\n".join(f"- {f.message}" for f in case.findings)
        case.metrics["rationale"] = self.llm.complete(
            prompts.RATIONALE_SYSTEM, prompts.RATIONALE_USER.format(findings=findings, recommendation=rec)
        )
        case.add(self.name, "pass", f"Recommendation: {rec}. A human underwriter makes the final decision.")
        return rec
