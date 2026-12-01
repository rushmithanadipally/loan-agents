"""MCP (Model Context Protocol) server.

Exposes the loan system as tools any MCP client (for example Claude Desktop) can call.
Requires the optional `mcp` package:  pip install mcp
Run (stdio transport):  python -m loanagents.mcp_server
"""
from pathlib import Path

from .chatbot import ApplicantChatbot, POLICY_DIR
from .orchestrator import process_application
from .tools import dti, monthly_payment

APPLICANTS = Path(__file__).resolve().parent.parent / "data" / "applicants"


def _folder(name: str) -> str:
    path = (APPLICANTS / name).resolve()
    if APPLICANTS.resolve() not in path.parents:  # block path traversal like "../.."
        raise ValueError("Unknown applicant")
    return str(path)


def list_applicants() -> list[str]:
    """List applicant case folders available for review."""
    return sorted(p.name for p in APPLICANTS.iterdir() if p.is_dir())


def review_application(applicant: str) -> dict:
    """Run the agent pipeline on an applicant and return the recommendation and trace."""
    return process_application(_folder(applicant))


def ask_about_application(applicant: str, question: str) -> str:
    """Answer a question about an applicant's case or the lending policy, with citations."""
    return ApplicantChatbot(_folder(applicant)).ask(question)


def calculate_payment_and_dti(principal: float, annual_rate_pct: float, months: int,
                              monthly_debt: float, monthly_income: float) -> dict:
    """Compute the monthly payment and resulting debt-to-income ratio."""
    pay = monthly_payment(principal, annual_rate_pct, months)
    return {"monthly_payment": pay, "dti_pct": dti(monthly_debt, pay, monthly_income)}


def get_lending_policy() -> str:
    """Return the full lending policy text."""
    return (POLICY_DIR / "lending_policy.md").read_text()


def build_server():
    from mcp.server.fastmcp import FastMCP
    server = FastMCP("loan-agents")
    for fn in (list_applicants, review_application, ask_about_application, calculate_payment_and_dti, get_lending_policy):
        server.tool()(fn)
    return server


if __name__ == "__main__":
    build_server().run()
