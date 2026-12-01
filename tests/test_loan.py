import pytest

from loanagents import tools
from loanagents.chatbot import ApplicantChatbot
from loanagents.llm import OfflineLLM
from loanagents.mcp_server import calculate_payment_and_dti, list_applicants, review_application
from loanagents.orchestrator import process_application

LLM = OfflineLLM()


def test_monthly_payment_known_value():
    assert tools.monthly_payment(10000, 12, 12) == pytest.approx(888.49, abs=0.01)
    assert tools.monthly_payment(1200, 0, 12) == 100


def test_dti():
    assert tools.dti(600, 400, 5000) == 20.0
    with pytest.raises(ValueError):
        tools.dti(1, 1, 0)


def test_good_applicant_is_approved():
    r = process_application("data/applicants/jane_doe", LLM)
    assert r["recommendation"] == "approve"
    assert r["metrics"]["dti_pct"] < 36


def test_incomplete_application_stops_early():
    r = process_application("data/applicants/sam_incomplete", LLM)
    assert r["recommendation"] == "incomplete"
    assert "bank statement" in r["trace"][0]["message"]
    assert all(t["agent"] != "risk" for t in r["trace"])


def test_high_debt_applicant_declined_with_reasons():
    r = process_application("data/applicants/riley_highdebt", LLM)
    assert r["recommendation"] == "decline"
    msgs = " ".join(t["message"] for t in r["trace"])
    assert "DTI" in msgs and "exceeds" in msgs
    assert r["metrics"]["income_gap_pct"] > 10  # stated 4000 vs paystub 3300


def test_missing_folder():
    with pytest.raises(FileNotFoundError):
        process_application("data/applicants/nobody", LLM)


def test_chatbot_answers_from_policy_with_citation():
    bot = ApplicantChatbot("data/applicants/jane_doe", LLM)
    out = bot.ask("What is the minimum credit score?")
    assert "620" in out and "policy/lending_policy.md" in out


def test_chatbot_refuses_out_of_scope():
    bot = ApplicantChatbot("data/applicants/jane_doe", LLM)
    assert "don't have that information" in bot.ask("What is the weather on Mars qqqq?")


def test_mcp_tool_functions():
    assert "jane_doe" in list_applicants()
    assert review_application("jane_doe")["recommendation"] == "approve"
    out = calculate_payment_and_dti(10000, 12, 12, 500, 5000)
    assert out["dti_pct"] == pytest.approx((500 + 888.49) / 5000 * 100, abs=0.1)
    with pytest.raises(ValueError):
        review_application("../../etc")
