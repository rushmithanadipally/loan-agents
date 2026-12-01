"""Deterministic tools the agents call. Money math is never left to an LLM."""
import re


def monthly_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    """Standard amortized loan payment."""
    r = annual_rate_pct / 100 / 12
    if r == 0:
        return round(principal / months, 2)
    return round(principal * r / (1 - (1 + r) ** -months), 2)


def dti(monthly_debt: float, new_payment: float, monthly_income: float) -> float:
    """Debt-to-income ratio as a percentage, including the new loan payment."""
    if monthly_income <= 0:
        raise ValueError("income must be positive")
    return round((monthly_debt + new_payment) / monthly_income * 100, 1)


def parse_kv(text: str) -> dict[str, str]:
    """Parse 'Key: value' lines into a lowercase-keyed dict."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*([^:]+):\s*(.+)", line)
        if m:
            out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def to_number(s: str | None) -> float | None:
    if s is None:
        return None
    m = re.search(r"-?\d[\d,]*\.?\d*", s)
    return float(m.group(0).replace(",", "")) if m else None
