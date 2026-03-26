"""
rules.py
A deterministic rule layer that runs alongside the ML model.
Implements a hybrid fraud detection approach.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FraudRule:
    name: str
    description: str
    risk_level: str          # "critical", "high", "medium", "low"
    check: callable = field(repr=False)


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------
RULES: List[FraudRule] = [
    FraudRule(
        name="high_value_transaction",
        description="Transaction amount exceeds $5,000",
        risk_level="high",
        check=lambda t: t.get("amount", 0) > 5_000,
    ),
    FraudRule(
        name="very_high_value_transaction",
        description="Transaction amount exceeds $10,000",
        risk_level="critical",
        check=lambda t: t.get("amount", 0) > 10_000,
    ),
    FraudRule(
        name="rapid_country_change",
        description="Card used in a different country within the last 10 minutes",
        risk_level="critical",
        check=lambda t: t.get("location_deviation_km", 0) > 2_000
                        and t.get("txn_velocity_today", 0) > 1,
    ),
    FraudRule(
        name="multiple_failed_attempts",
        description="3 or more failed transaction attempts before success",
        risk_level="high",
        check=lambda t: t.get("failed_attempts", 0) >= 3,
    ),
    FraudRule(
        name="odd_hours_large_amount",
        description="Transaction > $500 between midnight and 4 AM",
        risk_level="medium",
        check=lambda t: t.get("is_odd_hour", 0) == 1 and t.get("amount", 0) > 500,
    ),
    FraudRule(
        name="high_velocity",
        description="More than 10 transactions today for this user",
        risk_level="medium",
        check=lambda t: t.get("txn_velocity_today", 0) > 10,
    ),
    FraudRule(
        name="wire_or_crypto",
        description="Transaction type is wire transfer or crypto exchange",
        risk_level="medium",
        check=lambda t: t.get("merchant_type", "") in ("wire_transfer", "crypto_exchange"),
    ),
    FraudRule(
        name="foreign_atm",
        description="ATM withdrawal at a foreign location",
        risk_level="high",
        check=lambda t: t.get("merchant_type", "") == "atm_foreign",
    ),
    FraudRule(
        name="spend_spike",
        description="Transaction is more than 10× the user's average spend",
        risk_level="high",
        check=lambda t: t.get("spend_ratio", 1) > 10,
    ),
]


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------
RISK_SCORE = {"critical": 40, "high": 20, "medium": 10, "low": 5}


@dataclass
class RuleResult:
    triggered: List[str]
    risk_score: int
    action: str   # "block", "review", "pass"

    def __str__(self):
        if not self.triggered:
            return "Rules: PASS — no rules triggered"
        return (f"Rules: {self.action.upper()} | score={self.risk_score} | "
                f"triggered={self.triggered}")


def apply_rules(transaction: dict) -> RuleResult:
    """
    Run all rules against a transaction dict.
    Returns a RuleResult with triggered rule names, composite risk score,
    and a recommended action.
    """
    triggered = []
    score = 0
    for rule in RULES:
        try:
            if rule.check(transaction):
                triggered.append(rule.name)
                score += RISK_SCORE.get(rule.risk_level, 5)
        except Exception:
            pass  # Don't let a bad rule crash the system

    if score >= 40:
        action = "block"
    elif score >= 20:
        action = "review"
    else:
        action = "pass"

    return RuleResult(triggered=triggered, risk_score=score, action=action)


def hybrid_decision(ml_prob: float,
                    rule_result: RuleResult,
                    ml_threshold: float = 0.42) -> dict:
    """
    Combine ML probability with rule engine output.
    A critical rule alone can block regardless of ML score.
    """
    ml_flag   = ml_prob >= ml_threshold
    rule_flag = rule_result.action in ("block", "review")

    # Critical rules override ML
    critical_triggered = any(
        r.risk_level == "critical"
        for r in RULES if r.name in rule_result.triggered
    )

    if critical_triggered or rule_result.action == "block":
        final = "block"
    elif ml_flag and rule_flag:
        final = "block"
    elif ml_flag or rule_flag:
        final = "review"
    else:
        final = "approve"

    return {
        "ml_probability": round(ml_prob, 4),
        "ml_flag": ml_flag,
        "rule_score": rule_result.risk_score,
        "rule_action": rule_result.action,
        "triggered_rules": rule_result.triggered,
        "final_decision": final,
    }
