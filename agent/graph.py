import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, TypedDict
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

load_dotenv()
DB_PATH = Path("artifacts/revops_accounts.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS accounts (account_id TEXT PRIMARY KEY, tier TEXT, arr_inr REAL, overdue_days INT, base_margin_pct REAL)"
        )
        rows = [
            ("ACC-101", "Enterprise", 4800000.0, 0, 34.0),
            ("ACC-102", "Scale", 1600000.0, 12, 29.0),
            ("ACC-103", "Growth", 720000.0, 48, 26.0),
            ("ACC-104", "Enterprise", 6500000.0, 5, 31.0),
        ]
        conn.executemany("INSERT OR REPLACE INTO accounts VALUES (?, ?, ?, ?, ?)", rows)


class DealState(TypedDict, total=False):
    deal_id: str
    account_id: str
    list_price_inr: float
    requested_discount_pct: float
    payment_terms_days: int
    account_tier: str
    overdue_days: int
    base_margin_pct: float
    approved_discount_pct: float
    projected_margin_pct: float
    policy_flags: List[str]
    revision_count: int
    critic_passed: bool
    requires_hitl: bool
    human_approved: bool
    executive_memo: str
    trace: List[str]


def audit_account(state: DealState) -> Dict[str, Any]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT tier, overdue_days, base_margin_pct FROM accounts WHERE account_id = ?",
            (state["account_id"],),
        ).fetchone()
    tier, overdue, margin = row if row else ("Starter", 0, 25.0)
    trace = list(state.get("trace", [])) + [
        f"audit_account: tier={tier}, overdue={overdue}d, base_margin={margin}%"
    ]
    return {"account_tier": tier, "overdue_days": overdue, "base_margin_pct": margin, "trace": trace}


def check_policy(state: DealState) -> Dict[str, Any]:
    flags: List[str] = []
    if state["overdue_days"] > 30:
        flags.append("CREDIT_HOLD_OVERDUE_30D")
    if state["payment_terms_days"] > 60:
        flags.append("EXTENDED_NET_TERMS_60D_PLUS")
    if state["requested_discount_pct"] > 18.0:
        flags.append("DISCOUNT_EXCEEDS_18PCT_CAP")
    if state["list_price_inr"] >= 1500000.0:
        flags.append("HIGH_VALUE_DEAL_15L_PLUS")
    flag_label = flags if flags else ["NONE"]
    trace = list(state.get("trace", [])) + [f"check_policy: flags={flag_label}"]
    return {"policy_flags": flags, "revision_count": state.get("revision_count", 0), "trace": trace}


def negotiate_quote(state: DealState) -> Dict[str, Any]:
    rev = state.get("revision_count", 0)
    cap = 12.0 if "CREDIT_HOLD_OVERDUE_30D" in state.get("policy_flags", []) else 20.0
    proposed = min(state["requested_discount_pct"], cap) - (rev * 3.5)
    proposed = max(round(proposed, 2), 0.0)
    projected_margin = round(state["base_margin_pct"] - (proposed * 0.65), 2)
    trace = list(state.get("trace", [])) + [
        f"negotiate_quote(v{rev + 1}): discount={proposed}%, projected_margin={projected_margin}%"
    ]
    return {"approved_discount_pct": proposed, "projected_margin_pct": projected_margin, "trace": trace}


def margin_critic(state: DealState) -> Dict[str, Any]:
    min_floor = 22.0
    passed = state["projected_margin_pct"] >= min_floor
    rev = state.get("revision_count", 0) + (0 if passed else 1)
    hitl = bool(
        state["requested_discount_pct"] > 18.0
        or state["approved_discount_pct"] > 18.0
        or state["list_price_inr"] >= 1500000.0
        or "CREDIT_HOLD_OVERDUE_30D" in state.get("policy_flags", [])
        or "EXTENDED_NET_TERMS_60D_PLUS" in state.get("policy_flags", [])
    )
    trace = list(state.get("trace", [])) + [
        f"margin_critic: passed={passed} (floor={min_floor}%), requires_hitl={hitl}"
    ]
    return {"critic_passed": passed, "revision_count": rev, "requires_hitl": hitl, "trace": trace}


def finalize_memo(state: DealState) -> Dict[str, Any]:
    net_value = round(state["list_price_inr"] * (1 - state["approved_discount_pct"] / 100.0), 2)
    status = (
        "APPROVED_WITH_HITL"
        if state.get("human_approved")
        else ("PENDING_VP_APPROVAL" if state.get("requires_hitl") else "AUTO_APPROVED")
    )
    memo = (
        f"[{status}] Deal {state['deal_id']} ({state['account_id']}, {state['account_tier']}): "
        f"Approved {state['approved_discount_pct']}% discount -> Net INR {net_value:,.2f} "
        f"at {state['projected_margin_pct']}% gross margin. Flags: {state.get('policy_flags', [])}."
    )
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and os.getenv("ENABLE_LIVE_LLM") == "1":
        from google import genai
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
            contents=f"Rewrite in 2 crisp RevOps bullets: {memo}",
        )
        memo = resp.text.strip()
    trace = list(state.get("trace", [])) + [f"finalize_memo: status={status}"]
    return {"executive_memo": memo, "trace": trace}


def route_after_critic(state: DealState) -> str:
    if not state["critic_passed"] and state.get("revision_count", 0) < 4:
        return "negotiate_quote"
    return "finalize_memo"


def build_agent():
    builder = StateGraph(DealState)
    builder.add_node("audit_account", audit_account)
    builder.add_node("check_policy", check_policy)
    builder.add_node("negotiate_quote", negotiate_quote)
    builder.add_node("margin_critic", margin_critic)
    builder.add_node("finalize_memo", finalize_memo)

    builder.add_edge(START, "audit_account")
    builder.add_edge("audit_account", "check_policy")
    builder.add_edge("check_policy", "negotiate_quote")
    builder.add_edge("negotiate_quote", "margin_critic")
    builder.add_conditional_edges(
        "margin_critic",
        route_after_critic,
        {"negotiate_quote": "negotiate_quote", "finalize_memo": "finalize_memo"},
    )
    builder.add_edge("finalize_memo", END)
    return builder.compile(checkpointer=MemorySaver())
