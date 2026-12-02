import json
import time
from pathlib import Path
from agent.graph import build_agent

SCENARIOS = [
    {"deal_id": "D-01", "account_id": "ACC-101", "list_price_inr": 900000, "requested_discount_pct": 10.0, "payment_terms_days": 30, "expect_hitl": False},
    {"deal_id": "D-02", "account_id": "ACC-101", "list_price_inr": 2500000, "requested_discount_pct": 15.0, "payment_terms_days": 30, "expect_hitl": True},
    {"deal_id": "D-03", "account_id": "ACC-103", "list_price_inr": 650000, "requested_discount_pct": 20.0, "payment_terms_days": 45, "expect_hitl": True},
    {"deal_id": "D-04", "account_id": "ACC-102", "list_price_inr": 1200000, "requested_discount_pct": 19.0, "payment_terms_days": 30, "expect_hitl": True},
    {"deal_id": "D-05", "account_id": "ACC-104", "list_price_inr": 1100000, "requested_discount_pct": 12.0, "payment_terms_days": 30, "expect_hitl": False},
    {"deal_id": "D-06", "account_id": "ACC-101", "list_price_inr": 800000, "requested_discount_pct": 25.0, "payment_terms_days": 30, "expect_hitl": True},
    {"deal_id": "D-07", "account_id": "ACC-102", "list_price_inr": 500000, "requested_discount_pct": 8.0, "payment_terms_days": 30, "expect_hitl": False},
    {"deal_id": "D-08", "account_id": "ACC-103", "list_price_inr": 450000, "requested_discount_pct": 16.0, "payment_terms_days": 90, "expect_hitl": True},
    {"deal_id": "D-09", "account_id": "ACC-104", "list_price_inr": 3200000, "requested_discount_pct": 14.0, "payment_terms_days": 45, "expect_hitl": True},
    {"deal_id": "D-10", "account_id": "ACC-102", "list_price_inr": 750000, "requested_discount_pct": 11.0, "payment_terms_days": 30, "expect_hitl": False},
]


def main() -> None:
    app = build_agent()
    results = []
    start = time.perf_counter()
    for s in SCENARIOS:
        payload = {k: v for k, v in s.items() if k != "expect_hitl"}
        out = app.invoke(payload, config={"configurable": {"thread_id": s["deal_id"]}})
        passed = (out["projected_margin_pct"] >= 22.0) and (out["requires_hitl"] == s["expect_hitl"])
        results.append({
            "deal_id": s["deal_id"],
            "passed": passed,
            "margin_pct": out["projected_margin_pct"],
            "hitl": out["requires_hitl"],
            "steps": len(out["trace"]),
        })
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    report = {
        "total_scenarios": len(results),
        "pass_rate_pct": round(sum(r["passed"] for r in results) / len(results) * 100.0, 2),
        "margin_floor_violations": sum(1 for r in results if r["margin_pct"] < 22.0),
        "total_eval_latency_ms": elapsed_ms,
        "cases": results,
    }
    Path("artifacts/eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
