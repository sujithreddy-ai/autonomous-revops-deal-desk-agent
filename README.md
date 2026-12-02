# Autonomous RevOps & Deal-Desk Agent

Stateful multi-node **LangGraph** + **FastAPI** B2B deal-desk approval agent with SQLite account risk auditing, bounded margin-critic reflection loops, Human-in-the-Loop (HITL) escalation gates, and automated evaluation telemetry.

## Agent Graph Topology
`START` -> `audit_account (SQL)` -> `check_policy` -> `negotiate_quote` -> `margin_critic` --(retry if margin < 22%)--> `negotiate_quote` | --(pass)--> `finalize_memo` -> `END`

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python eval/run_evals.py
uvicorn app.main:app --reload
```
