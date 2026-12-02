from fastapi import FastAPI
from pydantic import BaseModel, Field
from agent.graph import build_agent

app = FastAPI(title="Autonomous RevOps & Deal-Desk Agent", version="1.0.0")
agent_app = build_agent()


class DealRequest(BaseModel):
    deal_id: str = Field(..., examples=["DEAL-901"])
    account_id: str = Field(..., examples=["ACC-101"])
    list_price_inr: float = Field(..., gt=0, examples=[2200000.0])
    requested_discount_pct: float = Field(..., ge=0, le=50, examples=[22.0])
    payment_terms_days: int = Field(30, ge=15, le=120)
    human_approved: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "engine": "langgraph-revops-deal-desk"}


@app.post("/deals/evaluate")
def evaluate_deal(req: DealRequest):
    config = {"configurable": {"thread_id": req.deal_id}}
    result = agent_app.invoke({**req.model_dump(), "trace": [], "revision_count": 0}, config=config)
    return {
        "deal_id": result["deal_id"],
        "approved_discount_pct": result["approved_discount_pct"],
        "projected_margin_pct": result["projected_margin_pct"],
        "requires_hitl": result["requires_hitl"],
        "policy_flags": result["policy_flags"],
        "executive_memo": result["executive_memo"],
        "trace": result["trace"],
    }
