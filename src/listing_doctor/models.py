"""Data shapes shared by the agents. Claude's answers are parsed into these too."""

from typing import Literal

from pydantic import BaseModel, Field

AgentName = Literal["title", "policy", "price"]
AGENT_ORDER: tuple[AgentName, ...] = ("title", "policy", "price")
Severity = Literal["high", "medium", "low"]
FieldName = Literal["title", "bullets", "description", "price"]


class Issue(BaseModel):
    field: FieldName
    severity: Severity
    message: str
    policy: str | None = Field(default=None, description="Policy file name this comes from, if any")


class AgentResult(BaseModel):
    agent: AgentName
    issues: list[Issue] = []
    # Proposed new values. None means "no change".
    title: str | None = None
    bullets: list[str] | None = None
    description: str | None = None
    price: float | None = None
    notes: str = ""
    used_llm: bool = False
    tokens: int = 0  # Claude input + output tokens used by this agent


# ---- Shapes Claude must answer in (structured outputs) ----


class Route(BaseModel):
    agents: list[AgentName] = Field(description="Which specialist agents to run")
    reason: str


class TitleAdvice(BaseModel):
    issues: list[Issue] = Field(description="Only NEW problems not already listed")
    suggested_title: str | None = Field(description="New title, or null if the title is already good")


class PolicyAdvice(BaseModel):
    issues: list[Issue] = Field(description="Only NEW problems not already listed")
    suggested_bullets: list[str] | None = Field(description="New bullets, or null if no change is needed")
    suggested_description: str | None = Field(description="New description, or null if no change is needed")


class PriceAdvice(BaseModel):
    suggested_price: float
    reason: str


# ---- The human's decision at the approval step ----


class Edits(BaseModel):
    """Values the human typed in. They win over the agents' proposal."""

    model_config = {"extra": "forbid"}

    title: str | None = Field(default=None, min_length=1, max_length=200)
    price: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    bullets: list[str] | None = Field(default=None, min_length=1)
    description: str | None = None


class Decision(BaseModel):
    model_config = {"extra": "forbid"}

    action: Literal["approve", "reject", "edit"]
    changes: Edits = Edits()
