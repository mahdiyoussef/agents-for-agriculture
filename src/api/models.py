"""Public API request and response models."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["default", "rag", "direct"] = "default"
    use_agent: bool = False
    agent_name: str | None = Field(default=None, max_length=64)


class QueryResponse(BaseModel):
    answer: str
    provider: str
    model: str
    sources: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "answered"
    warnings: list[str] = Field(default_factory=list)
    trace_id: str | None = None


class AgentRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    farm_id: str = Field(default="default", min_length=1, max_length=128)
    context: dict[str, Any] = Field(default_factory=dict)


class AgentInfo(BaseModel):
    name: str


class AgentRunResponse(BaseModel):
    agent_name: str
    answer: str
    actions: list[str]
    evidence: list[dict[str, Any]]
    warnings: list[str]
    confidence: float
    requires_confirmation: bool


class MemoryEntryResponse(BaseModel):
    role: str
    agent_name: str
    content: str
    created_at: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=10)
