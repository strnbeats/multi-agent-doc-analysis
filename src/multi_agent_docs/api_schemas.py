from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .models import DocumentMetadata, DocumentStatus, FactCheckResult, FinalReview, NeuroslopResult, TokenCount


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


class AcceptedAnalysis(BaseModel):
    id: int
    filename: str
    created_at: datetime
    status: DocumentStatus


class TokenUsageResponse(TokenCount):
    by_agent: Dict[str, TokenCount] = Field(default_factory=dict)


class AnalysisResults(BaseModel):
    analysis: str
    summary: str
    fact_check: FactCheckResult
    final: str
    final_review: Optional[FinalReview] = None


class DocumentListItem(BaseModel):
    id: int
    filename: str
    created_at: datetime
    updated_at: datetime
    status: DocumentStatus
    neuroslop_probability: Optional[float] = None
    token_usage: TokenCount
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class DocumentListResponse(BaseModel):
    items: List[DocumentListItem]
    total: int
    limit: int
    offset: int


class StageEvent(BaseModel):
    stage: str
    state: str
    seconds: float
    chunk: int = 0
    total: int = 0


class DocumentDetail(BaseModel):
    progress: List[StageEvent] = Field(default_factory=list)
    id: int
    filename: str
    created_at: datetime
    updated_at: datetime
    status: DocumentStatus
    metadata: Optional[DocumentMetadata] = None
    neuroslop: Optional[NeuroslopResult] = None
    results: Optional[AnalysisResults] = None
    token_usage: TokenUsageResponse
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
