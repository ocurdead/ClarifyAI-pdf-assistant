from pydantic import BaseModel
from typing import List, Dict, Any


class QueryRequest(BaseModel):
    question: str


class Citation(BaseModel):
    document: str
    page: int


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    confidence: str
    relevant_chunks: List[Dict[str, Any]]


class UploadResponse(BaseModel):
    status: str
    filename: str
    pages_processed: int
    chunks_created: int


class HealthResponse(BaseModel):
    status: str
    total_documents: int
    total_chunks: int
    embedding_model: str
    llm_model: str
