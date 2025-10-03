"""
Pydantic models for API request and response validation.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# Request Models

class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    query: str = Field(..., min_length=1, max_length=2000, description="User's question")
    session_id: Optional[str] = Field(
        default=None, description="Session ID for conversation history"
    )
    language: Optional[str] = Field(
        default="english",
        description="Response language (arabic/english)",
        pattern="^(arabic|english|bilingual)$",
    )
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata filters (e.g., {'source_type': 'quran'})",
    )
    stream: bool = Field(
        default=False, description="Whether to stream the response"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What does Islam say about patience?",
                "session_id": "user123",
                "language": "english",
                "filters": {"source_type": "quran"},
                "stream": False,
            }
        }


class IngestRequest(BaseModel):
    """Request model for document ingestion."""

    recreate_collection: bool = Field(
        default=False,
        description="Whether to recreate the Qdrant collection",
    )
    batch_size: int = Field(
        default=100, ge=10, le=500, description="Batch size for upload"
    )


# Response Models

class SourceMetadata(BaseModel):
    """Metadata for a retrieved source."""

    source_type: str = Field(..., description="Type of source (quran/hadith/scholarly)")
    book_name: str = Field(..., description="Name of the book")
    page_number: Optional[int] = Field(None, description="Page number")
    score: float = Field(..., ge=0, le=1, description="Relevance score")
    surah_name: Optional[str] = Field(None, description="Surah name (for Quran)")
    surah_number: Optional[int] = Field(None, description="Surah number (for Quran)")
    collection: Optional[str] = Field(None, description="Hadith collection name")
    hadith_book: Optional[str] = Field(None, description="Hadith book name")


class Source(BaseModel):
    """Retrieved source with content and metadata."""

    content: str = Field(..., description="Excerpt from the source")
    metadata: SourceMetadata


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used"
    )
    session_id: Optional[str] = Field(None, description="Session ID")
    query: str = Field(..., description="Original query")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Response timestamp"
    )
    processing_time_ms: Optional[float] = Field(
        None, description="Processing time in milliseconds"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "Islam emphasizes patience (Sabr) as a virtue...",
                "sources": [
                    {
                        "content": "Indeed, Allah is with the patient.",
                        "metadata": {
                            "source_type": "quran",
                            "book_name": "Al-Baqarah",
                            "score": 0.95,
                            "surah_name": "Al-Baqarah",
                            "surah_number": 2,
                        },
                    }
                ],
                "session_id": "user123",
                "query": "What does Islam say about patience?",
                "timestamp": "2024-01-01T12:00:00Z",
                "processing_time_ms": 1500.5,
            }
        }


class IngestResponse(BaseModel):
    """Response model for ingestion endpoint."""

    status: str = Field(..., description="Status of ingestion")
    files_processed: int = Field(..., description="Number of files processed")
    chunks_uploaded: int = Field(..., description="Total chunks uploaded")
    details: Dict[str, int] = Field(
        default_factory=dict, description="Per-file upload statistics"
    )
    error: Optional[str] = Field(None, description="Error message if failed")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    qdrant_connected: bool = Field(..., description="Qdrant connection status")
    ollama_connected: bool = Field(..., description="Ollama connection status")
    collection_info: Optional[Dict[str, Any]] = Field(
        None, description="Qdrant collection information"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Health check timestamp"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "qdrant_connected": True,
                "ollama_connected": True,
                "collection_info": {
                    "name": "islamic_texts",
                    "vectors_count": 15000,
                    "points_count": 15000,
                },
                "timestamp": "2024-01-01T12:00:00Z",
            }
        }


class ErrorResponse(BaseModel):
    """Response model for errors."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Error timestamp"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Invalid request",
                "detail": "Query cannot be empty",
                "timestamp": "2024-01-01T12:00:00Z",
            }
        }


# Session Management Models

class SessionInfo(BaseModel):
    """Session information model."""

    session_id: str = Field(..., description="Session identifier")
    created_at: datetime = Field(
        default_factory=datetime.utcnow, description="Session creation time"
    )
    message_count: int = Field(default=0, description="Number of messages in session")
    last_activity: datetime = Field(
        default_factory=datetime.utcnow, description="Last activity timestamp"
    )


class SessionListResponse(BaseModel):
    """Response model for listing sessions."""

    sessions: List[SessionInfo] = Field(
        default_factory=list, description="List of active sessions"
    )
    total: int = Field(..., description="Total number of sessions")


class ClearSessionRequest(BaseModel):
    """Request model for clearing a session."""

    session_id: str = Field(..., description="Session ID to clear")


class ClearSessionResponse(BaseModel):
    """Response model for clearing a session."""

    status: str = Field(..., description="Operation status")
    session_id: str = Field(..., description="Session ID that was cleared")
    message: str = Field(..., description="Status message")
