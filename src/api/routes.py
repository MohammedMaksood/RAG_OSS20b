"""
API route handlers for Islamic RAG system.
"""

import time
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger

from src.api.models import (
    ChatRequest,
    ChatResponse,
    ClearSessionRequest,
    ClearSessionResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    Source,
    SourceMetadata,
)
from src.ingestion.pdf_processor import IslamicTextProcessor
from src.ingestion.vectorize import get_vector_store
from src.rag.chain import clear_session_history, get_rag_chain
from src.utils.config import get_settings

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat queries with RAG.

    Args:
        request: ChatRequest with query and options

    Returns:
        ChatResponse with answer and sources
    """
    start_time = time.time()

    try:
        # Get RAG chain
        rag_chain = get_rag_chain()

        # Invoke chain
        result = rag_chain.invoke(
            question=request.query,
            session_id=request.session_id,
            filters=request.filters,
        )

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000

        # Format sources
        sources = []
        for src in result.get("sources", []):
            sources.append(
                Source(
                    content=src["content"],
                    metadata=SourceMetadata(**src["metadata"]),
                )
            )

        response = ChatResponse(
            answer=result.get("answer", ""),
            sources=sources,
            session_id=request.session_id,
            query=request.query,
            processing_time_ms=processing_time,
        )

        logger.info(f"Chat request processed in {processing_time:.2f}ms")
        return response

    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat responses.

    Args:
        request: ChatRequest with query and options

    Returns:
        StreamingResponse with generated tokens
    """
    try:
        rag_chain = get_rag_chain()

        async def generate():
            for token in rag_chain.stream(
                question=request.query,
                session_id=request.session_id,
                filters=request.filters,
            ):
                yield token

        return StreamingResponse(generate(), media_type="text/plain")

    except Exception as e:
        logger.error(f"Streaming endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/session/clear", response_model=ClearSessionResponse)
async def clear_session(request: ClearSessionRequest):
    """Clear conversation history for a session.

    Args:
        request: ClearSessionRequest with session_id

    Returns:
        ClearSessionResponse confirming clearance
    """
    try:
        clear_session_history(request.session_id)

        return ClearSessionResponse(
            status="success",
            session_id=request.session_id,
            message=f"Session {request.session_id} history cleared",
        )

    except Exception as e:
        logger.error(f"Clear session error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    files: List[UploadFile] = File(...),
    recreate_collection: bool = False,
    batch_size: int = 100,
):
    """Ingest PDF documents into Qdrant.

    Args:
        files: List of PDF files to upload
        recreate_collection: Whether to recreate the collection
        batch_size: Batch size for upload

    Returns:
        IngestResponse with ingestion statistics
    """
    try:
        # Get vector store
        vector_store = get_vector_store()

        # Recreate collection if requested
        if recreate_collection:
            logger.warning("Recreating Qdrant collection...")
            vector_store.create_collection(recreate=True)

        # Create temp directory for uploads
        temp_dir = Path("/tmp/rag_uploads")
        temp_dir.mkdir(exist_ok=True)

        processor = IslamicTextProcessor()
        total_chunks = 0
        upload_stats = {}

        # Process each file
        for file in files:
            if not file.filename.endswith(".pdf"):
                logger.warning(f"Skipping non-PDF file: {file.filename}")
                continue

            # Save uploaded file temporarily
            temp_path = temp_dir / file.filename
            with open(temp_path, "wb") as f:
                content = await file.read()
                f.write(content)

            # Process PDF
            chunks = processor.process_pdf(temp_path)

            # Upload to Qdrant
            uploaded = vector_store.upload_chunks(chunks, batch_size=batch_size)

            upload_stats[file.filename] = uploaded
            total_chunks += uploaded

            # Clean up temp file
            temp_path.unlink()

        return IngestResponse(
            status="success",
            files_processed=len(upload_stats),
            chunks_uploaded=total_chunks,
            details=upload_stats,
        )

    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        return IngestResponse(
            status="error",
            files_processed=0,
            chunks_uploaded=0,
            details={},
            error=str(e),
        )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint.

    Returns:
        HealthResponse with service status
    """
    settings = get_settings()

    # Check Qdrant connection
    qdrant_connected = False
    collection_info = None
    try:
        vector_store = get_vector_store()
        collection_info = vector_store.get_collection_info()
        qdrant_connected = collection_info is not None
    except Exception as e:
        logger.error(f"Qdrant health check failed: {e}")

    # Check Ollama connection
    ollama_connected = False
    try:
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=settings.ollama_model, base_url=settings.ollama_host, timeout=5
        )
        # Simple test invocation
        llm.invoke("test")
        ollama_connected = True
    except Exception as e:
        logger.error(f"Ollama health check failed: {e}")

    status = "healthy" if (qdrant_connected and ollama_connected) else "degraded"

    return HealthResponse(
        status=status,
        version=settings.app_version,
        qdrant_connected=qdrant_connected,
        ollama_connected=ollama_connected,
        collection_info=collection_info,
    )
