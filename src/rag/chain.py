"""
LangChain RAG chain implementation with Ollama integration.
Supports conversation history and streaming responses.
"""

from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from loguru import logger

from src.rag.prompts import (
    create_condense_question_prompt,
    create_islamic_rag_prompt,
    format_context_from_docs,
)
from src.retrieval.qdrant_retriever import create_retriever
from src.retrieval.reranker import create_hybrid_retriever
from src.utils.config import get_settings


# Session store for conversation history
_session_store: Dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Get or create chat history for a session.

    Args:
        session_id: Unique session identifier

    Returns:
        BaseChatMessageHistory for the session
    """
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


def clear_session_history(session_id: str) -> None:
    """Clear chat history for a session.

    Args:
        session_id: Session identifier to clear
    """
    if session_id in _session_store:
        _session_store[session_id].clear()
        logger.info(f"Cleared history for session: {session_id}")


class IslamicRAGChain:
    """RAG chain for Islamic question answering with Ollama."""

    def __init__(
        self,
        retriever: Optional[Any] = None,
        enable_reranking: bool = True,
        enable_history: bool = True,
        enable_streaming: bool = True,
    ):
        """Initialize the RAG chain.

        Args:
            retriever: Custom retriever (if None, creates default)
            enable_reranking: Whether to enable BM25 re-ranking
            enable_history: Whether to enable conversation history
            enable_streaming: Whether to enable streaming responses
        """
        self.settings = get_settings()
        self.enable_history = enable_history
        self.enable_streaming = enable_streaming

        # Initialize Ollama LLM
        self.llm = ChatOllama(
            model=self.settings.ollama_model,
            base_url=self.settings.ollama_host,
            temperature=self.settings.ollama_temperature,
            num_ctx=self.settings.ollama_context_window,
        )

        # Initialize retriever
        if retriever is None:
            base_retriever = create_retriever()
            self.retriever = create_hybrid_retriever(
                base_retriever, enable_reranking=enable_reranking
            )
        else:
            self.retriever = retriever

        # Create prompt templates
        self.rag_prompt = create_islamic_rag_prompt()
        self.condense_prompt = create_condense_question_prompt()

        # Build chain
        self._build_chain()

        logger.info("Islamic RAG chain initialized successfully")

    def _build_chain(self) -> None:
        """Build the RAG chain with optional history awareness."""
        # Create document chain (combines documents with prompt)
        document_chain = create_stuff_documents_chain(
            llm=self.llm,
            prompt=self.rag_prompt,
        )

        if self.enable_history:
            # Create history-aware retriever
            history_aware_retriever = create_history_aware_retriever(
                llm=self.llm,
                retriever=self.retriever,
                prompt=self.condense_prompt,
            )

            # Create retrieval chain
            self.chain = create_retrieval_chain(
                history_aware_retriever,
                document_chain,
            )

            # Wrap with message history
            self.chain_with_history = RunnableWithMessageHistory(
                self.chain,
                get_session_history,
                input_messages_key="input",
                history_messages_key="chat_history",
                output_messages_key="answer",
            )

        else:
            # Simple chain without history
            self.chain = create_retrieval_chain(
                self.retriever,
                document_chain,
            )
            self.chain_with_history = None

    def invoke(
        self,
        question: str,
        session_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invoke the RAG chain with a question.

        Args:
            question: User's question
            session_id: Session ID for conversation history
            filters: Optional metadata filters for retrieval

        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            # Update retriever filters if provided
            if filters and hasattr(self.retriever, "retriever"):
                self.retriever.retriever.update_filters(filters)

            # Invoke chain
            if self.enable_history and session_id:
                result = self.chain_with_history.invoke(
                    {"input": question},
                    config={"configurable": {"session_id": session_id}},
                )
            else:
                result = self.chain.invoke({"input": question})

            # Format response
            response = {
                "answer": result.get("answer", ""),
                "sources": self._format_sources(result.get("context", [])),
                "session_id": session_id,
            }

            logger.info(f"Generated response for question: {question[:50]}...")
            return response

        except Exception as e:
            logger.error(f"Error in RAG chain invocation: {e}")
            return {
                "answer": "I apologize, but I encountered an error processing your question. Please try again.",
                "sources": [],
                "session_id": session_id,
                "error": str(e),
            }

    def stream(
        self,
        question: str,
        session_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Iterator[str]:
        """Stream response tokens from the RAG chain.

        Args:
            question: User's question
            session_id: Session ID for conversation history
            filters: Optional metadata filters

        Yields:
            Response tokens as they are generated
        """
        try:
            # Update retriever filters if provided
            if filters and hasattr(self.retriever, "retriever"):
                self.retriever.retriever.update_filters(filters)

            # Configure streaming
            streaming_llm = ChatOllama(
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_host,
                temperature=self.settings.ollama_temperature,
                num_ctx=self.settings.ollama_context_window,
                streaming=True,
            )

            # Create temporary streaming chain
            document_chain = create_stuff_documents_chain(
                llm=streaming_llm,
                prompt=self.rag_prompt,
            )

            if self.enable_history and session_id:
                history_aware_retriever = create_history_aware_retriever(
                    llm=streaming_llm,
                    retriever=self.retriever,
                    prompt=self.condense_prompt,
                )
                stream_chain = create_retrieval_chain(
                    history_aware_retriever,
                    document_chain,
                )
            else:
                stream_chain = create_retrieval_chain(
                    self.retriever,
                    document_chain,
                )

            # Stream response
            for chunk in stream_chain.stream({"input": question}):
                if "answer" in chunk:
                    yield chunk["answer"]

        except Exception as e:
            logger.error(f"Error in streaming: {e}")
            yield f"\n\nError: {str(e)}"

    def _format_sources(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Format retrieved documents as source citations.

        Args:
            documents: List of retrieved documents

        Returns:
            List of formatted source dictionaries
        """
        sources = []

        for doc in documents:
            source = {
                "content": doc.page_content[:500] + "..."
                if len(doc.page_content) > 500
                else doc.page_content,
                "metadata": {
                    "source_type": doc.metadata.get("source_type", "unknown"),
                    "book_name": doc.metadata.get("book_name", "Unknown"),
                    "page_number": doc.metadata.get("page_number"),
                    "score": doc.metadata.get("score", 0.0),
                },
            }

            # Add source-specific metadata
            if doc.metadata.get("source_type") == "quran":
                source["metadata"]["surah_name"] = doc.metadata.get("surah_name")
                source["metadata"]["surah_number"] = doc.metadata.get("surah_number")
            elif doc.metadata.get("source_type") == "hadith":
                source["metadata"]["collection"] = doc.metadata.get("collection_name")
                source["metadata"]["hadith_book"] = doc.metadata.get("hadith_book")

            sources.append(source)

        return sources


# Global chain instance
_rag_chain: Optional[IslamicRAGChain] = None


def get_rag_chain(
    enable_reranking: bool = True,
    enable_history: bool = True,
    enable_streaming: bool = True,
) -> IslamicRAGChain:
    """Get or create the global RAG chain instance.

    Args:
        enable_reranking: Whether to enable re-ranking
        enable_history: Whether to enable conversation history
        enable_streaming: Whether to enable streaming

    Returns:
        IslamicRAGChain instance
    """
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = IslamicRAGChain(
            enable_reranking=enable_reranking,
            enable_history=enable_history,
            enable_streaming=enable_streaming,
        )
    return _rag_chain


def ask_question(
    question: str,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience function to ask a question.

    Args:
        question: User's question
        session_id: Optional session ID for conversation history
        filters: Optional metadata filters

    Returns:
        Response dictionary with answer and sources
    """
    chain = get_rag_chain()
    return chain.invoke(question, session_id=session_id, filters=filters)


def stream_answer(
    question: str,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Iterator[str]:
    """Convenience function to stream an answer.

    Args:
        question: User's question
        session_id: Optional session ID
        filters: Optional metadata filters

    Yields:
        Response tokens
    """
    chain = get_rag_chain()
    return chain.stream(question, session_id=session_id, filters=filters)
