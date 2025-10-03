"""
Re-ranking logic for improving retrieval quality.
Uses BM25 for keyword-based re-ranking.
"""

from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from loguru import logger
from pydantic import Field
from rank_bm25 import BM25Okapi

from src.utils.config import get_settings


class BM25Reranker:
    """BM25-based re-ranker for retrieved documents."""

    def __init__(self):
        """Initialize the re-ranker."""
        self.settings = get_settings()

    def rerank(
        self, query: str, documents: List[Document], top_k: Optional[int] = None
    ) -> List[Document]:
        """Re-rank documents using BM25 algorithm.

        Args:
            query: Query string
            documents: List of retrieved documents
            top_k: Number of top documents to return (if None, uses config)

        Returns:
            Re-ranked list of documents
        """
        if not documents:
            return []

        if top_k is None:
            top_k = self.settings.rerank_top_k

        try:
            # Tokenize documents and query
            tokenized_docs = [doc.page_content.split() for doc in documents]
            tokenized_query = query.split()

            # Create BM25 model
            bm25 = BM25Okapi(tokenized_docs)

            # Get BM25 scores
            scores = bm25.get_scores(tokenized_query)

            # Combine with original similarity scores (if available)
            combined_scores = []
            for i, doc in enumerate(documents):
                original_score = doc.metadata.get("score", 0.5)
                bm25_score = scores[i]

                # Weighted combination: 60% vector similarity, 40% BM25
                combined = 0.6 * original_score + 0.4 * min(bm25_score / 10, 1.0)
                combined_scores.append((combined, i))

            # Sort by combined score (descending)
            combined_scores.sort(reverse=True, key=lambda x: x[0])

            # Get top-k documents
            reranked_docs = []
            for score, idx in combined_scores[:top_k]:
                doc = documents[idx]
                # Update score in metadata
                doc.metadata["rerank_score"] = score
                reranked_docs.append(doc)

            logger.info(f"Re-ranked {len(documents)} documents to top {len(reranked_docs)}")
            return reranked_docs

        except Exception as e:
            logger.error(f"Re-ranking failed: {e}")
            # Fallback: return original documents truncated to top_k
            return documents[:top_k]


class HybridRetriever(BaseRetriever):
    """Combines vector search with BM25 re-ranking."""

    retriever: Any = Field(default=None)
    enable_reranking: bool = Field(default=True)
    reranker: Any = Field(default=None)

    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True

    def __init__(self, retriever, enable_reranking: bool = True, **kwargs):
        """Initialize hybrid retriever.

        Args:
            retriever: Base retriever (e.g., QdrantIslamicRetriever)
            enable_reranking: Whether to enable BM25 re-ranking
        """
        super().__init__(
            retriever=retriever,
            enable_reranking=enable_reranking,
            reranker=BM25Reranker() if enable_reranking else None,
            **kwargs
        )

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """Retrieve and optionally re-rank documents.

        Args:
            query: Query string
            run_manager: Callback manager (optional)

        Returns:
            List of relevant documents
        """
        # Get initial results from vector search
        documents = self.retriever.get_relevant_documents(query)

        # Re-rank if enabled
        if self.enable_reranking and self.reranker and documents:
            documents = self.reranker.rerank(query, documents)

        return documents


def create_hybrid_retriever(retriever, enable_reranking: Optional[bool] = None):
    """Factory function to create a hybrid retriever.

    Args:
        retriever: Base retriever instance
        enable_reranking: Whether to enable re-ranking (uses config if None)

    Returns:
        HybridRetriever instance
    """
    settings = get_settings()

    if enable_reranking is None:
        enable_reranking = settings.rerank_enabled

    return HybridRetriever(retriever, enable_reranking=enable_reranking)
