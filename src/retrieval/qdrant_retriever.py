"""
LangChain-compatible Qdrant retriever with metadata filtering.
"""

from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from loguru import logger
from pydantic import Field
from qdrant_client.models import Filter, FieldCondition, MatchValue

from src.ingestion.vectorize import get_vector_store
from src.utils.config import get_settings
from src.utils.embeddings import embed_text


class QdrantIslamicRetriever(BaseRetriever):
    """Custom LangChain retriever for Islamic texts in Qdrant.

    Supports metadata filtering by source type, collection, surah, etc.
    """

    vector_store: Any = Field(default=None)
    top_k: int = Field(default=5)
    score_threshold: Optional[float] = Field(default=0.7)
    filters: Optional[Dict[str, Any]] = Field(default=None)

    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True

    def __init__(self, **kwargs):
        """Initialize the retriever."""
        super().__init__(**kwargs)

        if self.vector_store is None:
            self.vector_store = get_vector_store()

        settings = get_settings()
        if self.top_k == 5:
            self.top_k = settings.retrieval_top_k
        if self.score_threshold == 0.7:
            self.score_threshold = settings.retrieval_score_threshold

    def _build_filter(self, filters: Optional[Dict[str, Any]] = None) -> Optional[Filter]:
        """Build Qdrant filter from dictionary.

        Args:
            filters: Dictionary of metadata filters

        Returns:
            Qdrant Filter object or None
        """
        if not filters:
            return None

        conditions = []
        for key, value in filters.items():
            if value is not None:
                if isinstance(value, list):
                    # Handle multiple values (OR condition)
                    for v in value:
                        conditions.append(
                            FieldCondition(key=key, match=MatchValue(value=v))
                        )
                else:
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )

        return Filter(must=conditions) if conditions else None

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """Retrieve documents relevant to the query.

        Args:
            query: Query string
            run_manager: Callback manager (optional)

        Returns:
            List of relevant Documents
        """
        try:
            # Generate query embedding
            query_embedding = embed_text(query)

            # Build filter
            search_filter = self._build_filter(self.filters)

            # Search Qdrant
            results = self.vector_store.client.search(
                collection_name=self.vector_store.collection_name,
                query_vector=query_embedding,
                limit=self.top_k,
                score_threshold=self.score_threshold,
                query_filter=search_filter,
            )

            # Convert to LangChain Documents
            documents = []
            for result in results:
                content = result.payload.get("content", "")

                # Extract metadata (exclude content)
                metadata = {
                    k: v for k, v in result.payload.items() if k != "content"
                }
                metadata["score"] = result.score

                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)

            logger.info(f"Retrieved {len(documents)} documents for query: {query[:50]}...")
            return documents

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

    def update_filters(self, filters: Dict[str, Any]) -> None:
        """Update retrieval filters.

        Args:
            filters: New filter dictionary
        """
        self.filters = filters

    def clear_filters(self) -> None:
        """Clear all filters."""
        self.filters = None


def create_retriever(
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> QdrantIslamicRetriever:
    """Factory function to create a Qdrant retriever.

    Args:
        top_k: Number of documents to retrieve
        score_threshold: Minimum similarity score
        filters: Metadata filters (e.g., {"source_type": "quran"})

    Returns:
        QdrantIslamicRetriever instance
    """
    settings = get_settings()

    return QdrantIslamicRetriever(
        top_k=top_k or settings.retrieval_top_k,
        score_threshold=score_threshold or settings.retrieval_score_threshold,
        filters=filters,
    )


def create_quran_retriever(top_k: Optional[int] = None) -> QdrantIslamicRetriever:
    """Create a retriever that only searches Quran texts.

    Args:
        top_k: Number of documents to retrieve

    Returns:
        QdrantIslamicRetriever configured for Quran
    """
    return create_retriever(top_k=top_k, filters={"source_type": "quran"})


def create_hadith_retriever(
    collection: Optional[str] = None, top_k: Optional[int] = None
) -> QdrantIslamicRetriever:
    """Create a retriever that only searches Hadith texts.

    Args:
        collection: Hadith collection name (e.g., "bukhari", "muslim")
        top_k: Number of documents to retrieve

    Returns:
        QdrantIslamicRetriever configured for Hadith
    """
    filters = {"source_type": "hadith"}
    if collection:
        filters["collection_name"] = collection

    return create_retriever(top_k=top_k, filters=filters)


def create_scholarly_retriever(top_k: Optional[int] = None) -> QdrantIslamicRetriever:
    """Create a retriever that only searches scholarly works.

    Args:
        top_k: Number of documents to retrieve

    Returns:
        QdrantIslamicRetriever configured for scholarly texts
    """
    return create_retriever(top_k=top_k, filters={"source_type": "scholarly"})
