"""
Qdrant Cloud integration for vectorizing and uploading Islamic text chunks.
"""

from typing import Dict, List, Optional
from uuid import uuid4

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from src.ingestion.pdf_processor import TextChunk
from src.utils.config import get_settings
from src.utils.embeddings import embed_batch, get_embedding_dimension


class QdrantVectorStore:
    """Manager for Qdrant Cloud vector database operations."""

    def __init__(self):
        """Initialize Qdrant client with cloud configuration."""
        settings = get_settings()

        self.collection_name = settings.qdrant_collection_name
        self.embedding_dimension = get_embedding_dimension()

        logger.info(f"Connecting to Qdrant Cloud: {settings.qdrant_url}")

        try:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=60,
            )
            logger.info("Successfully connected to Qdrant Cloud")

        except Exception as e:
            logger.error(f"Failed to connect to Qdrant Cloud: {e}")
            raise

    def create_collection(self, recreate: bool = False) -> None:
        """Create or recreate the Qdrant collection.

        Args:
            recreate: If True, delete existing collection and create new one

        Raises:
            Exception: If collection creation fails
        """
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(
                col.name == self.collection_name for col in collections
            )

            if collection_exists:
                if recreate:
                    logger.warning(f"Deleting existing collection: {self.collection_name}")
                    self.client.delete_collection(self.collection_name)
                else:
                    logger.info(f"Collection '{self.collection_name}' already exists")
                    return

            # Create collection
            logger.info(
                f"Creating collection '{self.collection_name}' with dimension {self.embedding_dimension}"
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )

            logger.info(f"Collection '{self.collection_name}' created successfully")

        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise

    def upload_chunks(
        self, chunks: List[TextChunk], batch_size: int = 100, show_progress: bool = True
    ) -> int:
        """Upload text chunks to Qdrant with embeddings.

        Args:
            chunks: List of TextChunk objects to upload
            batch_size: Number of chunks to process in each batch
            show_progress: Whether to show progress information

        Returns:
            Number of chunks successfully uploaded

        Raises:
            Exception: If upload fails
        """
        if not chunks:
            logger.warning("No chunks to upload")
            return 0

        logger.info(f"Preparing to upload {len(chunks)} chunks to Qdrant")

        try:
            # Extract texts for embedding
            texts = [chunk.content for chunk in chunks]

            # Generate embeddings in batches
            logger.info("Generating embeddings...")
            embeddings = embed_batch(texts, show_progress=show_progress)

            # Prepare points for upload
            points = []
            for chunk, embedding in zip(chunks, embeddings):
                point_id = str(uuid4())

                # Prepare payload (metadata)
                payload = {
                    "content": chunk.content,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata,
                }

                # Clean up None values and non-serializable types
                payload = {k: v for k, v in payload.items() if v is not None}

                point = PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
                points.append(point)

            # Upload in batches
            total_uploaded = 0
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                )

                total_uploaded += len(batch)

                if show_progress:
                    logger.info(f"Uploaded {total_uploaded}/{len(points)} points")

            logger.info(f"Successfully uploaded {total_uploaded} chunks to Qdrant")
            return total_uploaded

        except Exception as e:
            logger.error(f"Failed to upload chunks to Qdrant: {e}")
            raise

    def upload_from_pdf_results(
        self, pdf_results: Dict[str, List[TextChunk]], batch_size: int = 100
    ) -> Dict[str, int]:
        """Upload chunks from multiple PDF processing results.

        Args:
            pdf_results: Dictionary mapping PDF filenames to their chunks
            batch_size: Number of chunks to process in each batch

        Returns:
            Dictionary mapping PDF filenames to number of chunks uploaded
        """
        upload_stats = {}

        for pdf_name, chunks in pdf_results.items():
            try:
                logger.info(f"Uploading chunks from {pdf_name}")
                count = self.upload_chunks(chunks, batch_size=batch_size)
                upload_stats[pdf_name] = count

            except Exception as e:
                logger.error(f"Failed to upload chunks from {pdf_name}: {e}")
                upload_stats[pdf_name] = 0
                continue

        return upload_stats

    def get_collection_info(self) -> Optional[Dict]:
        """Get information about the collection.

        Returns:
            Dictionary with collection information or None if collection doesn't exist
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": collection_info.name,
                "vectors_count": collection_info.vectors_count,
                "indexed_vectors_count": collection_info.indexed_vectors_count,
                "points_count": collection_info.points_count,
                "status": collection_info.status,
            }

        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return None

    def delete_collection(self) -> bool:
        """Delete the collection.

        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Collection '{self.collection_name}' deleted successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    def search_similar(
        self,
        query_text: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_dict: Optional[Dict] = None,
    ) -> List[Dict]:
        """Search for similar chunks in Qdrant.

        Args:
            query_text: Query text to search for
            top_k: Number of results to return
            score_threshold: Minimum similarity score (0-1)
            filter_dict: Metadata filters (e.g., {"source_type": "quran"})

        Returns:
            List of search results with content and metadata
        """
        from src.utils.embeddings import embed_text

        try:
            # Generate query embedding
            query_embedding = embed_text(query_text)

            # Build filter if provided
            search_filter = None
            if filter_dict:
                from qdrant_client.models import Filter, FieldCondition, MatchValue

                conditions = []
                for key, value in filter_dict.items():
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )
                search_filter = Filter(must=conditions)

            # Perform search
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=search_filter,
            )

            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append(
                    {
                        "content": result.payload.get("content", ""),
                        "score": result.score,
                        "metadata": {
                            k: v
                            for k, v in result.payload.items()
                            if k != "content"
                        },
                    }
                )

            return formatted_results

        except Exception as e:
            logger.error(f"Failed to search Qdrant: {e}")
            return []


# Global vector store instance
_vector_store: Optional[QdrantVectorStore] = None


def get_vector_store() -> QdrantVectorStore:
    """Get or create the global vector store instance.

    Returns:
        QdrantVectorStore instance
    """
    global _vector_store
    if _vector_store is None:
        _vector_store = QdrantVectorStore()
    return _vector_store


def create_collection(recreate: bool = False) -> None:
    """Convenience function to create Qdrant collection.

    Args:
        recreate: If True, delete existing collection and create new one
    """
    store = get_vector_store()
    store.create_collection(recreate=recreate)


def upload_chunks(chunks: List[TextChunk], batch_size: int = 100) -> int:
    """Convenience function to upload chunks to Qdrant.

    Args:
        chunks: List of TextChunk objects
        batch_size: Batch size for upload

    Returns:
        Number of chunks uploaded
    """
    store = get_vector_store()
    return store.upload_chunks(chunks, batch_size=batch_size)
