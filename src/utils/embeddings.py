"""
Embedding utilities for multilingual text processing.
Supports Arabic and English text with sentence-transformers.
"""

from typing import List, Optional

import torch
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.utils.config import get_settings


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model with caching."""

    _instance: Optional["EmbeddingModel"] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls):
        """Singleton pattern for embedding model."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize embedding model if not already loaded."""
        if self._model is None:
            settings = get_settings()
            self.model_name = settings.embedding_model
            self.batch_size = settings.embedding_batch_size
            self.dimension = settings.embedding_dimension

            logger.info(f"Loading embedding model: {self.model_name}")
            self._load_model()
            logger.info(f"Embedding model loaded successfully. Dimension: {self.dimension}")

    def _load_model(self) -> None:
        """Load the sentence-transformers model."""
        try:
            self._model = SentenceTransformer(self.model_name)

            # Use GPU if available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(device)
            logger.info(f"Embedding model loaded on device: {device}")

        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def get_model(self) -> SentenceTransformer:
        """Get the underlying sentence-transformers model.

        Returns:
            SentenceTransformer model instance
        """
        if self._model is None:
            self._load_model()
        return self._model

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            Embedding vector as list of floats
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return [0.0] * self.dimension

        try:
            model = self.get_model()
            embedding = model.encode(
                text,
                convert_to_tensor=False,
                show_progress_bar=False,
                normalize_embeddings=True,  # Normalize for cosine similarity
            )
            return embedding.tolist()

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise

    def embed_batch(
        self, texts: List[str], show_progress: bool = False
    ) -> List[List[float]]:
        """Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of input texts to embed
            show_progress: Whether to show progress bar

        Returns:
            List of embedding vectors
        """
        if not texts:
            logger.warning("Empty text list provided for batch embedding")
            return []

        # Filter out empty texts but preserve indices
        text_indices = [(i, text) for i, text in enumerate(texts) if text and text.strip()]
        valid_texts = [text for _, text in text_indices]

        if not valid_texts:
            logger.warning("All texts in batch are empty")
            return [[0.0] * self.dimension] * len(texts)

        try:
            model = self.get_model()
            embeddings = model.encode(
                valid_texts,
                batch_size=self.batch_size,
                convert_to_tensor=False,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
            )

            # Reconstruct full embedding list with zeros for empty texts
            full_embeddings = [[0.0] * self.dimension] * len(texts)
            for (original_idx, _), embedding in zip(text_indices, embeddings):
                full_embeddings[original_idx] = embedding.tolist()

            return full_embeddings

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors.

        Returns:
            Embedding dimension
        """
        return self.dimension


# Global embedding model instance
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """Get or create the global embedding model instance.

    Returns:
        EmbeddingModel instance
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


def embed_text(text: str) -> List[float]:
    """Convenience function to embed a single text.

    Args:
        text: Input text to embed

    Returns:
        Embedding vector as list of floats
    """
    model = get_embedding_model()
    return model.embed_text(text)


def embed_batch(texts: List[str], show_progress: bool = False) -> List[List[float]]:
    """Convenience function to embed multiple texts.

    Args:
        texts: List of input texts to embed
        show_progress: Whether to show progress bar

    Returns:
        List of embedding vectors
    """
    model = get_embedding_model()
    return model.embed_batch(texts, show_progress=show_progress)


def get_embedding_dimension() -> int:
    """Get the dimension of the embedding vectors.

    Returns:
        Embedding dimension
    """
    model = get_embedding_model()
    return model.get_embedding_dimension()
