"""
Configuration management for Islamic RAG system.
Handles environment variables and YAML configuration loading.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Qdrant Configuration
    qdrant_url: str = Field(..., alias="QDRANT_URL")
    qdrant_api_key: str = Field(..., alias="QDRANT_API_KEY")
    qdrant_collection_name: str = Field(
        default="islamic_texts", alias="QDRANT_COLLECTION_NAME"
    )

    # Ollama Configuration
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field(default="gpt-oss:20b", alias="OLLAMA_MODEL")
    ollama_temperature: float = Field(default=0.7, alias="OLLAMA_TEMPERATURE")
    ollama_context_window: int = Field(default=8192, alias="OLLAMA_CONTEXT_WINDOW")

    # Embedding Configuration
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        alias="EMBEDDING_MODEL",
    )
    embedding_dimension: int = Field(default=768, alias="EMBEDDING_DIMENSION")
    embedding_batch_size: int = Field(default=32, alias="EMBEDDING_BATCH_SIZE")

    # LangSmith Configuration (Optional)
    langsmith_api_key: Optional[str] = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="islamic-rag", alias="LANGSMITH_PROJECT")
    langsmith_tracing_v2: bool = Field(default=False, alias="LANGSMITH_TRACING_V2")
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com", alias="LANGCHAIN_ENDPOINT"
    )

    # Application Configuration
    app_name: str = Field(default="Islamic RAG System", alias="APP_NAME")
    app_version: str = Field(default="1.0.0", alias="APP_VERSION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # API Configuration
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_workers: int = Field(default=4, alias="API_WORKERS")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8501"],
        alias="CORS_ORIGINS",
    )

    # Retrieval Configuration
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    retrieval_score_threshold: float = Field(
        default=0.7, alias="RETRIEVAL_SCORE_THRESHOLD"
    )
    rerank_enabled: bool = Field(default=True, alias="RERANK_ENABLED")
    rerank_top_k: int = Field(default=3, alias="RERANK_TOP_K")

    # Chunking Configuration
    chunk_size: int = Field(default=512, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")
    preserve_ayah_boundaries: bool = Field(
        default=True, alias="PRESERVE_AYAH_BOUNDARIES"
    )
    preserve_hadith_boundaries: bool = Field(
        default=True, alias="PRESERVE_HADITH_BOUNDARIES"
    )

    # Session Configuration
    session_timeout: int = Field(default=3600, alias="SESSION_TIMEOUT")
    max_conversation_history: int = Field(
        default=10, alias="MAX_CONVERSATION_HISTORY"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


class ConfigManager:
    """Manager for both environment and YAML configuration."""

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize configuration manager.

        Args:
            config_path: Path to YAML configuration file. If None, uses default.
        """
        self.settings = Settings()

        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config.yaml"

        self.yaml_config: Dict[str, Any] = {}
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self.yaml_config = yaml.safe_load(f) or {}

        # Set up LangSmith tracing if enabled
        if self.settings.langsmith_api_key and self.settings.langsmith_tracing_v2:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_API_KEY"] = self.settings.langsmith_api_key
            os.environ["LANGCHAIN_PROJECT"] = self.settings.langsmith_project
            os.environ["LANGCHAIN_ENDPOINT"] = self.settings.langchain_endpoint

    def get_yaml_config(self, *keys: str, default: Any = None) -> Any:
        """Get nested configuration value from YAML.

        Args:
            *keys: Nested keys to traverse (e.g., 'app', 'name')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        config = self.yaml_config
        for key in keys:
            if isinstance(config, dict):
                config = config.get(key)
                if config is None:
                    return default
            else:
                return default
        return config

    def get_prompt_config(self, key: str, default: Any = None) -> Any:
        """Get prompt configuration value."""
        return self.get_yaml_config("prompts", key, default=default)

    def get_chunking_config(self, key: str, default: Any = None) -> Any:
        """Get chunking configuration value."""
        return self.get_yaml_config("chunking", key, default=default)

    def get_retrieval_config(self, key: str, default: Any = None) -> Any:
        """Get retrieval configuration value."""
        return self.get_yaml_config("retrieval", key, default=default)

    def get_citation_format(self, source_type: str) -> str:
        """Get citation format for specific source type.

        Args:
            source_type: Type of source (quran, hadith, scholarly)

        Returns:
            Citation format string
        """
        formats = self.get_yaml_config("prompts", "citation_format", default={})
        return formats.get(
            source_type, "[{book_name}]"
        )  # Default fallback format


# Global configuration instance
config_manager = ConfigManager()
settings = config_manager.settings


# Convenience functions
def get_settings() -> Settings:
    """Get application settings."""
    return settings


def get_config() -> ConfigManager:
    """Get configuration manager."""
    return config_manager
