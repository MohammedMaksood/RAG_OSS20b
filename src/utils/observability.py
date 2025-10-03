"""
LangSmith tracing and observability setup.
"""

import os
from typing import Optional

from loguru import logger

from src.utils.config import get_settings


def setup_langsmith_tracing(
    api_key: Optional[str] = None,
    project: Optional[str] = None,
    enabled: Optional[bool] = None,
) -> bool:
    """Set up LangSmith tracing for observability.

    Args:
        api_key: LangSmith API key (uses config if None)
        project: Project name (uses config if None)
        enabled: Whether to enable tracing (uses config if None)

    Returns:
        True if setup successful, False otherwise
    """
    settings = get_settings()

    # Use provided values or fall back to settings
    api_key = api_key or settings.langsmith_api_key
    project = project or settings.langsmith_project
    enabled = enabled if enabled is not None else settings.langsmith_tracing_v2

    if not enabled:
        logger.info("LangSmith tracing is disabled")
        return False

    if not api_key:
        logger.warning("LangSmith API key not provided. Tracing will be disabled.")
        return False

    try:
        # Set environment variables for LangSmith
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint

        logger.info(f"LangSmith tracing enabled for project: {project}")
        return True

    except Exception as e:
        logger.error(f"Failed to set up LangSmith tracing: {e}")
        return False


def disable_langsmith_tracing() -> None:
    """Disable LangSmith tracing."""
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    logger.info("LangSmith tracing disabled")


def get_tracing_status() -> dict:
    """Get current LangSmith tracing status.

    Returns:
        Dictionary with tracing configuration
    """
    return {
        "enabled": os.environ.get("LANGCHAIN_TRACING_V2", "false") == "true",
        "project": os.environ.get("LANGCHAIN_PROJECT", "unknown"),
        "endpoint": os.environ.get("LANGCHAIN_ENDPOINT", "unknown"),
    }


# Automatically set up tracing on module import if configured
settings = get_settings()
if settings.langsmith_api_key and settings.langsmith_tracing_v2:
    setup_langsmith_tracing()
