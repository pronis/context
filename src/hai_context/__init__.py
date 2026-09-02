"""HAI OS context manager: a recording OpenAI-compatible proxy (:18701)."""

from hai_context.app import create_app
from hai_context.config import Config

__all__ = ["Config", "create_app"]
