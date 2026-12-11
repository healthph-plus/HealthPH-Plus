"""Reusable language detection without notebook or dataframe dependencies."""

from .cleaning import normalize_text
from .detector import DEFAULT_REGIONAL_MODEL_DIR, LanguageDetector

__all__ = ["DEFAULT_REGIONAL_MODEL_DIR", "LanguageDetector", "normalize_text"]
