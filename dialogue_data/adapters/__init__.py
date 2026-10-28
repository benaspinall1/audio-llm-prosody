"""Corpus-specific readers. Acquisition is separate from annotation loading."""

from .base import CorpusAdapter
from .hcrc import HCRCAdapter

__all__ = ["CorpusAdapter", "HCRCAdapter"]
