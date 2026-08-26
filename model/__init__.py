# ═══════════════════════════════════════════════════════
# __init__.py — makes `model/` an importable package
#
# Lets you do clean imports elsewhere, e.g.:
#     from model import GPT, GPTConfig
# instead of digging into each sub-file.
# ═══════════════════════════════════════════════════════

from .config import GPTConfig
from .embedding import Embedding
from .attention import MultiHeadAttention
from .feedforward import FeedForward
from .block import Block
from .model import GPT

__all__ = [
    "GPTConfig",
    "Embedding",
    "MultiHeadAttention",
    "FeedForward",
    "Block",
    "GPT",
]
