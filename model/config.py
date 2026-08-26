# ═══════════════════════════════════════════════════════
# config.py — ALL hyperparameters in ONE place
#
# WHY a separate file:
#   Every other file imports from here. Change a number ONCE
#   and the whole model updates. No hunting through code.
#
# This is the single source of truth for the model's "shape".
# ═══════════════════════════════════════════════════════

from dataclasses import dataclass


@dataclass
class GPTConfig:
    # ── Vocabulary ─────────────────────────────────────
    # MUST match your tokenizer (01_train_tokenizer.py used 32000).
    # This is also the number of output nodes (one score per token).
    vocab_size: int = 16000

    # ── Model width ────────────────────────────────────
    # Each token becomes a vector of this many dimensions.
    # Bigger = more capacity, but slower + needs more data.
    d_model: int = 256

    # ── Depth ──────────────────────────────────────────
    # How many Transformer blocks are stacked on top of each other.
    # More blocks = deeper reasoning. 6 is a solid small-model choice.
    n_layers: int = 6

    # ── Attention heads ────────────────────────────────
    # d_model is split across heads: 256 / 8 = 32 dims per head.
    # Each head learns a DIFFERENT kind of relationship between words.
    # RULE: d_model must be divisible by n_heads.
    n_heads: int = 8

    # ── Feed-Forward hidden size ───────────────────────
    # The FFN expands 256 -> 1024 -> 256. The 4x expansion is the
    # standard ratio; it's where the model "thinks" per token.
    d_ff: int = 1024

    # ── Context window (sequence length) ───────────────
    # How many tokens the model can read at once (its memory).
    # Training samples are chunks of this many tokens.
    context_size: int = 256

    # ── Dropout ────────────────────────────────────────
    # Randomly zeroes 10% of signals during training only.
    # Forces the model NOT to rely on any single path -> less overfitting.
    dropout: float = 0.1

    def __post_init__(self):
        # Safety check — catch a bad config immediately, not 3 files later.
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"

    @property
    def d_head(self) -> int:
        # Dimensions per attention head = 256 / 8 = 32
        return self.d_model // self.n_heads
