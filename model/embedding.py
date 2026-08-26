# ═══════════════════════════════════════════════════════
# embedding.py — STAGE 4 of the factory: NUMBERS -> VECTORS
#
# Two jobs combined here:
#   1. Token Embedding    : each token ID -> a learnable vector (its meaning)
#   2. Positional Embedding: add WHERE the token sits (word order)
#
# WHY both:
#   - A bare ID like 185 means nothing. The embedding vector is a
#     LEARNABLE meaning — backprop shapes it so similar words sit near.
#   - A Transformer reads all tokens in parallel, so without position
#     info it can't tell "dog bites man" from "man bites dog".
#
# NOTE: We use LEARNED positional embeddings (like GPT-2), not the
#       fixed sin/cos formula. Simpler, and the model learns the best
#       position representation itself.
# ═══════════════════════════════════════════════════════

import torch
import torch.nn as nn
from .config import GPTConfig


class Embedding(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()

        # ── Token embedding table ──────────────────────
        # Shape: [vocab_size, d_model] = [32000, 256]
        # Row i = the meaning-vector for token id i. All learnable.
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # ── Positional embedding table ─────────────────
        # Shape: [context_size, d_model] = [256, 256]
        # Row p = a vector representing "this is position p".
        self.pos_emb = nn.Embedding(cfg.context_size, cfg.d_model)

        # ── Dropout ────────────────────────────────────
        # Regularize the combined embedding before it enters the blocks.
        self.dropout = nn.Dropout(cfg.dropout)

        self.context_size = cfg.context_size

    def forward(self, token_ids):
        """
        token_ids : [B, T]  batch of token-id sequences (integers)
        returns   : [B, T, d_model]  meaning + position, ready for blocks
        """
        B, T = token_ids.shape
        assert T <= self.context_size, \
            f"sequence length {T} exceeds context_size {self.context_size}"

        # ── Look up each token's meaning vector ────────
        # [B, T] -> [B, T, d_model]
        tok = self.token_emb(token_ids)

        # ── Build position ids 0,1,2,...,T-1 and look up ──
        # [T] -> [T, d_model], broadcasts across the batch
        positions = torch.arange(T, device=token_ids.device)
        pos = self.pos_emb(positions)

        # ── Add them: meaning + position ───────────────
        # Now every vector knows BOTH what the token is AND where it is.
        x = tok + pos
        return self.dropout(x)
