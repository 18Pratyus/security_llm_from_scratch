# ═══════════════════════════════════════════════════════
# block.py — ONE TRANSFORMER BLOCK (attention + FFN glued together)
#
# This is the unit we STACK n_layers times (6) to build the model.
#
# Two sub-layers, each wrapped with:
#   - LayerNorm  : keeps values stable (mean≈0, std≈1) before the sublayer
#   - Residual (+): x + sublayer(x) — a "safety highway" so gradients
#                   flow even through deep stacks (prevents vanishing).
#
# WE USE PRE-NORM (norm BEFORE the sublayer):
#       x = x + Attention(Norm(x))
#       x = x + FFN(Norm(x))
#   Modern GPTs use pre-norm because it trains far more stably than
#   the original post-norm. (Your old transformer.py used post-norm.)
# ═══════════════════════════════════════════════════════

import torch.nn as nn
from .config import GPTConfig
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()

        # ── Sub-layer 1: communication (attention) ─────
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn  = MultiHeadAttention(cfg)

        # ── Sub-layer 2: computation (FFN) ─────────────
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn   = FeedForward(cfg)

    def forward(self, x):
        """
        x       : [B, T, d_model]
        returns : [B, T, d_model]  — same shape, so blocks stack cleanly.
        """
        # ── Attention sub-layer (with residual) ────────
        # Tokens look at each other and gather context.
        x = x + self.attn(self.norm1(x))

        # ── FFN sub-layer (with residual) ──────────────
        # Each token thinks over what it gathered.
        x = x + self.ffn(self.norm2(x))

        return x
