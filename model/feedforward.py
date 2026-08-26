# ═══════════════════════════════════════════════════════
# feedforward.py — THE FFN (Feed-Forward Network)
#
# After attention lets tokens TALK to each other, the FFN lets each
# token "THINK" on its own — processing the information it gathered.
#
# Applied to EVERY position independently (same weights everywhere).
#
# SHAPE: d_model -> d_ff -> d_model  (256 -> 1024 -> 256)
#   - Expand to 1024: gives room to compute richer features.
#   - GELU: the non-linearity (smoother cousin of ReLU, GPT-standard).
#   - Compress back to 256: so the next block can stack on top.
# ═══════════════════════════════════════════════════════

import torch.nn as nn
from .config import GPTConfig


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            # ── Expand: 256 -> 1024 ────────────────────
            nn.Linear(cfg.d_model, cfg.d_ff),

            # ── Non-linearity ──────────────────────────
            # GELU adds the curve that lets the network learn
            # non-linear patterns. Without it, stacked Linears
            # would collapse into one big Linear (useless).
            nn.GELU(),

            # ── Compress: 1024 -> 256 ──────────────────
            nn.Linear(cfg.d_ff, cfg.d_model),

            # ── Dropout for regularization ─────────────
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        """
        x       : [B, T, d_model]
        returns : [B, T, d_model]  — same shape, each token "thought over"
        """
        return self.net(x)
