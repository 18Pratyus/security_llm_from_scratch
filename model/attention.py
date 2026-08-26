# ═══════════════════════════════════════════════════════
# attention.py — MASKED MULTI-HEAD SELF-ATTENTION
#
# THE HEART of the Transformer. This is where each token looks at
# the OTHER tokens and decides "who do I need to pay attention to?"
#
# "Self"   : tokens attend to other tokens in the SAME sequence.
# "Masked" : a token can only see the PAST, never the future.
#            This is what makes the model GENERATIVE (predicts forward).
# "Multi-head": we run attention 8 times in parallel, each head
#            focusing on a different kind of relationship.
#
# FLOW: x -> Q,K,V -> scores = QK^T -> mask -> softmax -> *V -> mix heads
# ═══════════════════════════════════════════════════════

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import GPTConfig


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_head        # 32
        self.d_model = cfg.d_model       # 256

        # ── Q, K, V projections ────────────────────────
        # One big Linear produces all three at once (efficient),
        # then we split. Output 3*d_model so we can chop into Q,K,V.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)

        # ── Output projection ──────────────────────────
        # After heads are recombined, mix them back into d_model.
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # ── Dropouts ───────────────────────────────────
        self.attn_dropout = nn.Dropout(cfg.dropout)   # on attention weights
        self.resid_dropout = nn.Dropout(cfg.dropout)  # on final output

        # ── Causal mask (fixed, not learned) ───────────
        # Lower-triangular matrix of 1s. Position i may attend to
        # positions <= i only. Saved with the model but not trained.
        mask = torch.tril(torch.ones(cfg.context_size, cfg.context_size))
        self.register_buffer("causal_mask", mask.bool())

    def forward(self, x):
        """
        x       : [B, T, d_model]
        returns : [B, T, d_model]  same shape — each token now enriched
                  with context gathered from the tokens it attended to.
        """
        B, T, C = x.shape

        # ── Step 1: project to Q, K, V ─────────────────
        # [B, T, 3C] -> three [B, T, C]
        q, k, v = self.qkv(x).split(self.d_model, dim=2)

        # ── Step 2: reshape into heads ─────────────────
        # [B, T, C] -> [B, n_heads, T, d_head]
        # We move heads to dim 1 so each head's attention is independent.
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # ── Step 3: attention scores ───────────────────
        # Q·K^T = how much each token "matches" every other token.
        # Divide by sqrt(d_head) to keep scores from exploding.
        # [B, h, T, d_head] @ [B, h, d_head, T] = [B, h, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # ── Step 4: apply causal mask ──────────────────
        # Block future positions: set them to -inf so softmax -> 0.
        scores = scores.masked_fill(
            ~self.causal_mask[:T, :T], float("-inf")
        )

        # ── Step 5: softmax -> attention weights ───────
        # Each row sums to 1: "how I distribute my attention."
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        # ── Step 6: weighted sum of V ──────────────────
        # Gather info from attended tokens. [B,h,T,T] @ [B,h,T,d_head]
        out = attn @ v                       # [B, h, T, d_head]

        # ── Step 7: recombine heads ────────────────────
        # [B, h, T, d_head] -> [B, T, C]  (concat heads back together)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # ── Step 8: output projection + dropout ────────
        out = self.proj(out)
        return self.resid_dropout(out)
