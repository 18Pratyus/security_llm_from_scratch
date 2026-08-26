# ═══════════════════════════════════════════════════════
# model.py — THE FULL GPT (assembles every component)
#
# This is the complete decoder-only Transformer. It glues together:
#   Embedding  ->  N x Block  ->  final LayerNorm  ->  output head
#
# FLOW (end to end):
#   token_ids [B,T]
#     -> Embedding         (numbers -> vectors + position)   [B,T,256]
#     -> Block x 6         (attention + FFN, stacked)         [B,T,256]
#     -> final LayerNorm   (stabilize)                        [B,T,256]
#     -> lm_head (Linear)  (vector -> score per vocab token)  [B,T,32000]
#     -> logits            (raw next-token scores)
#
# If targets are given, it also returns the cross-entropy loss.
# ═══════════════════════════════════════════════════════

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import GPTConfig
from .embedding import Embedding
from .block import Block


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        # ── 1. Embedding (numbers -> vectors + position) ──
        self.embedding = Embedding(cfg)

        # ── 2. The stack of Transformer blocks ─────────
        # nn.ModuleList holds 6 independent blocks; data flows through
        # them in order. This is the "depth" of the model.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])

        # ── 3. Final LayerNorm ─────────────────────────
        # One last stabilization before producing scores.
        self.norm_final = nn.LayerNorm(cfg.d_model)

        # ── 4. Output head (vector -> vocab scores) ────
        # Maps each 256-dim vector to 32000 scores (one per token).
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # ── Weight tying ───────────────────────────────
        # Share weights between input embedding and output head.
        # Saves ~8M params and usually improves quality — input and
        # output token spaces are the same vocabulary, so reuse them.
        self.lm_head.weight = self.embedding.token_emb.weight

        # ── Initialize weights (good starting point) ───
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Small random init -> stable training start. GPT-2 style.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        """
        token_ids : [B, T]            input token ids
        targets   : [B, T] or None    the correct next tokens (training)
        returns   : (logits, loss)
                    logits [B, T, vocab_size]; loss is None at inference.
        """
        # ── Embed -> blocks -> norm ────────────────────
        x = self.embedding(token_ids)          # [B, T, d_model]
        for block in self.blocks:
            x = block(x)                       # [B, T, d_model]
        x = self.norm_final(x)

        # ── Project to vocabulary scores ───────────────
        logits = self.lm_head(x)               # [B, T, vocab_size]

        # ── Compute loss if targets provided ───────────
        loss = None
        if targets is not None:
            # Flatten: [B,T,vocab] -> [B*T, vocab], [B,T] -> [B*T]
            # Cross-entropy compares predicted next-token vs the truth.
            # .reshape (not .view) — targets may be a non-contiguous slice
            # (e.g. seq[:, 1:] from the data loader); reshape handles that.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss

    # ── Parameter counter (handy for sanity checks) ────
    def num_params(self):
        n = sum(p.numel() for p in self.parameters())
        # subtract tied head (counted once already via embedding)
        return n
