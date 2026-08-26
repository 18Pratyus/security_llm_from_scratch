# ═══════════════════════════════════════════════════════
# 04_generate.py — TALK TO YOUR TRAINED MODEL (inference)
#
# Loads checkpoints/best.pt + my_tokenizer.json, then generates text
# autoregressively (one token at a time, feeding each back in).
#
# THE BIG LESSON (fixes your old toy's "park in park ran" loop):
#   Do NOT use greedy/argmax. Use SAMPLING with:
#     • temperature        — randomness dial (0.7–0.9 sweet spot)
#     • top-k              — only consider the k most likely tokens
#     • top-p (nucleus)    — smallest set of tokens summing to p
#     • repetition_penalty — directly punishes repeating tokens
#   Together these stop the infinite loops greedy decoding causes.
#
# SAFE: read-only. Does not touch training, configs, or the .bin files.
#
# RUN (after training finishes):  python3 04_generate.py
# ═══════════════════════════════════════════════════════

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT, GPTConfig

# ── CONFIG ─────────────────────────────────────────────
# USE_SFT = True  -> load the fine-tuned Q→A model (sft.pt) and wrap the
#                    prompt in the SAME template it was trained on. Use this
#                    after running 05_sft.py — it makes the model ANSWER.
# USE_SFT = False -> load the raw pre-trained model (best.pt) which only
#                    AUTOCOMPLETES text. This is the old behavior.
USE_SFT        = True
CKPT_PATH      = "checkpoints/sft.pt" if USE_SFT else "checkpoints/best.pt"
TOKENIZER_PATH = "my_tokenizer.json"

# This MUST match PROMPT_TEMPLATE in 05_sft.py exactly, or the SFT model
# sees a format it was never trained on and falls back to autocomplete.
PROMPT_TEMPLATE = "### Question:\n{q}\n\n### Answer:\n"

# Decoding settings — tune these to change the "personality"
PROMPT             = "provide me more huge payloads for sql injection"
MAX_NEW_TOKENS     = 80
TEMPERATURE        = 0.5     # <1 = safer, >1 = wilder. 0.7–0.9 is good.
TOP_K              = 20      # keep only top-40 tokens each step (0 = off)
TOP_P              = 0.9     # nucleus: smallest set summing to 0.9 (0 = off)
REPETITION_PENALTY = 1.3     # >1 discourages repeats (1.0 = off)


# ── Load tokenizer + model from checkpoint ─────────────
def load():
    tok = Tokenizer.from_file(TOKENIZER_PATH)

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    # rebuild the exact model shape that was trained
    cfg = GPTConfig(**ckpt["model_cfg"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded model (step {ckpt.get('step','?')}, "
          f"val_loss {ckpt.get('val_loss',0):.4f}, vocab {cfg.vocab_size})")
    return tok, model, cfg


# ── One filtered, sampled next token ───────────────────
def sample_next(logits, generated_ids):
    # logits: [vocab]  raw scores for the next token

    # 1. Repetition penalty — lower the score of already-used tokens
    if REPETITION_PENALTY != 1.0 and generated_ids:
        for tid in set(generated_ids):
            logits[tid] /= REPETITION_PENALTY

    # 2. Temperature — flatten/sharpen the distribution
    logits = logits / max(TEMPERATURE, 1e-6)

    # 3. Top-k — keep only the k highest logits
    if TOP_K > 0:
        kth = torch.topk(logits, TOP_K).values[-1]
        logits[logits < kth] = float("-inf")

    # 4. Top-p (nucleus) — keep smallest set summing to p
    if TOP_P > 0.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > TOP_P
        remove[1:] = remove[:-1].clone()   # keep the first token over p
        remove[0] = False
        logits[sorted_idx[remove]] = float("-inf")

    # 5. Sample (NOT argmax) — this is what breaks the loops
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


# ── Autoregressive generation ──────────────────────────
@torch.no_grad()
def generate(tok, model, cfg, prompt):
    # SFT model was trained on the template, so feed it the same way.
    # Base model gets the raw prompt (it only autocompletes).
    text = PROMPT_TEMPLATE.format(q=prompt) if USE_SFT else prompt
    ids = tok.encode(text).ids
    eot = tok.token_to_id("<|endoftext|>")

    for _ in range(MAX_NEW_TOKENS):
        # feed only the last context_size tokens (the model's window)
        ctx = torch.tensor([ids[-cfg.context_size:]])
        logits, _ = model(ctx)             # [1, T, vocab]
        next_id = sample_next(logits[0, -1, :].clone(), ids)

        if next_id == eot:                 # model chose to stop
            break
        ids.append(next_id)

    return tok.decode(ids)


if __name__ == "__main__":
    tok, model, cfg = load()
    print("\n" + "=" * 55)
    print(f"PROMPT: {PROMPT!r}")
    print(f"settings: temp={TEMPERATURE} top_k={TOP_K} top_p={TOP_P} "
          f"rep_penalty={REPETITION_PENALTY}")
    print("=" * 55)
    out = generate(tok, model, cfg, PROMPT)
    print(out)
    print("=" * 55)


# ═══════════════════════════════════════════════════════
# ████  HOW TO TUNE / DEBUG  ████
#
# • Output is REPETITIVE / loops:
#     raise REPETITION_PENALTY (1.3 -> 1.5), lower TOP_K (40 -> 20),
#     or raise TEMPERATURE slightly.
# • Output is RANDOM / incoherent gibberish:
#     lower TEMPERATURE (0.8 -> 0.6), lower TOP_P (0.9 -> 0.8).
# • Output is BLAND / too safe:
#     raise TEMPERATURE (0.8 -> 1.0).
#
# REALITY CHECK (795K-token model):
#   It will know cybersec WORDS and phrasing, but won't be fluent or
#   factual like ChatGPT — it's GPT-2-baby scale on tiny data. Coherence
#   improves with (1) more data, (2) more training steps, (3) later SFT.
#   For now: success = recognizable cybersec-flavored text, not perfection.
# ═══════════════════════════════════════════════════════
