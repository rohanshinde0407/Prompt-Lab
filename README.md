# Minimal Transformer — Attention Mechanism from Scratch

**Author:** Rohan Shinde
**Programme:** AI Engineer & AI Architect Learning Path — Boot Camp 2026
**Phase:** 1 — Project 1

---

## What I Built

Implemented **Scaled Dot-Product Attention** and **Multi-Head Attention** from scratch using only PyTorch — no transformer libraries (no HuggingFace, no `torch.nn.Transformer`).

This is the core building block that powers every modern LLM (GPT, Claude, Gemini, LLaMA).

---

## Folder Structure

```
project1-transformer/
├── src/
│   └── attention.py       # Core implementation
├── tests/
│   └── test_attention.py  # Unit tests
├── requirements.txt
└── README.md
```

---

## What Each Component Does

| Component | Role | Analogy |
|-----------|------|---------|
| **Query (Q)** | What this token is looking for | A search query |
| **Key (K)** | What each token contains / offers | A document title |
| **Value (V)** | The actual content to retrieve | The document body |
| **Scores (Q·Kᵀ)** | How relevant each token is to the query | Search relevance score |
| **÷ √d_k** | Prevents scores from exploding (numerical stability) | Normalising search scores |
| **Softmax** | Converts scores to probabilities (sum = 1) | Ranking results 0–100% |
| **Output (weights·V)** | Weighted blend of Values | Weighted result mix |
| **Multi-Head** | Runs attention N times in parallel across subspaces | Multiple expert reviewers |

---

## Why Divide by √d_k?

When `d_k` is large, the dot products grow large → softmax becomes very "peaked" → gradients vanish.

Dividing by `√d_k` keeps scores in a stable range regardless of embedding size.

```
Without scaling: softmax([100, 0, 0]) → [1.0, 0.0, 0.0]  ← gradient dies
With scaling:    softmax([2.5, 0, 0]) → [0.92, 0.04, 0.04] ← gradient flows
```

---

## Why Multi-Head?

A single attention head can only capture one type of relationship at a time.

Multi-head runs `h` attention heads in parallel, each learning different patterns:
- Head 1 might track **syntactic relationships** (subject → verb)
- Head 2 might track **semantic relationships** (word → meaning)
- Head 3 might track **positional relationships** (nearby tokens)

Results are concatenated and projected back to `d_model`.

---

## How to Run

### Install dependencies
```bash
pip install torch pytest
```

### Run the attention test
```bash
python src/attention.py
```

### Run unit tests
```bash
pytest tests/ -v
```

### Expected output
```
── Single-Head Attention ──
  Input shape:         torch.Size([2, 5, 64])
  Output shape:        torch.Size([2, 5, 64])
  Attention weights:   torch.Size([2, 5, 5])
  Weights sum to 1:    1.0000

── Multi-Head Attention ──
  Output shape:        torch.Size([2, 5, 64])
  Attention weights:   torch.Size([2, 4, 5, 5])
  Num heads:           4
  d_k per head:        16

✅ All tests passed — Attention mechanism working correctly.
```

---

## Key Learnings

- Attention is just a **weighted average** of values — simple but powerful
- Scaling by `√d_k` is critical for training stability
- Multi-head attention lets the model learn multiple relationship types in parallel
- This mechanism alone is what replaced RNNs and powers all modern LLMs

---

## References
- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need — Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762)
- [MIT Introduction to Deep Learning](http://introtodeeplearning.com/)
