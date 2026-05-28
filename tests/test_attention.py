import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from attention import scaled_dot_product_attention, MultiHeadAttention


# ─────────────────────────────────────────────────────────────
# Tests — Scaled Dot-Product Attention
# ─────────────────────────────────────────────────────────────

def test_single_head_output_shape():
    Q = K = V = torch.rand(2, 5, 64)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 5, 64), "Output shape mismatch"


def test_attention_weights_sum_to_one():
    Q = K = V = torch.rand(2, 5, 64)
    _, weights = scaled_dot_product_attention(Q, K, V)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), \
        "Attention weights should sum to 1"


def test_attention_weights_non_negative():
    Q = K = V = torch.rand(2, 5, 64)
    _, weights = scaled_dot_product_attention(Q, K, V)
    assert (weights >= 0).all(), "Attention weights should be non-negative"


# ─────────────────────────────────────────────────────────────
# Tests — Multi-Head Attention
# ─────────────────────────────────────────────────────────────

def test_multi_head_output_shape():
    x = torch.rand(2, 5, 64)
    mha = MultiHeadAttention(d_model=64, num_heads=4)
    out, weights = mha(x, x, x)
    assert out.shape == (2, 5, 64), "MHA output shape mismatch"


def test_multi_head_weights_shape():
    x = torch.rand(2, 5, 64)
    mha = MultiHeadAttention(d_model=64, num_heads=4)
    _, weights = mha(x, x, x)
    assert weights.shape == (2, 4, 5, 5), "MHA weights shape mismatch"


def test_invalid_heads_raises_error():
    with pytest.raises(AssertionError):
        MultiHeadAttention(d_model=64, num_heads=5)  # 64 not divisible by 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
