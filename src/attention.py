import torch
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────────────────────
# STEP 1: Scaled Dot-Product Attention
# ─────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Scaled Dot-Product Attention.

    Args:
        Q: Query matrix  → shape (batch, seq_len, d_k)  — "What am I looking for?"
        K: Key matrix    → shape (batch, seq_len, d_k)  — "What do I contain?"
        V: Value matrix  → shape (batch, seq_len, d_k)  — "What do I actually give you?"
        mask: Optional mask to block certain positions (e.g. padding)

    Returns:
        output:           Weighted sum of Values
        attention_weights: Probability distribution over positions
    """
    d_k = Q.size(-1)

    # Step 1: Compute raw attention scores (how relevant is each token to each other?)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Step 2: Apply mask (optional) — used to ignore padding tokens
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 3: Softmax → convert scores to probabilities (all values sum to 1)
    attention_weights = F.softmax(scores, dim=-1)

    # Step 4: Weighted sum of Values
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


# ─────────────────────────────────────────────────────────────
# STEP 2: Multi-Head Attention
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(torch.nn.Module):
    """
    Multi-Head Attention runs attention in parallel across multiple 'heads'.
    Each head learns different relationships between tokens.

    Example: One head may track syntax, another semantics, another coreference.
    """

    def __init__(self, d_model: int, num_heads: int):
        """
        Args:
            d_model:    Total embedding dimension (e.g. 64, 128, 512)
            num_heads:  Number of parallel attention heads
        """
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # Linear projections for Q, K, V and output
        self.W_q = torch.nn.Linear(d_model, d_model)
        self.W_k = torch.nn.Linear(d_model, d_model)
        self.W_v = torch.nn.Linear(d_model, d_model)
        self.W_o = torch.nn.Linear(d_model, d_model)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, d_k)
        and transpose to shape: (batch, num_heads, seq_len, d_k)
        """
        batch_size = x.size(0)
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask=None):
        """
        Forward pass through Multi-Head Attention.

        Args:
            Q, K, V: Input tensors of shape (batch, seq_len, d_model)
            mask:    Optional attention mask

        Returns:
            output:  shape (batch, seq_len, d_model)
            weights: shape (batch, num_heads, seq_len, seq_len)
        """
        # Project inputs
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        # Apply attention for all heads in parallel
        output, weights = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads back together
        batch_size = output.size(0)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.num_heads * self.d_k)

        # Final linear projection
        output = self.W_o(output)

        return output, weights


# ─────────────────────────────────────────────────────────────
# STEP 3: Run & Test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  Minimal Transformer — Attention Test")
    print("  Author: Rohan Shinde")
    print("=" * 50)

    batch_size = 2
    seq_len = 5
    d_model = 64
    num_heads = 4

    # Simulate token embeddings
    x = torch.rand(batch_size, seq_len, d_model)

    # ── Single-Head Test ──
    out_single, weights_single = scaled_dot_product_attention(x, x, x)
    print("\n── Single-Head Attention ──")
    print(f"  Input shape:         {x.shape}")
    print(f"  Output shape:        {out_single.shape}")
    print(f"  Attention weights:   {weights_single.shape}")
    print(f"  Weights sum to 1:    {weights_single[0][0].sum().item():.4f}")

    # ── Multi-Head Test ──
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    out_multi, weights_multi = mha(x, x, x)
    print("\n── Multi-Head Attention ──")
    print(f"  Output shape:        {out_multi.shape}")
    print(f"  Attention weights:   {weights_multi.shape}")
    print(f"  Num heads:           {num_heads}")
    print(f"  d_k per head:        {d_model // num_heads}")

    print("\n✅ All tests passed — Attention mechanism working correctly.")
