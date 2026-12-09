import torch
import torch.nn.functional as F
from typing import Tuple

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Query, Key, and Value matrices.

    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)

    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v
    return Q, K, V

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)

    Returns:
        Attention output of shape (seq_len, d_k)
    """
    d_k = K.shape[-1]
    attn_scores = Q @ K.transpose(-2, -1) / (d_k**0.5) # (seq_len, seq_len)
    attn_weights = F.softmax(attn_scores, dim=-1) # (seq_len, seq_len)
    out = attn_weights @ V # (seq_len, d_k)
    return out

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    Compute multi-head attention.

    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads

    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq_len, d_model = Q.shape
    head_size = d_model // n_heads

    # (n_heads, seq_len, head_size)
    Q = Q.reshape(seq_len, n_heads, head_size).transpose(0, 1)
    K = K.reshape(seq_len, n_heads, head_size).transpose(0, 1)
    V = V.reshape(seq_len, n_heads, head_size).transpose(0, 1)

    heads_output = self_attention(Q, K, V) # (n_heads, seq_len, head_size)
    heads_output = heads_output.transpose(0, 1).reshape(seq_len, d_model)
    return heads_output