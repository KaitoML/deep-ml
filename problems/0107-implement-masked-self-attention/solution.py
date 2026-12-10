import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked self-attention.
    """
    d_model = Q.shape[-1]
    attn_scores = Q @ K.T / d_model**0.5
    masked_attn_scores = attn_scores + mask
    attn_weights = torch.nn.functional.softmax(masked_attn_scores, dim=-1)
    return attn_weights @ V