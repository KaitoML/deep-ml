import numpy as np

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    X_proj1 = X.copy()

    batch_size, seq_len, d_model = X.shape
    Q = X @ weights['W_q'] # (bsize, seq_len, d_model)
    K = X @ weights['W_k'] # (bsize, seq_len, d_model)
    V = X @ weights['W_v'] # (bsize, seq_len, d_model)

    head_size = d_model // num_heads

    # (batch_size, num_heads, seq_len, head_size)
    Q = Q.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)
    K = K.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)
    V = V.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)

    attn_scores = Q @ K.transpose(0, 1, 3, 2) / head_size**0.5 # (bsize, num_heads, seq_len, seq_len)

    def softmax(z: np.ndarray) -> np.ndarray:
        z = z - np.max(z, axis=-1, keepdims=True)
        out = np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True)
        return out

    attn_weights = softmax(attn_scores) # (bsize, num_heads, seq_len, seq_len)
    attn_outputs = attn_weights @ V # (bsize, num_heads, seq_len, head_size)

    attn_outputs = attn_outputs.transpose(0, 2, 1, 3) # (bsize, seq_len, num_heads, head_size)
    attn_outputs = attn_outputs.reshape(batch_size, seq_len, d_model)
    attn_outputs = attn_outputs @ weights['W_o']

    # residual connection
    attn_outputs += X_proj1 # (bsize, seq_len, d_model)

    # layernorm
    normalized = (attn_outputs - np.mean(attn_outputs, axis=-1, keepdims=True)) / np.sqrt(np.var(attn_outputs, axis=-1, keepdims=True) + eps) # (bsize, seq_len, d_model)
    normalized = normalized * weights['gamma1'] + weights['beta1']
    X_proj2 = normalized.copy()

    # feedforward
    def relu(z: np.ndarray) -> np.ndarray:
        out = np.maximum(0, z)
        return out

    linear1 = normalized @ weights['W1'] + weights['b1'] # (bsize, seq_len, d_ff)
    linear1 = relu(linear1) # (bsize, seq_len, d_ff)
    linear2 = linear1 @ weights['W2'] + weights['b2'] # (bsize, seq_len, d_model)

    # residual connection 2
    out = linear2 + X_proj2

    # layernorm 2
    normalized = (out - np.mean(out, axis=-1, keepdims=True)) / np.sqrt(np.var(out, axis=-1, keepdims=True) + eps) # (bsize, seq_len, d_model)
    normalized = normalized * weights['gamma2'] + weights['beta2']

    return normalized


