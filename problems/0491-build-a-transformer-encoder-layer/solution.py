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
    batch_size, seq_len, d_model = X.shape
    head_size = d_model // num_heads

    X_proj1 = X.copy()

    Q = X @ weights['W_q'] # (batch_size, seq_len, d_model)
    K = X @ weights['W_k'] # (batch_size, seq_len, d_model)
    V = X @ weights['W_v'] # (batch_size, seq_len, d_model)

    # Q, K, V: (batch_size, num_heads, seq_len, head_size)
    Q = Q.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)
    K = K.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)
    V = V.reshape(batch_size, seq_len, num_heads, head_size).transpose(0, 2, 1, 3)

    def softmax(z: np.ndarray) -> np.ndarray:
        z = z - np.max(z, axis=-1, keepdims=True)
        z_exp = np.exp(z)
        return z_exp / np.sum(z_exp, axis=-1, keepdims=True)

    attn_scores = Q @ K.transpose(0, 1, 3, 2) / head_size**0.5 # (batch_size, num_heads, seq_len, seq_len)
    attn_weights = softmax(attn_scores) # (batch_size, num_heads, seq_len, seq_len)
    attn_outs = attn_weights @ V # (batch_size, num_heads, seq_len, head_size)
    attn_outs = attn_outs.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model) 
    attn_outs = attn_outs @ weights['W_o'] # (batch_size, seq_len, d_model)

    # Add & Norm 1
    attn_outs += X_proj1 # (batch_size, seq_len, d_model)
    normalized = (attn_outs - np.mean(attn_outs, axis=-1, keepdims=True)) / np.sqrt(np.var(attn_outs, axis=-1, keepdims=True) + eps)
    normalized = normalized * weights['gamma1'] + weights['beta1'] # (batch_size, seq_len, d_model)
    X_proj2 = normalized.copy() # (batch_size, seq_len, d_model)

    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    linear1 = relu(normalized @ weights['W1'] + weights['b1']) # (batch_size, seq_len, d_ff)
    linear2 = linear1 @ weights['W2'] + weights['b2'] # (batch_size, seq_len, d_model)

    # Add & Norm 2
    out = linear2 + X_proj2 # (batch_size, seq_len, d_model)
    normalized = (out - np.mean(out, axis=-1, keepdims=True)) / np.sqrt(np.var(out, axis=-1, keepdims=True) + eps)
    normalized = normalized * weights['gamma2'] + weights['beta2']
    return normalized

