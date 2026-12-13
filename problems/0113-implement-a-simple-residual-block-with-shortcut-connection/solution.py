import numpy as np

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # Your code here
    def relu(x):
        return np.maximum(0, x)

    x_proj = x.copy() # (1, n_in)

    z1 = x @ w1.T # (1, n_hidden)
    a1 = relu(z1)
    z2 = a1 @ w2.T # (1, n_out)
    a2 = relu(z2 + x_proj)
    return a2