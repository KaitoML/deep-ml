import numpy as np

def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """
    # Your code here
    def swish(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        out = z / (1 + np.exp(-z))
        return out
    
    split = len(x.T) // 2
    x1 = x[:, :split]
    x2 = x[:, split:]
    scores = x1 * swish(x2)
    return scores