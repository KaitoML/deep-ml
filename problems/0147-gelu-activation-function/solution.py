import numpy as np

def GeLU(x: np.ndarray) -> np.ndarray:
    # Your code here
    GE = 1 + np.tanh(np.sqrt(2/np.pi)*(x + 0.044715*x**3))
    return 0.5 * x * GE