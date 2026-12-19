import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    softmax = np.exp(scores) / np.sum(np.exp(scores))
    logSoftmax = np.log(softmax)
    return logSoftmax