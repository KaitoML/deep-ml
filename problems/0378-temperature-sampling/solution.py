import numpy as np

def temperature_sampling(logits: np.ndarray, temperature: float) -> list:
    """
    Compute temperature-scaled softmax probabilities from logits.
    
    Args:
        logits: 1D numpy array of raw model output scores
        temperature: float controlling distribution sharpness
    
    Returns:
        List of probabilities after temperature scaling
    """
    # Your code here
    logits_stable = logits - np.max(logits)
    if temperature <= 0:
        return (logits_stable == np.max(logits_stable)).astype(int)
    probs = np.exp(logits_stable / temperature) / np.sum(np.exp(logits_stable / temperature))
    return probs
