import numpy as np

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here
    derivatives = {}

    def sigmoid(z):
        z = np.clip(z, -500, 500)
        out = 1 / (1 + np.exp(-z))
        return out
    
    derivatives['sigmoid'] = sigmoid(x) * (1 - sigmoid(x))

    def tanh(z):
        numerator = np.exp(2*z) - 1
        denominator = np.exp(2*z) + 1
        return numerator / denominator
    
    derivatives['tanh'] = 1 - tanh(x)**2

    derivatives['relu'] = (1 if x > 0 else 0)

    return derivatives

    
