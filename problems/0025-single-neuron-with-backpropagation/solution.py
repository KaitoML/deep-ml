import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    out = 1 / (1 + np.exp(-z))
    return out

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    n_samples = features.shape[0]
    mse_values = []
    for i in range(epochs):
        # forward
        z = features @ initial_weights + initial_bias
        yhat = sigmoid(z)
        err = yhat - labels 
        sqerr = err**2
        mse = np.mean(sqerr)
        mse_values.append(mse)

        # backward
        dsqerr = 1 / n_samples
        derr = 2 * err * dsqerr
        dyhat = 1 * derr
        dz = sigmoid(z) * (1 - sigmoid(z)) * dyhat
        dw = features.T @ dz 
        db = np.sum(dz)

        # step
        initial_weights -= learning_rate * dw
        initial_bias -= learning_rate * db

    updated_weights = initial_weights
    updated_bias = initial_bias
    return updated_weights, updated_bias, mse_values