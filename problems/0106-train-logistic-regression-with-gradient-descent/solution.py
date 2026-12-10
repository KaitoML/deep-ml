import numpy as np

def sigmoid(z: np.array) -> np.array:
    # z = np.clip(z, -500, 500)
    out = 1 / (1 + np.exp(-z))
    return out

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here

    # params
    n_samples, n_features = X.shape
    bias = np.ones((n_samples, 1))
    X = np.hstack([bias, X]) # (n_samples, n_features+1)
    theta = np.zeros((X.shape[1], 1)) # (n_features+1, 1)
    y = np.expand_dims(y, axis=1) # (n_samples, 1)
    
    losses = []
    for i in range(iterations):
        # forward
        z = X @ theta # (n_samples, 1)
        yhat = sigmoid(z) 
        loss = -np.sum(y * np.log(yhat) + (1-y)*np.log(1-yhat))
        losses.append(loss)

        # backward
        dyhat = -y/yhat + (1-y)/(1-yhat) # (n_samples, 1)
        dz = sigmoid(z) * (1 - sigmoid(z)) * dyhat # (n_samples, 1)
        dtheta = X.T @ dz # (n_features+1, 1)

        # optimizer step
        theta -= learning_rate * dtheta
    
    theta = np.squeeze(theta)
    return (np.round(theta, 4), np.round(losses, 4))


