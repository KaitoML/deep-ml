import numpy as np

def huber_loss(y_true, y_pred, delta=1.0):
    """
    Compute the Huber Loss between true and predicted values.

    Args:
        y_true (float | list[float]): Ground truth values
        y_pred (float | list[float]): Predicted values
        delta (float): Transition threshold between MSE and MAE behavior

    Returns:
        float: Average Huber loss
    """
    # Your code here
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    err = y_true - y_pred

    losses = np.where(
        np.abs(err) <= delta,
        1/2 * err**2,
        delta * (np.abs(err) - delta/2)
    )
    loss = np.mean(losses)
    return loss