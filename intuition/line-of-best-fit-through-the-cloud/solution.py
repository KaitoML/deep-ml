import numpy as np


def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    xs = np.asarray(xs)
    ys = np.asarray(ys)

    theta = 0

    for i in range(1000):
        yhat = xs * theta
        err = yhat - ys
        sqerr = err ** 2
        loss = np.mean(sqerr)

        dsqerr = 1 / len(ys)  # scalar
        derr = 2 * err * dsqerr  # vec, err shape
        dyhat = 1 * derr  # vec, err shape
        dtheta = xs.T @ dyhat

        theta -= 0.01 * dtheta

    return theta