import numpy as np


def backprop_chain(a0: float, y: float, w: list, b: list) -> dict:
    """
    Compute gradients of C = (a_L - y)^2 with respect to each weight and bias
    in a chain network where every layer has a single sigmoid neuron.

    Args:
        a0: input activation (scalar)
        y: target value (scalar)
        w: list of L weights
        b: list of L biases

    Returns:
        Dictionary with keys 'dW' and 'dB', each a list of L floats rounded to 6 places.
    """

    # Your code here
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    # Assuming 2 layers:
    # z1 = a0 * w1 + b1
    # a1 = sigoid(z1)
    # z2 = a1 * w2 + b2
    # a2 = sigmoid(z2)
    # err = a2 - y
    # loss = err**2

    # derr = 2 * err
    # da2 = 1 * derr
    # dz2 = sigmoid(z2) * (1 - sigmoid(z2)) * da2
    # dw2 = a1 * dz2
    # db2 = 1 * dz2
    # da1 = w2 * dz2
    # dz1 = sigmoid(z1) * (1 - sigmoid(z1)) * da1
    # dw1 = a0 * dz1
    # db1 = 1 * dz1

    L = len(w)
    cache = {'a0': a0}  # (w, b, z, a)
    grads = {}

    # forward
    for i in range(len(w)):
        z = cache['a' + str(i)] * w[i] + b[i]
        a = sigmoid(z)

        cache['z' + str(i + 1)] = z
        cache['a' + str(i + 1)] = a
        cache['w' + str(i + 1)] = w[i]
        cache['b' + str(i + 1)] = b[i]

    err = cache['a' + str(len(w))] - y
    loss = err ** 2

    # backward
    dw_list = []
    db_list = []

    derr = 2 * err
    da_L = 1 * derr
    dz_L = sigmoid(cache['z' + str(L)]) * (1 - sigmoid(cache['z' + str(L)])) * da_L
    dw_L = cache['a' + str(L - 1)] * dz_L
    db_L = dz_L

    grads['da' + str(L)] = da_L
    grads['dz' + str(L)] = dz_L
    grads['dw' + str(L)] = dw_L
    grads['db' + str(L)] = db_L

    dw_list.append(float(np.round(dw_L, 6)))
    db_list.append(float(np.round(db_L, 6)))

    for i in range(len(w) - 1, 0, -1):
        da = cache['w'+str(i+1)] * grads['dz'+str(i+1)]
        dz = sigmoid(cache['z' + str(i)]) * (1 - sigmoid(cache['z' + str(i)])) * da
        dw = cache['a' + str(i - 1)] * dz
        db = dz

        grads['da' + str(i)] = da
        grads['dz' + str(i)] = dz
        grads['dw' + str(i)] = dw
        grads['db' + str(i)] = db

        dw_list.append(float(np.round(dw, 6)))
        db_list.append(float(np.round(db, 6)))

    dw_list.reverse()
    db_list.reverse()
    output = {'dW': dw_list, 'dB': db_list}

    return output