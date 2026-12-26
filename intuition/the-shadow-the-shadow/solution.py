import numpy as np

def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    arrow = np.asarray(arrow)
    direction = np.asarray(direction)

    return np.dot(arrow, direction) / np.sqrt(direction[0]**2 + direction[1]**2)

# 𝐿=|𝑎𝑥𝑏𝑥+𝑎𝑦𝑏𝑦|𝑏2𝑥+𝑏2𝑦