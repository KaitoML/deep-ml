def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    axis_dists = [(b[i] - a[i]) for i in range(len(a))]
    distance = (sum([d**2 for d in axis_dists]))**0.5
    return distance
