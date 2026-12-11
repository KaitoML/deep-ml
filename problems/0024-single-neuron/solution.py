import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    features = np.array(features)
    weight = np.array(weights)
    labels = np.array(labels)

    scores = features @ weight + bias
    probabilities = 1 / (1 + np.exp(-scores))
    mse = np.round(np.mean(np.square(probabilities - labels)), 4)

    probabilities = [round(num, 4) for num in probabilities]
     
    return probabilities, mse