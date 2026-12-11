import math

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    scores = [s - max(scores) for s in scores]
    out = []
    sum_exp = sum([math.exp(s) for s in scores])
    for s in scores:
        prob = math.exp(s) / sum_exp
        out.append(prob)

    return out
        