import numpy as np

def entropy_and_cross_entropy(P: list[float], Q: list[float]) -> tuple[float, float]:
    """
    Compute entropy of P and cross-entropy between P and Q.
    
    Args:
        P: True probability distribution
        Q: Predicted probability distribution
    
    Returns:
        Tuple of (entropy H(P), cross-entropy H(P,Q))
    """
    # Your code here
    P = np.array(P) + 1e-12
    Q = np.array(Q) + 1e-12

    entropy = - np.sum(P * np.log(P))
    cross_entropy = - np.sum(P * np.log(Q))

    # if all([q_i != 0 for q_i in Q]):
    #     cross_entropy = - np.sum(P * np.log(Q))
    # else:
    #     for i in range(len(P)):
    #         if P[i] > 0 and Q[i] == 0:
    #             cross_entropy = float('inf')
        
    return entropy, cross_entropy