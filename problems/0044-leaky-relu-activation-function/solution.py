def leaky_relu(z: float, alpha: float = 0.01) -> float|int:
    # Your code here
    out = max(alpha * z, z)
    return out
