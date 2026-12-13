def min_max(x: list[float]) -> list[float]:
    """
    Perform Min-Max normalization to scale values to [0, 1].
    
    Args:
        x: A list of numerical values
    
    Returns:
        A new list with values normalized to [0, 1]
    """
    # Your code here
    minimum = min(x)
    maximum = max(x)
    
    outs = []
    for x_i in x:
        normalized = (x_i - minimum) / (maximum - minimum)
        outs.append(normalized)

    return outs