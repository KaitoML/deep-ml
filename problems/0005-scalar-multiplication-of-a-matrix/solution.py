def scalar_multiply(matrix: list[list[int|float]], scalar: int|float) -> list[list[int|float]]:
    # Your code here
    out = []
    for row in matrix:
        new_row = []
        for val in row:
            new_row.append(val * scalar)
        out.append(new_row)
    return out