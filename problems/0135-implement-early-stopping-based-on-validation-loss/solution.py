from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    best_epoch = 0

    count = 0 
    for i in range(1, len(val_losses)):
        if round(val_losses[best_epoch] - val_losses[i], 2) <= min_delta:
            count += 1
            if count >= patience:
                return (i, best_epoch)
        else:
            count = 0
            best_epoch = i 
    
    return (len(val_losses) - 1, best_epoch)

