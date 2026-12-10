import torch

class DropoutLayer:
    def __init__(self, p: float):
        """Initialize the dropout layer.
        
        Attributes to set:
            self.p: the dropout rate
            self.mask: stores the dropout mask (initially None)
        """
        self.p = p
        self.mask = None

        if not (0 <= self.p < 1):
            raise ValueError

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """Forward pass of the dropout layer.
        
        Generate a new mask on each training forward pass and store it in self.mask.
        """
        if self.p is None:
            raise ValueError

        if training:
            mask = (torch.rand(x.shape) > self.p).int()
            self.mask = mask
            return x * self.mask / (1 - self.p)
        else:
            return x

    def backward(self, grad: torch.Tensor) -> torch.Tensor:
        """Backward pass of the dropout layer.
        
        Use the stored self.mask from the most recent forward pass.
        """
        if self.mask is None:
            raise ValueError
        return grad * self.mask / (1 - self.p)