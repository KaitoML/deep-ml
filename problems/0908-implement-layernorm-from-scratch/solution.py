import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.sum((x - mean)**2, dim=-1, keepdim=True) / x.shape[-1]
    return gamma * ((x - mean)/torch.sqrt(var+eps)) + beta