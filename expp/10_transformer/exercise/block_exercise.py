import torch
import torch.nn as nn

class SimpleLN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        # TODO: Implement manual layer norm normalization over final dimension
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + 1e-5) + self.beta

if __name__ == "__main__":
    ln = SimpleLN(4)
    x = torch.randn(2, 4)
    assert ln(x).shape == (2, 4)
    print("LayerNorm Exercise Pass!")
