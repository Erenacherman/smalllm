import torch
import torch.nn as nn

class MyMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # TODO: Define a linear layer mapping dim -> dim
        self.net = nn.Linear(dim, dim)
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = MyMLP(8)
    assert model(torch.randn(2, 8)).shape == (2, 8)
    print("MLP Exercise Pass!")
