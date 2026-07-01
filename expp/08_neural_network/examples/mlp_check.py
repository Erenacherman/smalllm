# Verify manual MLP execution.
import torch
import torch.nn as nn

if __name__ == "__main__":
    x = torch.randn(2, 4)
    linear = nn.Linear(4, 8)
    out = torch.relu(linear(x))
    print("MLP Output shape:", out.shape)
