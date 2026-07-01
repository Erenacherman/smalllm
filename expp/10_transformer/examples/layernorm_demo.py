# Manual LayerNorm comparison.
import torch
import torch.nn as nn

if __name__ == "__main__":
    x = torch.randn(2, 3, 4)
    ln = nn.LayerNorm(4)
    print("Normalized out:
", ln(x))
