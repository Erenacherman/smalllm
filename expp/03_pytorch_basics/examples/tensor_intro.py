# Basic tensor creation and manipulation.
import torch

if __name__ == "__main__":
    t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print("Tensor shape:", t.shape)
    print("Reshaped:
", t.view(4, 1))
