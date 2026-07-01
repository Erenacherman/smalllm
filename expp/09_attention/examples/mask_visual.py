# Visualizing a lower-triangular matrix.
import torch

if __name__ == "__main__":
    print("Lower triangular matrix (tril):
", torch.tril(torch.ones(4, 4)))
