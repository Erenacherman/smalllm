import torch
import torch.nn as nn
import math

class CustomLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t() + self.bias

class CustomEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight[x]

if __name__ == "__main__":
    lin = CustomLinear(4, 2)
    emb = CustomEmbedding(10, 4)
    print("Custom layers initialized successfully.")
