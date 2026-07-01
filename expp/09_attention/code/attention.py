import torch
import torch.nn as nn
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Calculate scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C)
        
        # Apply mask
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v
        return self.out_proj(out)

if __name__ == "__main__":
    layer = CausalSelfAttention(8)
    sample = torch.randn(2, 4, 8)
    print("Attention Output shape:", layer(sample).shape)
