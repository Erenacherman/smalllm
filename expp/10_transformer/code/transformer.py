# ==============================================================================
# File: transformer.py
# Purpose: Assemble individual layers into a unified Transformer Block.
# Why this file exists: To provide a clean, self-contained example of a 
#                      Transformer block including self-attention, feed-forward, 
#                      and normalization layers.
# How it communicates with other files: Independent module in 10_transformer.
# Inputs: Tensors of shape [B, T, C]
# Outputs: Tensors of shape [B, T, C] after self-attention and MLP blocks.
# ==============================================================================

import torch
import torch.nn as nn
import math

class CustomLinear(nn.Module):
    """Manual Linear projection layer (y = xW^T + b)"""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t() + self.bias

class CausalSelfAttention(nn.Module):
    """Causal self-attention layer with causal masking"""
    def __init__(self, embed_dim: int):
        super().__init__()
        self.q_proj = CustomLinear(embed_dim, embed_dim)
        self.k_proj = CustomLinear(embed_dim, embed_dim)
        self.v_proj = CustomLinear(embed_dim, embed_dim)
        self.out_proj = CustomLinear(embed_dim, embed_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Scaled dot-product
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C)
        
        # Causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v
        return self.out_proj(out)

class CustomLayerNorm(nn.Module):
    """Manual Layer Normalization layer"""
    def __init__(self, dim: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta

class TransformerBlock(nn.Module):
    """
    Why this class exists:
        Combines Multi-Head Self-Attention with a Feed-Forward network, using
        Pre-LN layer normalization and residual connections.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.ln1 = CustomLayerNorm(dim)
        self.attn = CausalSelfAttention(dim)
        self.ln2 = CustomLayerNorm(dim)
        self.mlp = nn.Sequential(
            CustomLinear(dim, 4 * dim),
            nn.GELU(),
            CustomLinear(4 * dim, dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN residual connections
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

if __name__ == "__main__":
    block = TransformerBlock(8)
    sample = torch.randn(2, 4, 8)
    print("Transformer Block Output shape:", block(sample).shape)
