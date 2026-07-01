# ==============================================================================
# File: model.py
# Purpose: Define the manual Decoder-only Transformer model in PyTorch.
# Why this file exists: To encapsulate all parameters, mathematical layers, 
#                      residual paths, and attention configurations.
# How it communicates with other files:
#   - Imported by backend/app.py and training/trainer.py.
# Inputs: LongTensors of token IDs, shape [B, T]
# Outputs: Logits of shape [B, T, V], and computed loss
# ==============================================================================

import torch
import torch.nn as nn
import math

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


class MultiHeadAttention(nn.Module):
    """Manual Causal Multi-Head Attention layer"""
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "Embedding size must be divisible by head count"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.qkv_proj = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x) # [B, T, 3*C]
        q, k, v = qkv.chunk(3, dim=-1) # [B, T, C] each
        
        # Split heads: [B, num_heads, T, head_dim]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot product
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) # [B, num_heads, T, T]
        
        # Causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v # [B, num_heads, T, head_dim]
        
        # Concat heads back
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer Block containing attention and MLP paths."""
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.ln1 = CustomLayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.ln2 = CustomLayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    """Decoder-only Transformer Language Model (GPT Structure)"""
    def __init__(self, vocab_size: int, context_length: int, dim=64, num_heads=4, num_layers=3):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        
        self.token_embeddings = nn.Embedding(vocab_size, dim)
        self.position_embeddings = nn.Embedding(context_length, dim)
        
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads) for _ in range(num_layers)])
        self.ln_f = CustomLayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)
        
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        
        tok_emb = self.token_embeddings(idx) # [B, T, dim]
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embeddings(pos) # [T, dim]
        
        x = tok_emb + pos_emb
        
        for block in self.blocks:
            x = block(x)
            
        x = self.ln_f(x)
        logits = self.lm_head(x) # [B, T, V]
        
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(B * T, -1),
                targets.view(-1)
            )
            
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature=1.0, top_k=0, top_p=0.0) -> torch.Tensor:
        """Autoregressively generate next tokens with temperature and top-k/top-p sampling."""
        for _ in range(max_new_tokens):
            # Truncate context to position limit
            idx_cond = idx if idx.size(-1) <= self.context_length else idx[:, -self.context_length:]
            
            logits, _ = self(idx_cond)
            logits = logits[0, -1, :] # Fetch logits for the last token position
            
            # Apply Temperature scaling
            logits = logits / max(temperature, 1e-5)
            
            # Apply Top-K filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = float('-inf')
                
            # Apply Top-P filtering
            if top_p > 0.0 and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
                
            probs = torch.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            
            idx = torch.cat((idx, next_idx.view(1, 1)), dim=1)
            
        return idx[0]

if __name__ == "__main__":
    print("Transformer Architecture loaded.")
