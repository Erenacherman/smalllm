import torch
import math

def compute_raw_attention(q, k, v):
    # TODO: Implement basic scaled dot product attention without masking
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    probs = torch.softmax(scores, dim=-1)
    return probs @ v

if __name__ == "__main__":
    q = torch.randn(1, 2, 4)
    k = torch.randn(1, 2, 4)
    v = torch.randn(1, 2, 4)
    out = compute_raw_attention(q, k, v)
    assert out.shape == (1, 2, 4)
    print("Attention Exercise Pass!")
