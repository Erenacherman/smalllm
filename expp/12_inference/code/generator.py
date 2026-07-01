import torch
import torch.nn as nn

def sample_next_token(logits, temperature=1.0, top_k=0, top_p=0.0):
    logits = logits / max(temperature, 1e-5)
    
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[..., [-1]]] = float('-inf')
        
    if top_p > 0.0 and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Remove tokens with cumulative probability above top_p (keep first token)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
        
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

if __name__ == "__main__":
    l = torch.randn(10)
    print("Sampled ID:", sample_next_token(l, temperature=0.7, top_k=5).item())
