import torch

def top_k_filter(logits, k):
    # TODO: Set all values below the top k values to -inf
    v, _ = torch.topk(logits, k)
    min_value = v[-1]
    return logits.masked_fill(logits < min_value, float('-inf'))

if __name__ == "__main__":
    l = torch.tensor([1.0, 4.0, 2.0, 5.0])
    filtered = top_k_filter(l, 2)
    assert filtered[0].item() == float('-inf')
    print("Inference Exercise Pass!")
