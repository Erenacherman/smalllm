# Temperature scaling logits.
import torch

if __name__ == "__main__":
    logits = torch.tensor([1.0, 5.0, 2.0])
    high_temp = torch.softmax(logits / 2.0, dim=-1)
    low_temp = torch.softmax(logits / 0.5, dim=-1)
    print("High Temp probabilities:", high_temp)
    print("Low Temp probabilities:", low_temp)
