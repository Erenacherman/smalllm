# Cross entropy check.
import torch
import torch.nn as nn

if __name__ == "__main__":
    loss_fn = nn.CrossEntropyLoss()
    logits = torch.tensor([[10.0, 1.0, 0.5]])
    target = torch.tensor([0]) # index 0 is correct
    print("Loss value:", loss_fn(logits, target).item())
