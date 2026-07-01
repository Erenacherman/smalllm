import torch
import torch.nn as nn
import torch.optim as optim

def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    for idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(x)
        
        # Reshape logits to [B*T, V] and targets to [B*T]
        B, T, V = logits.shape
        loss = loss_fn(logits.view(B*T, V), y.view(B*T))
        
        # Backward pass
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(dataloader)

if __name__ == "__main__":
    print("Trainer code module initialized.")
