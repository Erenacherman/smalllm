import torch

if __name__ == "__main__":
    w = torch.tensor([3.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)
    x = torch.tensor([2.0])
    
    y = w * x + b
    y.backward()
    
    print("Gradient of w:", w.grad) # Expected: 2.0
    print("Gradient of b:", b.grad) # Expected: 1.0
