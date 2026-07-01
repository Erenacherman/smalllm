import torch

def update_param(param, grad, lr):
    # TODO: Implement basic SGD parameter update step
    return param - lr * grad

if __name__ == "__main__":
    p = torch.tensor([2.0])
    g = torch.tensor([0.5])
    updated = update_param(p, g, 0.1)
    assert abs(updated.item() - 1.95) < 1e-5
    print("Training Exercise Pass!")
