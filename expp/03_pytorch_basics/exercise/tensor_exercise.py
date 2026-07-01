import torch

def create_and_reshape():
    # TODO: Create a tensor with values [0, 1, 2, 3, 4, 5] and shape (2, 3)
    t = torch.tensor([[0, 1, 2], [3, 4, 5]])
    # TODO: Reshape it to (3, 2)
    return t.view(3, 2)

if __name__ == "__main__":
    res = create_and_reshape()
    assert res.shape == (3, 2)
    print("Tensor Exercise Pass!")
