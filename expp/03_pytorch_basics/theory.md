# Lesson 3 Theory: PyTorch Basics

## 1. Theory
A **Tensor** is a generalization of vectors and matrices to potentially higher dimensions.

## 2. Why It Exists
We need data structures that run efficiently on CPU/GPU and support auto-differentiation (Autograd).

## 3. Real-World Analogy
Think of a Tensor as a sheet of grid paper. Operations are transformations (stretching, slicing, bending) of the grid paper.

## 4. Mathematical Intuition
A tensor of rank 0 is a scalar. Rank 1 is a vector. Rank 2 is a matrix. Rank $N$ is an $N$-dimensional grid.

## 5. Internal Working
PyTorch tracks all operations on tensors with `requires_grad=True` in a computation graph. Calling `.backward()` computes gradients of the output with respect to inputs.

## 6. Small Example
```python
import torch
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.backward()
print(x.grad) # outputs 4.0 (dy/dx = 2x)
```

## 7. Visualization
```
Input x (2.0) ──► Function (x^2) ──► Output y (4.0)
   x.grad (4.0) ◄── Backpropagation ◄── y.backward()
```

## 8. Where It Is Used
Every deep learning layer uses PyTorch tensors.

## 9. Common Beginner Mistakes
- Performing inplace operations on tensors participating in Autograd.
- Shape mismatch errors.

## 10. Summary
PyTorch is a tensor library with automated differentiation.

## 11. Exercises
- Define a 2x3 tensor and transpose it.

## 12. Mini Quiz
- **Q**: What does `.view(-1, 1)` do?
- **A**: Reshapes the tensor to have 1 column and automatically infers the number of rows.

## 13. Interview Questions
- **Q**: Explain how PyTorch Autograd works.
- **A**: It maintains a dynamic directed acyclic graph (DAG) of computations where leaves are input tensors and root is the output.
