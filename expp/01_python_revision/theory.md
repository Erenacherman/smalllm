# Lesson 1 Theory: Python OOP and File Handling

## 1. Theory
Object-Oriented Programming (OOP) allows us to group data (attributes) and behaviors (methods) together into a single blueprint called a **Class**.

## 2. Why It Exists
Deep learning models contain many moving parts (weights, biases, layer configurations). OOP allows us to encapsulate all the parameters and operations of a layer inside a single class object.

## 3. Real-World Analogy
Think of a class as a blueprint for a house. The blueprint defines what features the house has (rooms, doors) and how they function (turning on lights). An **Instance** is the actual physical house built using that blueprint.

## 4. Mathematical Intuition
OOP doesn't have a direct mathematical equation, but it acts as a container for functions. A class can represent a mathematical mapping $f(x) = y$.

## 5. Internal Working
When a class is instantiated, Python allocates memory for its state. The `__init__` method initializes attributes, and `__call__` allows the instantiated object to be called like a function.

## 6. Small Example
```python
class AddConstant:
    def __init__(self, c):
        self.c = c
    def __call__(self, x):
        return x + self.c

adder = AddConstant(5)
result = adder(10) # returns 15
```

## 7. Visualization
```
Class: AddConstant (Blueprint)
  └── Attribute: self.c
  └── Method: __call__(x)
Instance: adder (c=5)
  └── Input: 10 ──► __call__ ──► Output: 15
```

## 8. Where It Is Used
Used in every single PyTorch model. Every custom network inherits from `torch.nn.Module`.

## 9. Common Beginner Mistakes
- Forgetting `self` as the first argument in methods.
- Modifying class attributes instead of instance attributes.

## 10. Summary
OOP structures our code. Custom layers will be classes, and the forward pass will reside in the `forward` (or `__call__`) method.

## 11. Exercises
1. Write a class `Multiplier` with a constant factor. Call it.

## 12. Mini Quiz
- **Q**: What does the `__call__` method do?
- **A**: Allows an object instance to be invoked like a regular function.

## 13. Interview Questions
- **Q**: Why does PyTorch use classes for modules instead of simple functions?
- **A**: Because neural network layers must store state (weights/biases) along with their execution logic.
