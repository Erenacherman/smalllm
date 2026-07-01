# Purpose: Illustrate basic Python OOP for AI.
# Inputs: Mock input data.
# Outputs: Formatted console output.
# Workflow: Create a dummy layer class and call it.

class DummyLinear:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias
        
    def __call__(self, x):
        return x * self.weight + self.bias

if __name__ == "__main__":
    layer = DummyLinear(2.0, 1.0)
    print("DummyLinear output for x=3:", layer(3.0))
