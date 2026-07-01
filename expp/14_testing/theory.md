# Lesson 14 Theory: Testing Neural Networks

## 1. Theory
Testing networks involves verifying structural invariants (shapes, ranges) and mathematical properties (gradient updates, loss decrease).

## 2. Why It Exists
Bugs in AI often do not trigger compile errors. A network with incorrect weights will still run, but won't train. We write tests to catch these silent bugs.

## 3. Real-World Analogy
Think of testing the parts of an automobile. You test the brakes, engine, and battery individually before driving the car.

## 4. Mathematical Intuition
A layer test evaluates $f(x)$ for bounds:
$$||f(x)|| < 	ext{Threshold}$$
or verifies output shapes matches expected target tuples:
$$	ext{Shape}(f(x)) == (B, T, C)$$

## 5. Internal Working
We construct dummy inputs, pass them through custom classes, and assert output shapes, values, and gradient non-zero properties.

## 6. Small Example
```python
import unittest
class Test(unittest.TestCase):
    def test_add(self):
        self.assertEqual(1+1, 2)
```

## 7. Visualization
```
Input Tensor ──► Custom Layer ──► Shape Check? ──► Gradient Check? ──► Success/Fail
```

## 8. Where It Is Used
Essential for CI/CD pipelines in all AI projects.

## 9. Common Beginner Mistakes
- Testing models using random weights without setting a seed (causes tests to fail intermittently).

## 10. Summary
Unit tests guarantee that changes don't break code layers.

## 11. Exercises
- Write a test verifying that the tokenizer returns the original string when decoding encoded IDs.

## 12. Mini Quiz
- **Q**: What does the unit testing suite in Python use?
- **A**: `unittest` framework.

## 13. Interview Questions
- **Q**: How do you test if backpropagation is actually updating weights?
- **A**: Save weight values, run one forward/backward pass, and verify that the weights have changed.
