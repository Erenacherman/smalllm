# Lesson 2 Theory: Math for AI

## 1. Theory
Machine learning algorithms represent words as vectors and transform them using matrices.

## 2. Why It Exists
We need a quantitative framework to represent text semantics and to calculate errors (loss) and updates (gradients).

## 3. Real-World Analogy
Think of vector multiplication as combining recipes. Matrix multiplication is cooking multiple variations of recipes simultaneously.

## 4. Mathematical Intuition
- **Dot Product**: $a \cdot b = \sum_{i=1}^n a_i b_i$
- **Softmax**: $	ext{Softmax}(x)_i = rac{e^{x_i}}{\sum_j e^{x_j}}$

## 5. Internal Working
Softmax exponentiates raw scores (making them positive) and divides by the sum of exponents to generate a valid probability distribution.

## 6. Small Example
Softmax of $[2.0, 1.0, 0.1]$:
- $e^2 pprox 7.39$, $e^1 pprox 2.71$, $e^{0.1} pprox 1.10$. Sum $= 11.20$.
- Probabilities: $[7.39/11.20, 2.71/11.20, 1.10/11.20] = [0.66, 0.24, 0.10]$.

## 7. Visualization
```
Input Vector ──► Exponentiate (e^x) ──► Sum up ──► Divide each by Sum ──► Output Probabilities
```

## 8. Where It Is Used
Attention calculations use dot products. Output layer uses Softmax to pick words.

## 9. Common Beginner Mistakes
- Confusing dot product with element-wise multiplication.
- Exponent overflow when computing Softmax.

## 10. Summary
Matrix multiplication maps inputs to outputs. Softmax normalizes confidences into percentages.

## 11. Exercises
- Compute manual Softmax of $[1, 2, 3]$.

## 12. Mini Quiz
- **Q**: What is the sum of any Softmax output?
- **A**: 1.0.

## 13. Interview Questions
- **Q**: Why do we use Softmax instead of normalizing by dividing by the sum directly?
- **A**: Exponentiation amplifies large differences and ensures all values are positive.
