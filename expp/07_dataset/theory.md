# Lesson 7 Theory: Datasets and Batching

## 1. Theory
For autoregressive training, each input sample $X$ is a sequence of tokens of length $C$ (context length), and its corresponding target $Y$ is the sequence shifted by one token to the right.

## 2. Why It Exists
We cannot train on raw long text sequences directly. We need to feed the data in uniform, shuffled packets (batches) for computational efficiency.

## 3. Real-World Analogy
Think of reading a scroll through a magnifying slot. The slot (context window) slides along the line to reveal the next character.

## 4. Mathematical Intuition
Given text IDs $[t_0, t_1, t_2, \dots, t_N]$ and context window size $C$, a sample at position $i$ is:
$$X_i = [t_i, \dots, t_{i+C-1}]$$
$$Y_i = [t_{i+1}, \dots, t_{i+C}]$$

## 5. Internal Working
We slice the array of token IDs into overlapping chunks. The dataloader shuffles index coordinates and aggregates them into batches of shape `[Batch Size, Context Length]`.

## 6. Small Example
With context length 3 and token list `[10, 20, 30, 40]`:
- $X = [10, 20, 30] ightarrow Y = [20, 30, 40]$

## 7. Visualization
```
Token List: [H, E, L, L, O]
Context=3:
  X: [H, E, L]  ──►  Y: [E, L, L]
  X: [E, L, L]  ──►  Y: [L, L, O]
```

## 8. Where It Is Used
Essential structure for training all large language models.

## 9. Common Beginner Mistakes
- Shifting targets incorrectly, resulting in predictions matching current tokens.

## 10. Summary
The dataset creates sliding context window inputs and targets, grouped into batches.

## 11. Exercises
- Implement a function that pads sequences shorter than the context window.

## 12. Mini Quiz
- **Q**: If context length is 8, how many tokens does a target sequence contain?
- **A**: 8.

## 13. Interview Questions
- **Q**: Why do we shift targets by 1 token for training?
- **A**: To align each token in the context with its correct next-token prediction, allowing parallel calculation.
