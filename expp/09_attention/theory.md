# Lesson 9 Theory: Self-Attention and Causal Masking

## 1. Theory
Self-attention calculates token interactions using three vectors: **Query** (what I am looking for), **Key** (what details I contain), and **Value** (what information I transmit).

## 2. Why It Exists
Before attention, recurrent nets processed tokens sequentially (slow). Attention allows all tokens to calculate contextual weights in parallel.

## 3. Real-World Analogy
Think of a filing cabinet. You hold a query sticky note, compare it against index labels (Keys) on the drawers, find the closest match, and retrieve the contents (Values).

## 4. Mathematical Intuition
$$	ext{Attention}(Q, K, V) = 	ext{Softmax}\left(rac{Q K^T}{\sqrt{d_k}}ight) V$$
We scale by $\sqrt{d_k}$ to prevent the Softmax function from saturating at large dimensions.

## 5. Internal Working
1. Projects input vectors into $Q, K, V$.
2. Computes dot products between $Q$ and $K^T$ to measure compatibility.
3. Applies a **Causal Mask** (sets future values to $-\infty$ so Softmax maps them to 0% probability).
4. Multiplies by $V$.

## 6. Small Example
Applying mask:
```python
import torch
scores = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
mask = torch.tril(torch.ones(2, 2))
scores = scores.masked_fill(mask == 0, float('-inf'))
```

## 7. Visualization
```
Q, K ──► Matrix Multiply (Scores) ──► Apply Causal Mask ──► Softmax ──► Multiply by V ──► Context-weighted outputs
```

## 8. Where It Is Used
The core mechanism in GPT, BERT, Claude, and Gemini architectures.

## 9. Common Beginner Mistakes
- Forgetting to scale by $\sqrt{d_k}$, which causes gradients to vanish during backpropagation.

## 10. Summary
Self-attention routes information dynamically between tokens based on vector similarities.

## 11. Exercises
- Compute attention output manually for a 2-token sequence.

## 12. Mini Quiz
- **Q**: What does the Causal Mask prevent?
- **A**: It prevents tokens from attending to tokens that appear after them in the sequence.

## 13. Interview Questions
- **Q**: Explain the role of the scaling factor $\sqrt{d_k}$.
- **A**: Large values of $d_k$ push the dot products to high magnitudes, driving Softmax into regions with extremely small gradients. Dividing by $\sqrt{d_k}$ stabilizes training.
