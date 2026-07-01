# Lesson 10 Theory: Multi-Head Attention and Positional Encodings

## 1. Theory
A **Transformer Block** stacks multi-head self-attention and position-wise feed-forward networks, wrapping them in residual connections and layer normalization.

## 2. Why It Exists
- **Multi-Head Attention**: Allows the model to attend to information from different representation subspaces simultaneously.
- **Positional Encoding**: Self-attention is permutation-invariant. Without positional details, `"dog bites man"` and `"man bites dog"` appear identical to the model.

## 3. Real-World Analogy
- **Multi-Head**: A team of inspectors looking at a building. One checks structural integrity, another looks at electrical systems, another looks at plumbing.
- **Residual connection**: A bypass lane on a highway that keeps traffic flowing even if construction is blocked.

## 4. Mathematical Intuition
- **Multi-Head Attention**:
$$	ext{MHA}(Q, K, V) = 	ext{Concat}(	ext{head}_1, \dots, 	ext{head}_h) W^O$$
- **Layer Norm**:
$$	ext{LN}(x) = rac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \gamma + eta$$

## 5. Internal Working
1. Embed tokens and add Positional Embeddings.
2. Pass through Layer Norm, then Multi-Head Attention, then add the residual input.
3. Pass through another Layer Norm, then MLP, then add the residual input.

## 6. Small Example
```python
import torch
# Positional embedding lookup
pos_emb = torch.randn(1, 4, 8) # context 4, embed 8
```

## 7. Visualization
```
Input ──► Add Positional Embeddings ──► LayerNorm ──► Multi-Head Attention ──► (+) Residual ──► LayerNorm ──► MLP ──► (+) Residual ──► Output
```

## 8. Where It Is Used
The building block of all modern LLM architectures.

## 9. Common Beginner Mistakes
- Adding positional encodings multiple times inside the model.

## 10. Summary
Transformer blocks process sequences through normalized attention channels and feed-forward projections.

## 11. Exercises
- Write a simple learned positional embedding initialization.

## 12. Mini Quiz
- **Q**: What is the purpose of Residual connections?
- **A**: To allow gradients to flow directly back through layers without vanishing.

## 13. Interview Questions
- **Q**: Explain the difference between Post-LN and Pre-LN architectures.
- **A**: In Post-LN, layer normalization is applied after the residual addition. In Pre-LN (used in GPT-3), it is applied before the self-attention/MLP. Pre-LN trains more stably.
