# Lesson 12 Theory: Inference, Temperature, Top-K, and Top-P

## 1. Theory
Inference takes an input prompt, predicts probabilities, samples a token, appends it to the prompt, and repeats.

## 2. Why It Exists
We need sampling algorithms because greedy decoding (always picking the highest probability) leads to repetitive text loops.

## 3. Real-World Analogy
- **Temperature**: Adjusting the thermostat of creativity. Low temperature is cold/predictable; high temperature is hot/chaotic.
- **Top-K**: A committee deciding to only choose from the top $K$ candidates.
- **Top-P**: Choosing candidates whose cumulative voting percentage exceeds threshold $P$.

## 4. Mathematical Intuition
- **Temperature Scaling**:
$$P_i = rac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
where $T$ is temperature and $z_i$ are logits.
  - If $T ightarrow 0$, distribution becomes one-hot (greedy).
  - If $T ightarrow \infty$, distribution becomes uniform.

## 5. Internal Working
1. Run forward pass on context IDs.
2. Retrieve logits for the last token position.
3. Scale by temperature.
4. Filter out tokens outside Top-K or Top-P limits.
5. Softmax to create valid probabilities.
6. Sample index via `torch.multinomial`.

## 6. Small Example
```python
import torch
logits = torch.tensor([1.0, 2.0, 3.0])
probs = torch.softmax(logits / 0.7, dim=-1)
```

## 7. Visualization
```
Logits ──► Scale (Logits / Temp) ──► Mask out non Top-K/P ──► Softmax ──► Multinomial Sample ──► Output Token ID
```

## 8. Where It Is Used
Text generation backends for all chat systems.

## 9. Common Beginner Mistakes
- Applying temperature scaling on probabilities instead of logits.

## 10. Summary
Sampling methods inject variance into generation.

## 11. Exercises
- Compute softmax of $[2.0, 1.0]$ scaled by temperature $0.5$.

## 12. Mini Quiz
- **Q**: What does a temperature of 0.0 do?
- **A**: Forces greedy selection.

## 13. Interview Questions
- **Q**: What is the disadvantage of pure greedy decoding?
- **A**: It causes generation to loop or get stuck in repetitive patterns.
