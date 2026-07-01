# Lesson 11 Theory: Optimizers, Loss, and Backpropagation

## 1. Theory
Training utilizes the **Cross-Entropy Loss** to calculate prediction error, and updates parameters using backpropagation.

## 2. Why It Exists
We need a quantitative measurement of error (loss) and a mechanism (gradient descent) to update weights.

## 3. Real-World Analogy
Think of learning to shoot basketball free throws. The loss is how far the ball is from the net. The updates are minor adjustments to your arm angle and force.

## 4. Mathematical Intuition
- **Cross Entropy Loss**:
$$L = -rac{1}{N} \sum_{i=1}^N \log P(y_i \mid x_i)$$
- **Weight Update**:
$$	heta \leftarrow 	heta - \eta 
abla_	heta L$$
where $\eta$ is the learning rate.

## 5. Internal Working
1. Pass batch input $X$ through the network to generate logits.
2. Evaluate logits against targets $Y$ to compute cross-entropy loss.
3. Call `loss.backward()` to populate gradients.
4. Call `optimizer.step()` to apply updates.

## 6. Small Example
```python
import torch.optim as optim
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

## 7. Visualization
```
Input X ──► Model ──► Logits ──► Loss Function ◄── Target Y
                                      │
                                 loss.backward()
                                      │
                                      ▼
                               Parameter Updates
```

## 8. Where It Is Used
The foundation of all supervised learning systems.

## 9. Common Beginner Mistakes
- Forgetting to call `optimizer.zero_grad()` before computing gradients (results in accumulated gradients).

## 10. Summary
Training continuously loops over batches, calculating loss and updating parameters.

## 11. Exercises
- Calculate perplexity given a loss value of $2.3$.

## 12. Mini Quiz
- **Q**: What does perplexity measure?
- **A**: The exponential of the loss. It represents the model's uncertainty (effective branching factor).

## 13. Interview Questions
- **Q**: Why do we zero gradients in PyTorch before backpropagation?
- **A**: PyTorch accumulates gradients across backward calls. If we do not clear them, gradients from previous steps add to current ones.
