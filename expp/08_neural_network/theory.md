# Lesson 8 Theory: Linear, MLP, and Embeddings

## 1. Theory
Neural networks combine linear mappings with non-linear activation functions to approximate complex functions.

## 2. Why It Exists
We need mechanisms to project lower-dimensional token representations into higher-dimensional continuous semantic spaces (embeddings) and process them.

## 3. Real-World Analogy
Think of an embedding layer as a map database. Each word is a city, and the embedding returns its longitude/latitude coordinates.

## 4. Mathematical Intuition
- **Linear Layer**: $y = x W^T + b$
- **MLP**: $y = 	ext{GELU}(x W_1^T + b_1) W_2^T + b_2$

## 5. Internal Working
- **Embedding**: An index-lookup layer that acts as a matrix multiply against a one-hot vector, retrieving a target weight row.
- **MLP**: Adds capacity to model non-linear interactions across features.

## 6. Small Example
```python
import torch.nn as nn
emb = nn.Embedding(10, 4) # vocab size 10, embedding size 4
```

## 7. Visualization
```
Token ID [3] ──► [Embedding Table] ──► Vector [0.15, -0.4, 0.9, 0.2]
```

## 8. Where It Is Used
Present in all feed-forward networks, embeddings, and output prediction heads.

## 9. Common Beginner Mistakes
- Using non-linear activations at the very end of prediction projections (collapses logit distributions).

## 10. Summary
Linear transformations, activations, and embeddings construct the architecture of modern deep models.

## 11. Exercises
- Implement a Linear layer weights initialization.

## 12. Mini Quiz
- **Q**: What does the Embedding layer do?
- **A**: Translates integer IDs into continuous vectors.

## 13. Interview Questions
- **Q**: Why are activation functions like ReLU/GELU necessary?
- **A**: Without them, stacking multiple linear layers would collapse mathematically into a single linear layer, preventing non-linear learning.
