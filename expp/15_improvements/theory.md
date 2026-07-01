# Lesson 15 Theory: KV Cache, RoPE, and GQA

## 1. Theory
Modern transformers utilize performance-enhancing structures like Key-Value (KV) caching to avoid redundant calculations.

## 2. Why It Exists
Calculating self-attention for the entire context at every generation step is inefficient because old tokens' Keys and Values do not change. We cache them.

## 3. Real-World Analogy
- **KV Cache**: Writing down intermediate sums when calculating tax returns so you don't have to re-add columns from scratch.
- **RoPE (Rotary Position Embeddings)**: Turning dial hands to represent position as coordinates on a wheel.

## 4. Mathematical Intuition
- **RoPE**: Multiplies queries and keys by a rotation matrix:
$$R_{\Theta, m}^d = 	ext{diag}\left(R_{	heta_1, m}, \dots, R_{	heta_{d/2}, m}ight)$$
which encodes relative distance naturally via dot product.

## 5. Internal Working
- **KV Cache**: Stores key/value tensors of previous tokens. The attention layer only computes Q for the *newest* token, multiplying it against the cached Keys and Values.

## 6. Small Example
```python
# KV cache concept structure
kv_cache = {"k": [], "v": []}
```

## 7. Visualization
```
New Token ──► Project Q ──► Multiply by [Cached Keys + New Key] ──► Softmax ──► Multiply by [Cached Values + New Value]
```

## 8. Where It Is Used
Implemented in Llama, Mistral, Gemma, and GPT-4.

## 9. Common Beginner Mistakes
- Forgetting to clear the KV Cache when starting a new conversation.

## 10. Summary
KV Caching, RoPE, and Grouped Query Attention are critical optimizations for modern language models.

## 11. Exercises
- Diagram how the shape of Key cache grows step-by-step during generation.

## 12. Mini Quiz
- **Q**: What does Grouped-Query Attention (GQA) reduce?
- **A**: It reduces the memory bandwidth requirement by sharing Keys/Values across multiple Query heads.

## 13. Interview Questions
- **Q**: Why is generation speed slow in vanilla Transformers?
- **A**: Because the vanilla model suffers from memory-bandwidth bottlenecks due to loading large KV matrices repeatedly.
