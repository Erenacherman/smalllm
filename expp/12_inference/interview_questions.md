# Inference Interview Questions
- **Q**: Explain top-p (nucleus) sampling.
- **A**: It filters candidate tokens by sorting them in descending order and accumulating their probabilities until they sum to $P$. Only tokens in this nucleus are considered.
