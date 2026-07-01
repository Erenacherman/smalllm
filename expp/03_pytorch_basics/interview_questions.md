# PyTorch Interview Questions
- **Q**: What is the difference between `view` and `reshape`?
- **A**: `view` can only be called on contiguous tensors; `reshape` calls `.contiguous()` automatically if needed.
