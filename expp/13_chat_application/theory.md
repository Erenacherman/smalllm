# Lesson 13 Theory: Context Slicing and Conversational Loops

## 1. Theory
Conversational loops require tracking session history and formatting prompt templates.

## 2. Why It Exists
The model can only process sequences up to its context length $C$. If a conversation grows longer, we must slice the context.

## 3. Real-World Analogy
Think of a goldfish bowl. When you add new stones, old water spills out if the bowl is full.

## 4. Mathematical Intuition
Let $C_{input}$ be the conversation token IDs. If length of $C_{input} > C_{max}$:
$$C_{input} = C_{input}[-C_{max}:]$$

## 5. Internal Working
1. Loop inputs.
2. Tokenize prompt.
3. Slice to fit maximum context window.
4. Predict next token, append, print character, and loop.

## 6. Small Example
```python
tokens = [1, 2, 3, 4]
sliced = tokens[-3:] # returns [2, 3, 4]
```

## 7. Visualization
```
[User Input] ──► Tokenize ──► [Slice Context] ──► Generate loop ──► Decode ──► Output Stream
```

## 8. Where It Is Used
Every chat interface backend.

## 9. Common Beginner Mistakes
- Slicing context too short, causing the model to forget recent messages.

## 10. Summary
The chat application wraps text generation in a continuous conversational loop.

## 11. Exercises
- Format user prompts with a prefix tag (e.g. `User: ...`).

## 12. Mini Quiz
- **Q**: What happens if we do not slice context?
- **A**: The model will crash with shape errors when sequence exceeds context length.

## 13. Interview Questions
- **Q**: How do chat systems maintain state across turns?
- **A**: By keeping the full history of user and model turns, concatenating them into a single context sequence.
