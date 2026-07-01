# Lesson 6 Theory: Tokenization and Vocabularies

## 1. Theory
Tokenization maps string characters to numerical indices using a lookup dictionary.

## 2. Why It Exists
Computers perform arithmetic on numbers, not strings. Tokenization provides the translation key.

## 3. Real-World Analogy
Think of this as Morse code. We map letters (characters) to sequences of signals (numbers).

## 4. Mathematical Intuition
A tokenizer defines two mappings:
$$E(c) ightarrow i \quad 	ext{and} \quad D(i) ightarrow c$$
where $c$ is a character, $i$ is an integer ID, $E$ is encoding, and $D$ is decoding.

## 5. Internal Working
We extract all unique characters from our training text, assign each a unique integer starting from 0, and add special control characters like `<pad>` and `<unk>`.

## 6. Small Example
```python
vocab = {"<pad>": 0, "a": 1, "b": 2}
encode = lambda s: [vocab.get(c, 0) for c in s]
```

## 7. Visualization
```
"cat" ──► encode() ──► [3, 1, 8] ──► decode() ──► "cat"
```

## 8. Where It Is Used
Mandatory prefix block for all neural network language models.

## 9. Common Beginner Mistakes
- Forgetting to handle out-of-vocabulary characters (leads to runtime crashes).

## 10. Summary
The Tokenizer manages the mapping of text characters/words to integer representations.

## 11. Exercises
- Add a special token `<bos>` (beginning of sequence) to the vocabulary.

## 12. Mini Quiz
- **Q**: What is the purpose of the `<pad>` token?
- **A**: To pad shorter sentences in a batch to match the maximum context length.

## 13. Interview Questions
- **Q**: What are the trade-offs of character-level vs. subword tokenizers?
- **A**: Character tokenizers have small vocabulary sizes and zero out-of-vocab issues, but create long token sequences. Subword tokenizers shorten sequence lengths but require larger vocabulary sizes.
