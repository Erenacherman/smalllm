# Lesson 5 Theory: Text Preprocessing

## 1. Theory
Text preprocessing normalizes the input vocabulary so that the model doesn't treat different representations of the same word (e.g. `"The"`, `"the"`, `"the!"`) as completely distinct symbols.

## 2. Why It Exists
It simplifies the training target space, reducing vocabulary size and helping the model learn correlations faster.

## 3. Real-World Analogy
Think of sorting legos by color. Preprocessing cleans up dirty bricks and standardizes variations so sorting is reliable.

## 4. Mathematical Intuition
Preprocessing is a normalization function $N$:
$$N(	ext{String}) ightarrow 	ext{NormalizedString}$$
It reduces the total number of unique strings (cardinality) in our dataset.

## 5. Internal Working
We split text into lines or sentences, apply lowercase, substitute double spaces, and filter out unrecognized characters.

## 6. Small Example
```python
import re
def clean(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
```

## 7. Visualization
```
"Hello   WORLD!" ──► lowercase ──► "hello   world!" ──► replace whitespace ──► "hello world!"
```

## 8. Where It Is Used
Mandatory step in search engines, tokenizers, and dataset prep.

## 9. Common Beginner Mistakes
- Removing critical punctuation like periods or commas, which help the model learn sentence boundaries.

## 10. Summary
Preprocessing standardizes the training vocabulary.

## 11. Exercises
- Write a cleaner that removes all numbers.

## 12. Mini Quiz
- **Q**: Why lowercase the text?
- **A**: To map capital and lowercase letters to the same token.

## 13. Interview Questions
- **Q**: When would you NOT lowercase text for language model training?
- **A**: When training a casing-sensitive translation model or code model where casing has semantic meaning.
