# Lesson 4 Theory: Data Collection and Extraction

## 1. Theory
Ingesting text from documents requires structural parsing of file bytes (e.g. decompression, XML parsing, table parsing).

## 2. Why It Exists
Real-world data lives in complex formats. We need text extractors to transform documents into clean strings.

## 3. Real-World Analogy
Think of this stage as juice extraction. The fruits are files (PDFs, DOCX), and the juice is the raw text string.

## 4. Mathematical Intuition
File parsing is a mapping function:
$$f(	ext{ByteStream}) ightarrow 	ext{UnicodeString}$$

## 5. Internal Working
- **DOCX**: Extracts paragraphs from the document's XML structure.
- **PDF**: Iterates through pages and extracts font symbols.
- **CSV**: Splits rows by commas or delimiters and reads target columns.

## 6. Small Example
Reading plain text:
```python
def read_txt(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()
```

## 7. Visualization
```
[PDF / DOCX] ──► Format Parser ──► Text Accumulator ──► Raw Clean String
```

## 8. Where It Is Used
First step of any NLP training pipeline.

## 9. Common Beginner Mistakes
- Ignoring file encoding (e.g. failing to specify `utf-8`).

## 10. Summary
Parsers extract plain text from formatted documents.

## 11. Exercises
- Write a simple line-by-line file reader.

## 12. Mini Quiz
- **Q**: What package parses DOCX files in Python?
- **A**: `python-docx`.

## 13. Interview Questions
- **Q**: How do you handle encoding errors when loading unknown text files?
- **A**: Use `errors='ignore'` or `errors='replace'` in Python's `open()` function.
