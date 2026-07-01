# Testing Page 2: Dataset & Vocab

This page displays the processed data state, showing the raw characters snippet, encoded tokens, dataset statistics, and character-to-integer vocabulary tables.

---

## 1. Raw Text Snippet
- **Location**: Top-left card labeled **"Preprocessed Text Preview"**.
- **How to test**:
  1. Upload a document (e.g. containing `Hello World`).
  2. Visit the **Dataset & Vocab** tab.
- **Expected result**:
  - The box should display up to the first 1000 characters of the active corpus.
  - If Replace mode was used, it must only show the contents of the last uploaded file.

---

## 2. Tokenized IDs (Integers representation)
- **Location**: Top-right card labeled **"Encoded Token IDs"**.
- **How to test**:
  1. Check the badge numbers list.
- **Expected result**:
  - A sequence of integer numbers (tokens mapping to individual characters).
  - Every time a new document is uploaded (or deleted), this badge list will update.
  - Omitted or unknown characters will resolve as token ID `1` (which is `<unk>`).

---

## 3. Corpus Statistics
- **Location**: Bottom-left table labeled **"Corpus Statistics"**.
- **How to test**:
  1. Check the values for **Total Character Count** and **Vocabulary Size**.
- **Expected result**:
  - **Total Character Count**: The cumulative length of all active text files in `corpus.txt`.
  - **Vocabulary Size**: The count of unique characters in the vocabulary (typically between 30 and 100 depending on character variety).
  - These values must match the sum of characters shown on the Upload tab table.

---

## 4. Vocabulary Mappings
- **Location**: Bottom-right table labeled **"Vocabulary Index mapping"**.
- **How to test**:
  1. Scroll through the table.
- **Expected result**:
  - Shows every token ID mapped to its literal character (e.g. ID `0` to `<pad>`, `1` to `<unk>`, space, letters, and punctuation).
  - Whitespace will be represented as `[Space]` and newlines as `\n` for readability.
  - If a document with new characters is added in Append mode, these characters will automatically append to the bottom of the table.
