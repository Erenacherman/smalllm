# Testing Page 1: Upload Corpus

This page is responsible for ingesting files, running manual parsers (PDF, DOCX, TXT, MD, CSV), compiling the text corpus, and building/updating the tokenizer vocabulary.

---

## 1. Drag & Drop File Upload Ingestion
- **How to use**: 
  1. Prepare a test text file (e.g. `sample.txt`) containing a few sentences, or a PDF/DOCX file.
  2. Drag the file and drop it into the dashed upload box labeled **"Drag & drop your files here, or browse"**, or click the box to open the file picker and select your file.
- **Expected result**:
  - The upload progress bar container will appear.
  - The status text will change to `Ingesting sample.txt...`, and then fill to `100%`.
  - A green badge under the dropzone will show: `Successfully imported: File 'sample.txt' processed successfully (extracted X characters).`
  - The document will appear inside the **Uploaded Documents Database** table below.

---

## 2. Ingestion Modes: Replace vs. Append
- **Checkbox location**: Located directly below the upload dropzone: **"Append to existing dataset (default is Replace)"**.

### Test Case A: Replace Mode (Default - Unchecked)
1. Keep the checkbox **unchecked**.
2. Ingest `first.txt` containing the text `Learning small models is fun.`. Check that the document count is 1.
3. Ingest `second.txt` containing `Deep learning rules.`.
4. **Expected result**:
   - The document table now shows **only** `second.txt`. `first.txt` has been deleted.
   - The file in `storage/uploaded_files/first.txt` is removed from disk.
   - Go to **Dataset & Vocab** page: the raw text snippet and vocabulary contain only characters from `second.txt`.
   - The active model resets to `"None Loaded (Fresh Corpus)"` since the vocabulary was rebuilt.

### Test Case B: Append Mode (Checked)
1. Click the **"Append to existing dataset"** checkbox to **check** it.
2. Ingest `third.txt` containing `PyTorch tensors.`.
3. **Expected result**:
   - The document table now shows **both** `second.txt` and `third.txt`.
   - Go to **Dataset & Vocab** page: the raw text snippet shows concatenated text, and the vocabulary contains characters from both files.

---

## 3. Documents Database Table & Purging
- **Elements**: A table displaying Document Name, File Size, Character Count, and a **"Purge"** button for each file.
- **How to use**:
  1. Find a file in the table.
  2. Click the red **"Purge"** button on its row.
  3. Confirm the dialog prompt (`Are you sure you want to delete '...'?`).
- **Expected result**:
  - A success alert will show: `Document '...' successfully deleted.`
  - The row will disappear from the table.
  - The backend will concatenate all remaining documents, update the corpus, rebuild the vocabulary, and clear the active model state.
  - Go to **Dataset & Vocab** to verify the stats are reduced.
