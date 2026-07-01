# Testing Page 5: Checkpoints

This page manages local weights checkpoints, allowing you to manually serialize active states, inspect configuration metadata, rename files, and restore weights models.

---

## 1. Save Current Active Model
- **Elements**: Input box and **"Save Weights"** button.
- **How to test**:
  1. Train a model (even for just 1 epoch).
  2. Visit the **Checkpoints** page.
  3. Type `my_custom_run` in the input box.
  4. Click **Save Weights**.
- **Expected result**:
  - An alert will show: `Model successfully saved as 'my_custom_run.pt'`.
  - The checkpoint will appear in the **Saved Checkpoints** grid below.

---

## 2. Checkpoints Metadata Cards
- **Elements**: A card for each checkpoint displaying:
  - Checkpoint name
  - **Dataset**: Documents used to train this checkpoint.
  - **Date**: Timestamp when the file was written.
  - **Epochs & Loss**: Final metrics at the time of save.
  - **Vocab Size**: Token vocabulary count.
  - **Model configuration**: Layer count, attention heads, dimension, context window.
- **Expected result**:
  - All checkpoint configurations should display actual runtime metrics instead of hardcoded strings.
  - Checkpoints are sorted by date descending (latest saved on top).

---

## 3. Load Checkpoint
- **How to test**:
  1. Find a checkpoint card in the grid.
  2. Click **"Load"**.
- **Expected result**:
  - An alert shows: `Loaded checkpoint '...' successfully.`
  - The server updates the active vocabulary list and restores weights.
  - Go to **Chat Arena** and verify the loaded metadata badges match this checkpoint.

---

## 4. Rename Checkpoint
- **How to test**:
  1. Find a checkpoint card.
  2. Click **"Rename"**.
  3. Enter a new name in the browser prompt (e.g. `final_optimized`).
- **Expected result**:
  - An alert shows: `Renamed to 'final_optimized.pt'.`
  - The card name in the grid changes instantly.
  - The file on disk in `storage/checkpoints/` is renamed.

---

## 5. Purge Checkpoint
- **How to test**:
  1. Find a checkpoint card.
  2. Click **"Purge"**.
  3. Confirm the deletion prompt.
- **Expected result**:
  - An alert shows: `Checkpoint '...' deleted.`
  - The card is removed from the grid.
  - The file is deleted from disk.
