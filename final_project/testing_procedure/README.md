# SmallLM Studio: Testing Procedures Index

Welcome to the testing guide for **SmallLM Studio**. This folder contains page-by-page instructions to help you verify, test, and use every button, input, slider, and graph in the application.

---

## Folder Directory

Follow these guides in sequence to conduct a complete system test:

1. **[Page 1: Upload Corpus](file:///home/anandude/projects/ai_projects/smalllm/final_project/testing_procedure/1_upload_corpus.md)**
   - Drag & drop ingestion
   - Replace vs. Append dataset mode
   - Documents database list
   - Purging files from the corpus

2. **[Page 2: Dataset & Vocab](file:///home/anandude/projects/ai_projects/smalllm/final_project/testing_procedure/2_dataset_and_vocab.md)**
   - Text snippet previewing
   - Token ID badge mapping
   - Character vocabulary tables
   - Live document statistics

3. **[Page 3: Training Console](file:///home/anandude/projects/ai_projects/smalllm/final_project/testing_procedure/3_training_console.md)**
   - Hyperparameter settings configuration
   - Optimization loops (Start/Stop controls)
   - Real-time epoch metric cards
   - Live loss evolution plotting
   - Console logger stream

4. **[Page 4: Chat Arena](file:///home/anandude/projects/ai_projects/smalllm/final_project/testing_procedure/4_chat_arena.md)**
   - Text generation dialogs
   - Active model metadata status badges
   - Creative sampling parameters (Temp, Top-K, Top-P, length)
   - Clearing chat histories

5. **[Page 5: Checkpoints](file:///home/anandude/projects/ai_projects/smalllm/final_project/testing_procedure/5_checkpoints.md)**
   - Saving weights manually
   - Checkpoint metadata listings (Loss, config, date, dataset name)
   - Loading, renaming, and deleting weights files

---

## Quick Start Test Flow

If you want to perform a quick end-to-end sanity check:
1. Go to **Upload Corpus**, upload a small `.txt` file, keeping the **Append** option unchecked.
2. Visit **Dataset & Vocab** to verify that the vocabulary table shows characters from your text.
3. Visit **Training Console**, set **Epochs** to `5`, and click **Start Training**. Watch the console log and the loss chart update.
4. Go to **Chat Arena**, type a word from your text, and press enter to chat.
5. Go to **Checkpoints**, type `my_test_weights`, click **Save Weights**, and verify it appears in the list.
