# Testing Page 3: Training Console

This page is the optimization cockpit of **SmallLM Studio**. It configures hyperparameters, builds the Transformer model, processes training batches, and plots loss metrics in real-time.

---

## 1. Hyperparameter Settings Connection
- **Inputs**: Epochs, Learning Rate, Batch Size, Context Length, Embedding Size, Attention Heads, Transformer Layers.
- **How to test**:
  1. Change some settings (e.g. set **Epochs** to `8`, **Learning Rate** to `0.01`).
  2. Refresh the browser tab.
  3. **Expected result**: The inputs should still contain `8` and `0.01` because they are saved in `metadata.json` and restored from the database on startup!
  4. Change **Context Length** to `200` and upload a small file containing only 50 characters, then click **Start Training**.
  5. **Expected result**: The console should display `TRAINING INTERRUPTED: Corpus size (50 tokens) is too small for context window (200 tokens).`

---

## 2. Start & Stop buttons
- **Controls**:
  - **Start Optimization**: Launches training thread.
  - **Force Cancel**: Requests training thread to abort.
- **How to test**:
  1. Click **Start Optimization**.
  2. **Expected result**:
    - The "Start Optimization" button disables immediately.
    - The "Force Cancel" button enables.
    - The status indicator in the bottom-left sidebar turns from a red "System Idle" dot to a green pulsing **"Training Model..."** dot.
    - The metrics (Loss, Perplexity, Epoch Progress) reset to `0` or empty.
    - The live loss chart drops its old points.
    - The console log screen clears and displays `Starting optimization loop...`.
  3. While training is running, click **Force Cancel**.
  4. **Expected result**:
    - The console outputs `Training cancellation triggered by user.`
    - The status indicator changes back to "System Idle".
    - The "Start Optimization" button is re-enabled.

---

## 3. Real-Time Epoch Metrics
- **Elements**: 
  - **Cross Entropy Loss**: Measures model prediction error (should decrease).
  - **Model Perplexity**: Indicates model uncertainty ($e^{\text{loss}}$, should decrease).
  - **Epoch Progress**: Tracks current/total epochs.
- **Expected result**:
  - These values update at the end of every epoch.
  - Perplexity will decrease along with Loss.

---

## 4. Live Loss Chart
- **Element**: Line graph showing cross-entropy loss values.
- **Expected result**:
  - Automatically clears prior lines when a new training session starts.
  - Updates with a new data point at the end of every epoch.
  - Remains populated after training finishes, even if you reload or refresh the page.

---

## 5. Live Console Logs
- **Element**: Text area displaying terminal output.
- **Expected result**:
  - Wipes clean on every new training session start.
  - Logs warnings, details of batch size, initialization status, and elapsed seconds for each epoch.
  - Automatically scrolls to the bottom as new lines append.
