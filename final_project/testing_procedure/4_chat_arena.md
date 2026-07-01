# Testing Page 4: Chat Arena

This page allows you to test text generation and dialogue capabilities of your Small Language Model. It features sampling controls and status badges to verify model state.

---

## 1. Active Model Status Badges
- **Badges location**: Below the subtitle, styled in colored tags:
  - **Model**: Loaded checkpoint file name.
  - **Dataset**: File names of documents on which this model was trained.
  - **Date**: The save date of the loaded weights.
- **How to test**:
  1. Open Chat tab. Initially, it shows `Model: Base Model (Initial)`.
  2. Go to **Checkpoints** page, load a checkpoint (e.g. `manual_checkpoint.pt`).
  3. Return to **Chat Arena**.
- **Expected result**:
  - The badges update to reflect `Model: manual_checkpoint.pt`, `Dataset: ...`, and `Date: ...` dynamically.
  - If you upload a new document in Replace mode, the badge will reset to `Model: None Loaded` to warn you that the active model has been voided.

---

## 2. Sampling Settings Sliders
- **Controls**:
  - **Temperature**: Controls generation randomness (0.1 to 2.0).
  - **Top-K Filtering**: Limits selection to K characters (0 to 100).
  - **Top-P (Nucleus)**: Limits selection to cumulative probability (0.0 to 1.0).
  - **Max New Tokens**: Maximum characters to generate (10 to 1000).
- **How to test**:
  1. Change the sliders and check the numerical text displays to the right of each label.
  2. Set **Max New Tokens** to `50` and send a prompt. Verify the generated output is short.
  3. Set **Max New Tokens** to `300` and send a prompt. Verify the output is longer.
  4. Set **Temperature** to `0.1`. The output should be deterministic. Send the same prompt twice; the generated text should be identical.
  5. Set **Temperature** to `1.8`. The output should be chaotic and creative.

---

## 3. Dialogue Input and Output bubbles
- **How to use**:
  1. Type a word or phrase in the chat box at the bottom.
  2. Press **Enter** or click **Send ──►**.
- **Expected result**:
  - Your message bubbles on the right in purple.
  - An AI bubble appears on the left showing `Aggregating parameters...` as the model runs autoregressive generation.
  - The generated response is rendered.
  - The conversation is persisted on disk: reloading the page will restore the dialogue bubbles!

---

## 4. Clear Chat
- **Button location**: Top-right of the Chat Arena card: **"Clear Chat"**.
- **How to use**:
  1. Click **Clear Chat**.
  2. Confirm the alert prompt.
- **Expected result**:
  - The dialogue bubbles container is wiped clean.
  - Conversation logs in `storage/chat_history.json` are cleared.
