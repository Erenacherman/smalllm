# Lesson 0: Project Overview - Notes

This document contains key takeaways and a glossary of terms that you will encounter throughout this course. Keep this file handy as a reference sheet!

---

## Key Takeaways

1. **The Core Equation**: A language model is a next-token predictor. It computes:
   $$P(w_t \mid w_{1}, w_{2}, \dots, w_{t-1})$$
2. **Pipeline flow**: Data goes through `Raw Text -> Cleaning -> Tokenization -> Datasets -> Embeddings -> Attention Blocks -> Linear Outputs -> Softmax -> Loss -> Backpropagation -> Weights Update`.
3. **Local Training**: We are training our model from scratch (zero knowledge). The model will initially output random garbage because its weights are initialized randomly. It will learn grammar and structure solely from the files we feed it.
4. **Learning over Optimization**: Our focus is to write simple, readable Python and PyTorch code. We do not use ready-made libraries like HuggingFace Transformers so that we can see and control every single tensor operation.

---

## Glossary of Terms

| Term | Simple Definition | Analogy |
| :--- | :--- | :--- |
| **Token** | A unit of text processed by the model (could be a character, a subword, or a word). | A puzzle piece. |
| **Vocabulary (Vocab)** | The list of all unique tokens that the model knows. | A dictionary. |
| **Token ID** | The unique integer assigned to each token. | The index page number of a word in a dictionary. |
| **Embedding** | A list of numbers (vector) representing the meaning and relationships of a token. | Coordinates of a town on a map (places close to each other have similar coordinates). |
| **Context Window** | The maximum number of tokens the model can look at at one time to predict the next token. | The size of the rearview mirror. |
| **Batch Size** | The number of training sequences processed together in one step. | The number of students taking an exam simultaneously. |
| **Weights & Biases** | The adjustable parameters inside the neural network that determine its predictions. | Knobs and dials on an amplifier that adjust the sound. |
| **Loss** | A score representing how far the model's guess was from the actual target word. | The distance between a dart and the bullseye. |
| **Backpropagation** | The process of calculating how much each weight contributed to the loss. | Finding out which teammate caused the mistake. |
| **Epoch** | One full pass through the entire training dataset. | Reading a textbook cover-to-cover once. |
