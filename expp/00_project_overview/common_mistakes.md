# Lesson 0: Project Overview - Common Mistakes

Starting out in language modeling can be confusing. Here are some of the most common pitfalls that beginners fall into, why they happen, and how you can avoid them.

---

## 1. Expecting "Magic" Immediately
* **The Mistake**: Running a freshly initialized model (with random weights) and expecting it to write structured sentences.
* **Why it happens**: We are used to models like ChatGPT or Claude that are already trained. 
* **The Fix**: Understand that a model starts with **zero knowledge**. If you prompt a fresh model with "The cat sat on", it will output something like "qj#zL9m!s" because its weights are random. It needs training before it can produce anything coherent.

---

## 2. Training on Too Little Data
* **The Mistake**: Feeding the model a single paragraph of text and expecting it to generalize or write like a human.
* **Why it happens**: We underestimate how much text data is required to learn language rules.
* **The Fix**: While a small model can learn to memorize a small text quickly (overfitting), it needs a decent amount of diverse text (several chapters of a book, or thousands of sentences) to start generating text that looks natural.

---

## 3. Confusing UTF-8 Encoding with Tokenization
* **The Mistake**: Thinking that the standard computer representation of text (like ASCII or UTF-8 byte arrays) is the same as the model's token IDs.
* **Why it happens**: Both convert characters to numbers.
* **The Fix**: UTF-8 is a general computer standard for displaying characters. *Tokenization* is a custom process where we create a vocabulary specific to our model. The token ID `1` in our vocabulary might represent the character `h`, but in UTF-8, `h` is byte `104`. We always translate raw text to our custom vocabulary token IDs before feeding it to the model.

---

## 4. Setting the Context Window Too Large
* **The Mistake**: Configuring a context window of 2048 or 4096 tokens on a standard laptop.
* **Why it happens**: Modern commercial models have context windows of 32k, 128k, or more, so beginners think bigger is always better.
* **The Fix**: The memory required by the self-attention mechanism grows quadratically ($O(N^2)$) with the context window size. On a local CPU or standard GPU, a context window of 64 to 256 tokens is more than enough to learn grammar and syntax without running out of memory (OOM).

---

## 5. Bypassing PyTorch Dimensions
* **The Mistake**: Writing code without tracking the shapes of the tensors after each operation.
* **Why it happens**: Tensors are multi-dimensional arrays, and operations like transpose or squeeze alter the shapes in ways that are hard to visualize mentally.
* **The Fix**: Always write comments showing the shape of your tensors at every step (e.g. `[Batch Size, Context Length, Embedding Dimension]`). We will emphasize this heavily throughout this course.
