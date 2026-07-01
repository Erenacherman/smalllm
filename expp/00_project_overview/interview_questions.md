# Lesson 0: Project Overview - Interview Questions

Here are some conceptual interview questions related to the bird's-eye view of language models. Use these to test your understanding or prepare for technical discussions!

---

## Q1: Explain the concept of "Autoregressive generation" in LLMs/SLMs.
**Answer**: 
Autoregressive generation is the process of generating text sequentially, token-by-token. 
1. The model takes a prompt (initial text) and predicts the probability distribution of the next token.
2. We sample a token from this distribution.
3. This new token is appended to the prompt, forming a new input sequence.
4. The model processes the updated sequence to predict the subsequent token.
This loop repeats until a stopping condition is met (like generating a special `<eos>` token or reaching a maximum length limit).

---

## Q2: Why do language models process "Tokens" instead of processing raw string characters directly?
**Answer**:
1. **Computers process numbers**: Neural networks perform mathematical operations (multiplication, addition). They cannot calculate with the string letter "A" or the word "cat" directly. We need to map text to numbers.
2. **Efficiency**: While we could process character by character, doing so makes sequences very long, which increases computation (due to the quadratic complexity of self-attention). Subword or word tokenization groups characters into meaningful chunks, shortening sequence lengths.
3. **Vocabulary size trade-off**: Words represent meaning better than individual characters, but a full-word vocabulary is massive (millions of words). Tokenization systems (like subword units) balance sequence length and vocabulary size.

---

## Q3: What is the primary difference between a "Pre-trained" language model and a "Scratch-trained" language model?
**Answer**:
* **Pre-trained model**: A model whose weights have already been optimized by training on a massive dataset (billions or trillions of tokens) over days or weeks. It already understands grammar, semantics, and facts.
* **Scratch-trained model**: A model whose weights are initialized randomly (usually from a normal distribution). It starts with zero knowledge and must learn everything (from basic spelling to grammar) from the training data provided during the current training run.

---

## Q4: How does the computational cost of the Self-Attention layer change as you double the context window length?
**Answer**:
The computational complexity of self-attention is $O(N^2)$ (quadratic) with respect to the context length $N$. 
If you double the context window length (from $N$ to $2N$), the number of operations and memory required by the attention grid calculation increases by a factor of **4** ($2^2$). This is why managing context window size is crucial when resource constraints exist.
