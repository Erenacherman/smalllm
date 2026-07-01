# Lesson 0: Project Overview - Theory

Welcome to the start of your journey into building a Small Language Model (SLM) from scratch! This course is designed to take you from a basic Python coder to someone who can design, code, train, and run their own GPT-style language model on their local computer.

In this first theory lesson, we will establish the bird's-eye view. We will look at what a language model actually is, how it works conceptually, and the pipeline we will construct step-by-step.

---

## 1. What is a Language Model? (Theory)

At its most fundamental level, a **Language Model** is a mathematical system that calculates the probability of a sequence of words (or characters). 

Most modern LLMs and SLMs are **Autoregressive**. This is a fancy term that means the model predicts the *next* token in a sequence based on the tokens that came before it. 

If you give the model the text:
> "The cat sat on the..."

The language model's job is to look at this history (called the **context**) and calculate a probability distribution over its entire vocabulary to guess what comes next. It might output:
- `mat`: 75% probability
- `floor`: 15% probability
- `banana`: 0.001% probability

Once it predicts the next word (e.g., "mat"), it appends it to the input:
> "The cat sat on the mat"

And then it runs again to predict the next word after that. This is why it is called **auto-regressive**: it feeds its own outputs back into itself as inputs for the next step.

---

## 2. Why It Exists

In computer science, we have traditional programming where we write explicit rules:
```python
def predict_next_word(phrase):
    if phrase == "The cat sat on the":
        return "mat"
```
This is impossible to scale. Language is too vast, creative, and full of context. 

We need a system that can **learn** the rules of grammar, facts about the world, and style directly from text data. An autoregressive language model solves this by framing language understanding as a game of "guess the next word". By learning to guess the next word correctly millions of times, the model is forced to learn grammar, logic, spelling, and facts.

---

## 3. Real-World Analogy: The Predictive Keyboard

Think of the autocomplete feature on your smartphone. 

1. As you type a message, your keyboard suggests the next three likely words.
2. It looks at the words you just typed (context).
3. It estimates which words you are most likely to type next based on patterns it saw in millions of messages typed by other people (training data).
4. If you keep tapping the middle suggestion on your keyboard, it will generate a complete sentence. Sometimes it makes sense; sometimes it loops endlessly.

Our Small Language Model is a highly advanced, deep-learning version of this predictive keyboard.

---

## 4. Mathematical Intuition

Mathematically, a language model models the joint probability of a sequence of tokens $W = (w_1, w_2, \dots, w_T)$. 

Using the chain rule of probability, we can split the probability of the entire sequence into the product of conditional probabilities of each word given its history:

$$P(W) = P(w_1, w_2, \dots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, w_2, \dots, w_{t-1})$$

For example, the probability of the sentence "I love coding" is:

$$P(\text{"I love coding"}) = P(\text{"I"}) \times P(\text{"love"} \mid \text{"I"}) \times P(\text{"coding"} \mid \text{"I love"})$$

During training, our goal is to adjust the model's parameters (weights) so that the probability it assigns to the actual correct next words in our training documents is as high as possible.

---

## 5. Internal Working: The AI Pipeline

How does a raw text file become a model that can chat? The data flows through a pipeline of stages. Here is the step-by-step breakdown:

```
[Raw Documents] (TXT, PDF, CSV, etc.)
      │
      ▼
[Text Cleaning] (Remove noise, normalize punctuation)
      │
      ▼
[Tokenization] (Chop text into integers/IDs)
      │
      ▼
[Dataset Creation] (Create sliding context window inputs X and targets y)
      │
      ▼
[Neural Network] (Convert IDs to Vectors -> Self-Attention -> Predict next ID)
      │
      ▼
[Loss & Backpropagation] (Compare prediction with actual target, update weights)
      │
      ▼
[Inference] (Generate new text by sampling next words iteratively)
```

1. **Data Collection & Parsing**: We extract raw text from various files (text, PDFs, DOCX).
2. **Text Preprocessing**: We clean the text (e.g., standardizing spaces, handling special characters) so that the model doesn't have to learn multiple representations for the same word.
3. **Tokenization**: Computers cannot read text directly. We must convert text characters or words into numbers (IDs). We build a *Vocabulary* mapping every unique token to a unique integer.
4. **Dataset & Batching**: We split the long sequence of numbers into smaller chunks of a fixed length (context window). We group these chunks into *batches* so the computer can process multiple inputs at the same time.
5. **Embedding Layer**: We convert each integer token ID into a list of numbers (a vector) representing its meaning in a multi-dimensional space.
6. **Attention Mechanism**: The heart of the model. It allows tokens to look at other tokens in the sentence and decide which ones are important to understand the context (e.g., in "The bank of the river", "bank" attends to "river" to know it's not a financial bank).
7. **Transformer Blocks**: Layers that combine attention with feed-forward neural networks to extract deep patterns.
8. **Softmax Output**: Translates the raw network outputs into probability percentages for every word in the vocabulary.
9. **Training Loop**: We calculate the *Loss* (how wrong the model's guess was), use *Backpropagation* to calculate how to adjust the weights, and use an *Optimizer* to make the adjustments.
10. **Inference & Sampling**: Once trained, we feed the model a prompt, get the probabilities, choose (sample) a word, append it, and repeat.

---

## 6. Small Example: Predicting a Character

Suppose our vocabulary is just 4 characters: `['a', 'h', 't', 'c']`. We represent them as numbers:
- `a` = 0
- `h` = 1
- `t` = 2
- `c` = 3

We want the model to learn the word `"chat"`.
We feed the sequence in stages:

1. Input: `['c']` (ID: 3) $\rightarrow$ Target: `['h']` (ID: 1)
2. Input: `['c', 'h']` (IDs: 3, 1) $\rightarrow$ Target: `['a']` (ID: 0)
3. Input: `['c', 'h', 'a']` (IDs: 3, 1, 0) $\rightarrow$ Target: `['t']` (ID: 2)

Before training, the model's weights are random. When we feed `['c']`, it might guess:
- `a`: 25%
- `h`: 25%
- `t`: 25%
- `c`: 25%

The target was `h` (100% target probability). The model's guess was only 25%. We compute the difference (loss) and adjust the weights so that next time, the probability for `h` goes up.

---

## 7. Visualization of Autoregressive Generation

Let's visualize how the model generates "AI IS COOL" word by word:

### Step 1: Prompting
```
Input (Prompt):   [ "AI" ]
Model Pass:       [ "AI" ] ──► [Transformer Model] ──► Probabilities: {"IS": 80%, "CAN": 10%, "LIVES": 5%...}
Sampling:         We sample "IS" based on the probabilities.
```

### Step 2: Feeding back the output
```
Input (Context):  [ "AI", "IS" ]
Model Pass:       [ "AI", "IS" ] ──► [Transformer Model] ──► Probabilities: {"COOL": 70%, "HARD": 20%, "FUN": 5%...}
Sampling:         We sample "COOL".
```

### Step 3: Feeding back again
```
Input (Context):  [ "AI", "IS", "COOL" ]
Model Pass:       [ "AI", "IS", "COOL" ] ──► [Transformer Model] ──► Probabilities: {"<eos>": 95%, ".": 4%, "AND": 1%...}
Sampling:         We sample "<eos>" (End Of Sentence special token). Generation stops!
```

---

## 8. Where It Is Used

Autoregressive models are used in:
- Conversational agents (ChatGPT, Claude, Gemini).
- Code assistants (GitHub Copilot).
- Text summarization tools.
- Machine translation.
- Creative writing assistants.

---

## 9. Common Beginner Mistakes

- **Believing the model understands meaning like a human**: A model does not "understand" anything. It is a highly optimized statistical lookup engine that matches input sequences to probable output sequences.
- **Starting too big**: Beginners often try to build a 7-billion parameter model on their laptop. It will crash due to Out Of Memory (OOM) errors. We start with a tiny model (e.g., 1-10 million parameters) that can train in minutes on a standard CPU or GPU.
- **Using pre-trained weights immediately**: Relying on HuggingFace `from_pretrained` bypasses the learning process. By building and initializing with *zero knowledge* (random weights), you witness the miracle of a model learning to write from raw scratch.

---

## 10. Summary

- A Language Model predicts the probability of text sequences.
- Autoregressive models predict the next token based on previous tokens, appending the output recursively to generate text.
- To do this, text is parsed, cleaned, tokenized into numbers, embedded into vectors, processed via attention layers, and trained using loss calculation and backpropagation.
- We will build every single stage of this pipeline manually.

---

## 11. Exercises

1. **Sequence Probability**: If $P(\text{"I"}) = 0.1$, $P(\text{"want"} \mid \text{"I"}) = 0.5$, and $P(\text{"coffee"} \mid \text{"I want"}) = 0.2$, calculate the total probability $P(\text{"I want coffee"})$ using the formula you learned.
2. **Context Tracker**: Write down the sequence of inputs and targets for the word `"hello"` if we train a character-level model (similar to the `"chat"` example in section 6).

---

## 12. Mini Quiz

**Q1: What does "autoregressive" mean in the context of language modeling?**
- A) The model regresses back to previous versions of itself.
- B) The model predicts the next token based on the sequence of preceding tokens.
- C) The model automatically trains itself without human labels.

**Q2: Why do we need a "Vocabulary" and "Tokenization" stage?**
- A) To compress the text so it takes less disk space.
- B) To translate raw text characters or words into unique integers that neural networks can process.
- C) To correct spelling errors before training the model.

*Answers: Q1: B, Q2: B*

---

## 13. Interview Questions

**Q1: How does a language model generate text of arbitrary length if it is trained on fixed-length context windows?**
*Answer*: The model uses a sliding context window. During generation, if the generated text exceeds the maximum context length (e.g., 256 tokens), we discard the oldest tokens from the beginning and keep only the most recent 256 tokens as input to predict the next token.

**Q2: What is the purpose of the loss function in training an autoregressive language model?**
*Answer*: The loss function (usually Cross-Entropy Loss) measures the difference between the model's predicted probability distribution over the vocabulary and the actual target token (represented as a 100% target probability). The goal of training is to minimize this loss, thereby maximizing the likelihood that the model predicts the correct next token.
