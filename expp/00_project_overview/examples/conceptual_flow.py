# ==============================================================================
# File: conceptual_flow.py
# Purpose: Illustrate the high-level, end-to-end pipeline of a language model.
# Why this file exists: To give the student a conceptual, code-based overview of
#                      how data moves from text, to numbers, to predictions, 
#                      and finally to generated output, using standard Python
#                      data structures before we introduce PyTorch and actual neural nets.
# How it communicates with other files: It is an independent, educational script
#                                      in the examples/ folder. It does not
#                                      import or export to other files.
# Inputs: Raw string prompts (e.g., "cat sat")
# Outputs: Console logs showing the output at each stage and a generated text string.
# Internal workflow:
#   1. Define a tiny mock vocabulary and tokenizer.
#   2. Tokenize a sample sentence into token IDs (integers).
#   3. Convert token IDs into mock embedding vectors (lists of floats).
#   4. Run a mock forward pass to get next-token probabilities.
#   5. Compute a simple loss between the prediction and a target.
#   6. Perform a mock gradient update step to simulate learning.
#   7. Demonstrate text generation via autoregressive loop.
# ==============================================================================

import random
import math

class MockTokenizer:
    """
    Why this class exists:
        Neural networks cannot process raw strings like "cat". We need a translator 
        that converts text into numbers (Token IDs) and back. This mock tokenizer 
        implements this translation layer using standard Python dictionaries.
    
    What responsibility it has:
        - Maintains the vocabulary (unique words/characters to integers mapping).
        - Encodes raw string text into lists of integer IDs.
        - Decodes lists of integer IDs back into readable string text.
        
    Why we cannot remove it:
        Without it, the rest of our model would have to process letters directly, 
        which computers cannot handle mathematically, or we would have to implement 
        ad-hoc translation code everywhere, violating clean software architecture.
    """
    
    def __init__(self):
        # We define a small, closed vocabulary for our example
        self.vocab = {
            "<pad>": 0,
            "<unk>": 1,
            "the": 2,
            "cat": 3,
            "sat": 4,
            "on": 5,
            "mat": 6,
            "hat": 7
        }
        # Reverse vocabulary mapping to convert IDs back to words
        self.id_to_word = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        """
        Purpose: Convert a space-separated string of words into list of integer token IDs.
        Inputs: text (str) - e.g., "the cat sat"
        Outputs: list[int] - e.g., [2, 3, 4]
        Time Complexity: O(N) where N is the number of words in the text.
        Internal logic: Splits text by spaces, looks up each word in the vocab. 
                        If the word isn't found, uses the "<unk>" (unknown) token ID.
        Example:
            tokenizer = MockTokenizer()
            ids = tokenizer.encode("the cat sat on")
            # ids is [2, 3, 4, 5]
        """
        words = text.lower().strip().split()
        token_ids = []
        for word in words:
            if word in self.vocab:
                token_ids.append(self.vocab[word])
            else:
                token_ids.append(self.vocab["<unk>"])
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """
        Purpose: Convert a list of integer token IDs back into a space-separated string.
        Inputs: token_ids (list[int]) - e.g., [2, 3, 4]
        Outputs: str - e.g., "the cat sat"
        Time Complexity: O(M) where M is the number of IDs.
        Internal logic: Looks up each ID in the reverse vocab dictionary and joins with spaces.
        Example:
            tokenizer = MockTokenizer()
            text = tokenizer.decode([2, 3, 4])
            # text is "the cat sat"
        """
        words = []
        for token_id in token_ids:
            # If token_id exists in our lookup map, append the word, else use '<unk>'
            word = self.id_to_word.get(token_id, "<unk>")
            words.append(word)
        return " ".join(words)


class MockLanguageModel:
    """
    Why this class exists:
        To simulate the behavior of a neural network that predicts the next token ID 
        given a history of token IDs.
        
    What responsibility it has:
        - Simulates "weights" (adjustable values).
        - Computes simulated logits (raw confidence scores) for every word in the vocabulary.
        - Translates confidence scores into probability percentages using a softmax-like function.
        - Adjusts weights slightly during mock training to simulate learning.
        
    Why we cannot remove it:
        This is the core decision-maker. Without it, there is no intelligence or 
        probability calculation; we would have no way to choose what token comes next.
    """
    
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        # We initialize "weights" for each vocabulary item.
        # These represent how strongly the model wants to predict each word in general.
        # In a real model, weights are multi-dimensional matrices mapping context to vocab.
        self.weights = {i: random.uniform(-1.0, 1.0) for i in range(vocab_size)}

    def forward(self, input_ids: list[int]) -> dict[int, float]:
        """
        Purpose: Predict the probability distribution of the next token based on input IDs.
        Inputs: input_ids (list[int]) - e.g., [2, 3] (meaning "the cat")
        Outputs: dict[int, float] - dictionary mapping each vocab ID to its probability (0.0 to 1.0)
        Time Complexity: O(V) where V is the vocabulary size.
        Internal logic: 
            1. Reads our internal weights.
            2. To simulate context dependency, we add a small boost if "cat" (ID 3) 
               is in the inputs to words like "sat" (ID 4) or "mat" (ID 6).
            3. Apply the Softmax mathematical operation to turn confidence values into probabilities.
        Example:
            model = MockLanguageModel(8)
            probs = model.forward([2, 3])
        """
        # Calculate raw confidence scores (called logits)
        logits = {}
        for token_id in range(self.vocab_size):
            # Start with the base weight
            score = self.weights[token_id]
            
            # Simple context simulation: If "cat" (ID 3) is in the input,
            # we increase the score for "sat" (ID 4) and "on" (ID 5)
            if 3 in input_ids:
                if token_id == 4:  # "sat"
                    score += 2.0
                elif token_id == 6:  # "mat"
                    score += 1.0
            
            logits[token_id] = score
            
        # Apply Softmax: e^score / sum(e^score)
        # This guarantees all outputs are positive and sum to 1.0 (probabilities)
        exp_logits = {k: math.exp(v) for k, v in logits.items()}
        total_sum = sum(exp_logits.values())
        
        probabilities = {k: v / total_sum for k, v in exp_logits.items()}
        return probabilities

    def update_weights(self, target_id: int, predicted_probs: dict[int, float], learning_rate: float = 0.5):
        """
        Purpose: Adjust internal weights to make the model predict the target_id more strongly next time.
        Inputs: 
            - target_id (int): The ID of the word that actually came next.
            - predicted_probs (dict[int, float]): The probabilities predicted by forward().
            - learning_rate (float): How big of an adjustment step to take.
        Outputs: None
        Time Complexity: O(V) where V is vocabulary size.
        Internal logic:
            For the target_id, we want to increase the weight because we predicted it too low.
            For all other IDs, we want to decrease their weights.
            We use the difference: (Target - Prediction).
            For target_id: Target is 1.0. Gradient is (1.0 - predicted_prob).
            For other IDs: Target is 0.0. Gradient is (0.0 - predicted_prob).
        Example:
            model.update_weights(4, probs)
        """
        for token_id in range(self.vocab_size):
            prediction = predicted_probs[token_id]
            if token_id == target_id:
                # Target is 1 (we wanted 100% probability for the correct token)
                error = 1.0 - prediction
            else:
                # Target is 0 (we wanted 0% probability for incorrect tokens)
                error = 0.0 - prediction
            
            # Adjust the weight: weight = weight + learning_rate * error
            self.weights[token_id] += learning_rate * error


def compute_loss(predicted_probs: dict[int, float], target_id: int) -> float:
    """
    Purpose: Calculate Cross-Entropy Loss to measure how "wrong" the model was.
    Inputs:
        - predicted_probs (dict[int, float]): Probabilities for each token ID.
        - target_id (int): The correct token ID.
    Outputs:
        - loss (float): A positive number. The closer to 0, the better the prediction.
    Time Complexity: O(1) constant lookup.
    Internal logic:
        Cross entropy loss is calculated as: -log(probability_of_correct_token).
        If probability is 1.0 (perfect), loss is -log(1.0) = 0.0.
        If probability is close to 0.0 (terrible), loss goes towards infinity.
    Example:
        loss = compute_loss({4: 0.1, 6: 0.9}, 4) # outputs -log(0.1) = 2.302
    """
    correct_prob = predicted_probs.get(target_id, 1e-15)
    # Avoid log(0) error by using a tiny floor value if probability is 0
    if correct_prob < 1e-15:
        correct_prob = 1e-15
    return -math.log(correct_prob)


def main():
    """
    Purpose: Execute the conceptual flow demonstration.
    Inputs: None
    Outputs: None (Prints step-by-step pipeline output to the terminal).
    Time Complexity: O(G * V) where G is generation length and V is vocab size.
    Internal logic:
        1. Initialize Tokenizer and Model.
        2. Encode a prompt.
        3. Show forward pass predictions.
        4. Show loss calculation.
        5. Show weight updates (simulated learning).
        6. Generate a sentence autoregressively.
    """
    print("=== STEP 1: INITIALIZE MOCK TOKENIZER & MODEL ===")
    tokenizer = MockTokenizer()
    model = MockLanguageModel(vocab_size=len(tokenizer.vocab))
    print(f"Vocabulary: {tokenizer.vocab}")
    print(f"Initial weights: {model.weights}\n")

    print("=== STEP 2: TOKENIZE INPUT (ENCODING) ===")
    prompt = "the cat"
    input_ids = tokenizer.encode(prompt)
    print(f"Prompt: '{prompt}'")
    print(f"Encoded Token IDs: {input_ids}\n")

    print("=== STEP 3: FORWARD PASS (PREDICTION) ===")
    # Predict the next token probabilities
    probs = model.forward(input_ids)
    print("Predicted Probabilities for the next word:")
    for token_id, prob in probs.items():
        word = tokenizer.decode([token_id])
        print(f"  Word: '{word:<5}' (ID {token_id}) -> Probability: {prob:.4f}")
    print()

    print("=== STEP 4: LOSS CALCULATION ===")
    # Suppose the actual target word that followed "the cat" in our document was "sat" (ID 4)
    target_word = "sat"
    target_id = tokenizer.vocab[target_word]
    loss = compute_loss(probs, target_id)
    print(f"Target word: '{target_word}' (ID {target_id})")
    print(f"Cross Entropy Loss: {loss:.4f}\n")

    print("=== STEP 5: BACKPROPAGATION & WEIGHT UPDATE (LEARNING) ===")
    # Adjust weights to reduce the loss
    print(f"Weight for 'sat' (ID 4) before update: {model.weights[4]:.4f}")
    model.update_weights(target_id, probs)
    print(f"Weight for 'sat' (ID 4) after update: {model.weights[4]:.4f}")
    
    # Run forward pass again to see if loss decreased
    new_probs = model.forward(input_ids)
    new_loss = compute_loss(new_probs, target_id)
    print(f"New probability for 'sat': {new_probs[4]:.4f} (was {probs[4]:.4f})")
    print(f"New Loss: {new_loss:.4f} (was {loss:.4f})\n")

    print("=== STEP 6: AUTOREGRESSIVE GENERATION ===")
    # Now let's generate a sentence of length 4 starting from "the cat"
    # We will generate tokens one-by-one, appending them to context.
    context_ids = tokenizer.encode("the cat")
    generated_length = 3
    
    print("Generation loop starting...")
    for step in range(generated_length):
        # 1. Predict probabilities for current context
        current_probs = model.forward(context_ids)
        
        # 2. Select the token with the highest probability (greedy sampling)
        next_id = max(current_probs, key=current_probs.get)
        next_word = tokenizer.decode([next_id])
        
        print(f"  Step {step + 1}: Context: {tokenizer.decode(context_ids)} | Predicted: '{next_word}'")
        
        # 3. Append generated ID to our context
        context_ids.append(next_id)
        
    final_sentence = tokenizer.decode(context_ids)
    print(f"\nFinal Generated Sentence: '{final_sentence}'")

# Standard python entry point
if __name__ == "__main__":
    main()
