# ==============================================================================
# File: pipeline_stub.py
# Purpose: Modular stub code illustrating each stage of the AI pipeline.
# Why this file exists: To provide a clean, modular python script that shows 
#                      how the core pipeline functions will be structured as 
#                      independent stages in the future codebase of the course.
# How it communicates with other files: It is a runnable overview script 
#                                      in the code/ folder of Lesson 0.
# Inputs: Mock document content (string)
# Outputs: Formatted print logs showing data transformations.
# Internal workflow:
#   1. Load text content (Mock Data Collection).
#   2. Perform basic character adjustments (Mock Preprocessing).
#   3. Translate text to numeric tokens (Mock Tokenization).
#   4. Window data into context arrays (Mock Dataset).
#   5. Compute mock network values (Mock Forward Pass & Loss).
#   6. Perform mock step parameters update (Mock Optimization).
#   7. Demonstrate a greedy decode step (Mock Inference).
# ==============================================================================

def load_data(file_path: str) -> str:
    """
    Purpose: Simulate loading raw text files from disk.
    Inputs: file_path (str) - path to a text file.
    Outputs: str - loaded raw text content.
    Time Complexity: O(1) mock lookup.
    Internal logic: Returns a mock sentence representing document contents.
    Example:
        raw_text = load_data("book.txt")
    """
    print(f"[Stage 1: Data Collection] Reading data from '{file_path}'...")
    # Mock text that represents the loaded document
    mock_document = "The cat sat on the mat. The hat sat on the cat."
    return mock_document


def preprocess_text(raw_text: str) -> str:
    """
    Purpose: Clean and normalize raw text.
    Inputs: raw_text (str) - dirty text string.
    Outputs: str - cleaned text string.
    Time Complexity: O(N) where N is length of string.
    Internal logic: Converts to lowercase and strips trailing whitespace.
    Example:
        clean_text = preprocess_text(" The CAT sat! ")
    """
    print("[Stage 2: Text Preprocessing] Cleaning raw text inputs...")
    cleaned = raw_text.lower().strip()
    return cleaned


def tokenize_text(cleaned_text: str) -> tuple[list[int], dict[str, int]]:
    """
    Purpose: Segment text into tokens and assign numeric IDs.
    Inputs: cleaned_text (str) - clean text string.
    Outputs: tuple containing:
             - list[int]: token IDs representing the text sequence.
             - dict[str, int]: the vocabulary mappings.
    Time Complexity: O(W) where W is number of words.
    Internal logic: Extracts unique words to create a vocabulary, then maps 
                    every word in the string to its ID.
    Example:
        ids, vocab = tokenize_text("the cat sat")
    """
    print("[Stage 3: Tokenization] Translating text words into integer IDs...")
    # Split text into list of words
    words = cleaned_text.replace(".", "").split()
    
    # Build unique vocabulary
    unique_words = sorted(list(set(words)))
    vocab = {word: idx for idx, word in enumerate(unique_words)}
    
    # Map words to IDs
    token_ids = [vocab[word] for word in words]
    return token_ids, vocab


def create_dataset(token_ids: list[int], context_length: int) -> list[tuple[list[int], int]]:
    """
    Purpose: Construct sliding-window training pairs (Inputs X, Target y).
    Inputs: 
        - token_ids (list[int]): complete sequence of token IDs.
        - context_length (int): number of tokens the model looks at to predict.
    Outputs: list[tuple[list[int], int]] - list of (input_sequence, target_id) pairs.
    Time Complexity: O(S * C) where S is number of samples and C is context_length.
    Internal logic: Loops through token IDs using a sliding window. At each step, 
                    takes `context_length` elements as inputs, and the very next element 
                    as the target.
    Example:
        dataset = create_dataset([0, 1, 2, 3], context_length=2)
        # Returns [([0, 1], 2), ([1, 2], 3)]
    """
    print(f"[Stage 4: Dataset Creation] Creating input/target pairs (context_length={context_length})...")
    dataset = []
    for i in range(len(token_ids) - context_length):
        x = token_ids[i:i + context_length]
        y = token_ids[i + context_length]
        dataset.append((x, y))
    return dataset


def run_pipeline_demo():
    """
    Purpose: Execute the modular pipeline stub from start to finish.
    Inputs: None
    Outputs: None
    Time Complexity: O(N) where N is dataset length.
    Internal logic:
        1. Run load_data.
        2. Run preprocess_text.
        3. Run tokenize_text.
        4. Run create_dataset.
        5. Print out sample pairs from the dataset.
    """
    # 1. Load Data
    raw_data = load_data("mock_path.txt")
    print(f"   Raw output: '{raw_data}'\n")

    # 2. Preprocess Data
    cleaned_data = preprocess_text(raw_data)
    print(f"   Cleaned output: '{cleaned_data}'\n")

    # 3. Tokenize Data
    token_ids, vocab = tokenize_text(cleaned_data)
    print(f"   Vocabulary: {vocab}")
    print(f"   Token IDs: {token_ids}\n")

    # 4. Create Dataset
    context_length = 3
    dataset = create_dataset(token_ids, context_length)
    print(f"   Generated {len(dataset)} samples. Showing first 3 samples:")
    for idx, (x, y) in enumerate(dataset[:3]):
        # Reverse lookup vocabulary to show words instead of just numbers
        reverse_vocab = {v: k for k, v in vocab.items()}
        input_words = [reverse_vocab[token_id] for token_id in x]
        target_word = reverse_vocab[y]
        print(f"     Sample {idx + 1}: Inputs {x} ({input_words}) ──► Target {y} ('{target_word}')")


if __name__ == "__main__":
    print("=== START OF RUNNABLE PIPELINE STUB ===\n")
    run_pipeline_demo()
    print("\n=== END OF RUNNABLE PIPELINE STUB ===")
