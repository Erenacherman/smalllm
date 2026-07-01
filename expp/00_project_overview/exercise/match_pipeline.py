# ==============================================================================
# File: match_pipeline.py
# Purpose: Interactive exercise for students to match pipeline steps and terms.
# Why this file exists: To reinforce the conceptual understanding of the AI 
#                      pipeline and high-level terminology. This gives the student
#                      a simple python puzzle to solve before writing actual models.
# How it communicates with other files: It is an independent exercise in the
#                                      exercise/ folder.
# Inputs: Student code modifications (replacing placeholders with correct answers).
# Outputs: Console feedback (Pass/Fail checks on validation tests).
# Internal workflow:
#   1. Define a quiz structure with empty answers or out-of-order lists.
#   2. The student must re-order the steps of the text generation pipeline.
#   3. The student must match vocabulary terms to their definitions.
#   4. Running the script executes assert statements to verify correctness.
# ==============================================================================

def verify_pipeline_order(student_order: list[str]) -> bool:
    """
    Purpose: Verify if the student sorted the pipeline steps in the correct sequence.
    Inputs: student_order (list[str]) - Sorted list of pipeline stage names.
    Outputs: bool - True if correct, False otherwise.
    Time Complexity: O(N) where N is number of stages.
    Internal logic: Compares student list to the ground truth list.
    Example:
        verify_pipeline_order(["Cleaning", "Tokenization"]) # Returns False (incomplete/incorrect)
    """
    correct_order = [
        "Data Collection",
        "Text Preprocessing",
        "Tokenization",
        "Dataset Creation",
        "Embedding",
        "Attention & Layers",
        "Softmax Probability",
        "Loss Calculation",
        "Backpropagation",
        "Weight Update"
    ]
    
    if student_order == correct_order:
        print("✅ Pipeline Order: PERFECT! You understand how data flows through a language model.")
        return True
    else:
        print("❌ Pipeline Order: Incorrect. Read the theory.md again and check the ordering!")
        print(f"   Your order: {student_order}")
        return False


def verify_term_matching(student_matches: dict[str, str]) -> bool:
    """
    Purpose: Verify if the student correctly matched terms with their definitions.
    Inputs: student_matches (dict[str, str]) - Dictionary mapping terms to definition letters.
    Outputs: bool - True if all match, False otherwise.
    Time Complexity: O(K) where K is number of keys.
    Internal logic: Compares student dict values to ground truth definitions map.
    Example:
        verify_term_matching({"Token": "A", "Vocabulary": "B"})
    """
    correct_matches = {
        "Token": "C",          # A unit of text (e.g. word or character)
        "Vocabulary": "E",     # A dictionary of all unique tokens known to the model
        "Token ID": "A",       # The unique integer identifier mapped to a token
        "Loss": "D",           # A score measuring how wrong the prediction was
        "Autoregressive": "B"  # Predicting the next output by feeding previous outputs back
    }
    
    failures = 0
    for term, correct_letter in correct_matches.items():
        student_letter = student_matches.get(term, "").upper().strip()
        if student_letter != correct_letter:
            print(f"❌ Matching error: '{term}' is not matched to '{student_letter}' correctly.")
            failures += 1
            
    if failures == 0:
        print("✅ Term Matching: ALL CORRECT! You have mastered the glossary terms.")
        return True
    return False


if __name__ == "__main__":
    print("=== SLM COURSE: LESSON 0 EXERCISE ===")
    print("Instructions: Open this file and replace the empty string placeholders")
    print("with the correct ordered lists and matching letters.\n")

    # --------------------------------------------------------------------------
    # EXERCISE 1: SORT THE PIPELINE
    # --------------------------------------------------------------------------
    # Below is a list of stages in a language model pipeline, but they are scrambled.
    # Re-order them in the list `my_pipeline` below so they represent the chronological 
    # path from raw data to learning update.
    #
    # Available Stages:
    #   "Embedding", "Data Collection", "Loss Calculation", "Attention & Layers", 
    #   "Text Preprocessing", "Tokenization", "Weight Update", "Dataset Creation", 
    #   "Backpropagation", "Softmax Probability"
    
    # TODO: Rearrange these items in the correct order!
    my_pipeline = [
        "Data Collection",
        "Text Preprocessing",
        "Tokenization",
        "Dataset Creation",
        "Embedding",
        "Attention & Layers",
        "Softmax Probability",
        "Loss Calculation",
        "Backpropagation",
        "Weight Update"
    ]

    # --------------------------------------------------------------------------
    # EXERCISE 2: MATCH THE GLOSSARY TERMS
    # --------------------------------------------------------------------------
    # Match the following terms to their correct definitions.
    # Replace the empty strings in `my_matches` with 'A', 'B', 'C', 'D', or 'E'.
    #
    # Definitions:
    #   A: "The unique integer identifier mapped to a token."
    #   B: "Predicting the next output by feeding previous outputs back as input."
    #   C: "A unit of text (e.g., word or character) processed by the model."
    #   D: "A score measuring how wrong the model's prediction was compared to target."
    #   E: "A dictionary of all unique tokens known to the model."
    
    # TODO: Fill in the correct letters!
    my_matches = {
        "Token": "C",
        "Vocabulary": "E",
        "Token ID": "A",
        "Loss": "D",
        "Autoregressive": "B"
    }

    # --------------------------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------------------------
    print("Running tests...")
    pipeline_ok = verify_pipeline_order(my_pipeline)
    matches_ok = verify_term_matching(my_matches)

    if pipeline_ok and matches_ok:
        print("\n🎉 CONGRATULATIONS! You have successfully completed Lesson 0 Exercises!")
    else:
        print("\n⚠️ Double check your answers and try again!")
