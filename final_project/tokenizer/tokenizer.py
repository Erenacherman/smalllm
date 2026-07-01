# ==============================================================================
# File: tokenizer.py
# Purpose: Optimized character-level Tokenizer with vocabulary caching.
# Why this file exists: To prevent slow $O(N \log N)$ vocabulary rebuilding by
#                      caching vocabulary states on disk and performing
#                      incremental vocabulary updates.
# How it communicates with other files:
#   - Used by backend/app.py and training/trainer.py to map characters to IDs.
#   - Writes/reads vocabulary state to storage/tokenizer_vocab.json.
# ==============================================================================

import os
import json

class Tokenizer:
    """
    Optimized character-level tokenizer with incremental update checks.
    """
    def __init__(self, vocab_path: str, initial_text: str = ""):
        self.vocab_path = vocab_path
        self.special_tokens = ["<pad>", "<unk>"]
        
        # Load vocab from disk if exists, otherwise build it
        if os.path.exists(self.vocab_path):
            self.load_vocab()
        else:
            self.build_vocab(initial_text)

    def build_vocab(self, text: str):
        """Construct the vocabulary from text from scratch and save to disk."""
        chars = sorted(list(set(text))) if text else []
        self.vocab = self.special_tokens + [c for c in chars if c not in self.special_tokens]
        self._build_maps()
        self.save_vocab()

    def _build_maps(self):
        """Reconstruct encoding and decoding index lookup maps."""
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for i, t in enumerate(self.vocab)}

    def load_vocab(self):
        """Load vocabulary from json file."""
        with open(self.vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        self._build_maps()

    def save_vocab(self):
        """Save vocabulary to json file."""
        os.makedirs(os.path.dirname(self.vocab_path), exist_ok=True)
        with open(self.vocab_path, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

    def update_vocab(self, new_text: str) -> bool:
        """
        Purpose: Update the vocabulary incrementally with any new characters.
        Inputs: new_text (str)
        Outputs: bool - True if vocabulary was modified, False otherwise.
        """
        new_chars = set(new_text)
        current_set = set(self.vocab)
        
        # Identify characters not currently present in vocabulary
        missing_chars = new_chars - current_set
        
        if missing_chars:
            # Append and sort only the newly found characters
            sorted_new = sorted(list(missing_chars))
            self.vocab = self.vocab + sorted_new
            self._build_maps()
            self.save_vocab()
            return True
            
        return False

    def encode(self, text: str) -> list[int]:
        """Convert character string into list of token IDs."""
        unk_id = self.token_to_id.get("<unk>", 1)
        return [self.token_to_id.get(c, unk_id) for c in text]

    def decode(self, ids: list[int]) -> str:
        """Convert list of token IDs back to string."""
        return "".join([self.id_to_token.get(i, "") for i in ids])

if __name__ == "__main__":
    print("Optimized Tokenizer compiled.")
