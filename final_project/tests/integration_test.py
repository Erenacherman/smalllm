# ==============================================================================
# File: integration_test.py
# Purpose: Full system integration tests validating parsing, models, and checkpoints.
# Why this file exists: To ensure that refactoring, directory restructurings, 
#                      and mathematical layers function correctly under typical workflows.
# How it communicates with other files: Runs imports against model, dataset, 
#                                      parsers, and tokenizer modules.
# Inputs: Mock string documents and mock training tensors.
# Outputs: Assertion validation logs.
# ==============================================================================

import os
import sys
import unittest
import torch
import shutil

# Set path relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from tokenizer.tokenizer import Tokenizer
from models.model import LanguageModel
from dataset.dataset import TextDataset, DataLoader
from dataset.parsers import parse_document

class TestSLMIntegration(unittest.TestCase):
    def setUp(self):
        # Create temp testing path
        self.test_dir = os.path.join(BASE_DIR, 'tests', 'temp_test')
        os.makedirs(self.test_dir, exist_ok=True)
        self.vocab_path = os.path.join(self.test_dir, 'test_vocab.json')
        self.corpus_path = os.path.join(self.test_dir, 'test_corpus.txt')
        
    def tearDown(self):
        # Clean up temporary test assets
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_parsing_and_tokenization(self):
        """Test file text extraction and incremental tokenization."""
        # Create a mock text file
        mock_file = os.path.join(self.test_dir, "doc1.txt")
        with open(mock_file, 'w', encoding='utf-8') as f:
            f.write("Hello Deep Learning World. hello.")
            
        extracted = parse_document(mock_file)
        self.assertEqual(extracted, "Hello Deep Learning World. hello.")
        
        # Test incremental tokenization
        tok = Tokenizer(self.vocab_path, "initial text")
        original_vocab_size = len(tok.vocab)
        
        # Vocab should grow if new letters are added
        vocab_modified = tok.update_vocab(extracted)
        self.assertTrue(vocab_modified)
        self.assertGreater(len(tok.vocab), original_vocab_size)
        
        # Test lossless mapping
        ids = tok.encode("hello")
        decoded = tok.decode(ids)
        self.assertEqual(decoded, "hello")

    def test_dataset_windowing(self):
        """Test dataset sliding windows construction and dataloader batching."""
        tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        dataset = TextDataset(tokens, context_length=3)
        
        # Check window lengths: 10 - 3 = 7 samples
        self.assertEqual(len(dataset), 7)
        
        # Verify shifts
        x, y = dataset[0]
        self.assertEqual(x.tolist(), [0, 1, 2])
        self.assertEqual(y.tolist(), [1, 2, 3])
        
        # Test dataloader batching
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        batches = list(loader)
        self.assertEqual(len(batches), 3) # 7 // 2 = 3 batches, 1 sample dropped
        
        bx, by = batches[0]
        self.assertEqual(bx.shape, (2, 3))
        self.assertEqual(by.shape, (2, 3))

    def test_model_forward_and_generation(self):
        """Test that the language model processes shapes correctly and generates output."""
        # Small model for test speed
        model = LanguageModel(vocab_size=10, context_length=8, dim=16, num_heads=2, num_layers=1)
        
        idx = torch.randint(0, 10, (2, 4)) # Batch size 2, Context size 4
        targets = torch.randint(0, 10, (2, 4))
        
        # Forward pass
        logits, loss = model(idx, targets)
        self.assertEqual(logits.shape, (2, 4, 10))
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0)
        
        # Generation step
        seed = torch.randint(0, 10, (1, 3))
        generated = model.generate(seed, max_new_tokens=5, temperature=1.0)
        self.assertEqual(generated.shape, (8,)) # 3 seed + 5 generated = 8 tokens

if __name__ == "__main__":
    unittest.main()
