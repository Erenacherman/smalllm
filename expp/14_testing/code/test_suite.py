# ==============================================================================
# File: test_suite.py
# Purpose: Define and run unit tests for model components.
# Why this file exists: To verify that our custom Tokenizer and CustomLinear
#                      layers function correctly.
# How it communicates with other files:
#   - Dynamically imports expp.06_tokenizer.code.tokenizer and expp.08_neural_network.code.layers
#     using importlib to bypass Python directory naming constraints.
# Inputs: Mock tensors and strings
# Outputs: Test assertions and test outcomes (OK / FAIL).
# ==============================================================================

import unittest
import importlib
import sys
import os
import torch

# Append root directory to sys.path to allow dynamic imports of 'expp' modules
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
if root_path not in sys.path:
    sys.path.append(root_path)

# Load classes dynamically to bypass folder names starting with numbers
tokenizer_mod = importlib.import_module("expp.06_tokenizer.code.tokenizer")
Tokenizer = tokenizer_mod.Tokenizer

layers_mod = importlib.import_module("expp.08_neural_network.code.layers")
CustomLinear = layers_mod.CustomLinear

class TestModelComponents(unittest.TestCase):
    def test_tokenizer(self):
        """Test that the character-level tokenizer encodes and decodes text losslessly."""
        tokenizer = Tokenizer("hello world")
        text = "hello"
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        self.assertEqual(decoded, text)
        
    def test_linear_shape(self):
        """Test that CustomLinear outputs correct dimensional shapes."""
        lin = CustomLinear(4, 2)
        x = torch.randn(3, 4)
        out = lin(x)
        self.assertEqual(out.shape, (3, 2))

if __name__ == "__main__":
    unittest.main()
