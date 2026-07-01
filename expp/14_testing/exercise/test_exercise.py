import unittest
import torch

class SimpleTest(unittest.TestCase):
    def test_shape(self):
        t = torch.randn(2, 3)
        # TODO: Assert shape is equal to (2, 3)
        self.assertEqual(t.shape, (2, 3))

if __name__ == "__main__":
    unittest.main()
