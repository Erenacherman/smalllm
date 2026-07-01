# ==============================================================================
# File: dataset.py
# Purpose: Define custom dataset window slicer and batch loader.
# Why this file exists: To prepare batches of sequence data for model training
#                      without calling PyTorch's native DataLoader utilities.
# How it communicates with other files:
#   - Imported by backend/app.py and training/trainer.py.
# Inputs: List of integer Token IDs
# Outputs: Batches of parallel input/target tensors
# ==============================================================================

import torch
import random

class TextDataset:
    """
    Slices a continuous token list into overlapping training windows.
    """
    def __init__(self, token_ids: list[int], context_length: int):
        self.token_ids = token_ids
        self.context_length = context_length
        self.inputs, self.targets = self._create_windows()
        
    def _create_windows(self):
        inputs = []
        targets = []
        
        # If corpus is smaller than context length, pad with zeros
        if len(self.token_ids) <= self.context_length:
            padding_len = (self.context_length + 1) - len(self.token_ids)
            self.token_ids = self.token_ids + [0] * padding_len
            
        for i in range(len(self.token_ids) - self.context_length):
            x = self.token_ids[i : i + self.context_length]
            y = self.token_ids[i + 1 : i + self.context_length + 1]
            inputs.append(x)
            targets.append(y)
            
        return inputs, targets

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.inputs[idx]), torch.tensor(self.targets[idx])


class DataLoader:
    """
    Groups inputs and targets into batches and shuffles them for training.
    """
    def __init__(self, dataset: TextDataset, batch_size: int, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
            
        for i in range(0, len(indices), self.batch_size):
            batch_idx = indices[i : i + self.batch_size]
            
            # Skip incomplete tail batch to maintain consistent tensor dimensions
            if len(batch_idx) < self.batch_size:
                continue
                
            x_batch = torch.stack([self.dataset[j][0] for j in batch_idx])
            y_batch = torch.stack([self.dataset[j][1] for j in batch_idx])
            
            yield x_batch, y_batch

if __name__ == "__main__":
    print("Dataset module compiled.")
