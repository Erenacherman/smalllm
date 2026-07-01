import torch
import random

class TextDataset:
    def __init__(self, token_ids: list[int], context_length: int):
        self.token_ids = token_ids
        self.context_length = context_length
        self.inputs, self.targets = self._create_windows()
        
    def _create_windows(self):
        inputs, targets = [], []
        for i in range(len(self.token_ids) - self.context_length):
            x = self.token_ids[i : i + self.context_length]
            y = self.token_ids[i + 1 : i + self.context_length + 1]
            inputs.append(x)
            targets.append(y)
        return inputs, targets

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx]), torch.tensor(self.targets[idx])

class DataLoader:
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
            if len(batch_idx) < self.batch_size:
                continue # Skip partial batches
                
            x_batch = torch.stack([self.dataset[j][0] for j in batch_idx])
            y_batch = torch.stack([self.dataset[j][1] for j in batch_idx])
            yield x_batch, y_batch

if __name__ == "__main__":
    ds = TextDataset([1, 2, 3, 4, 5, 6, 7, 8], 3)
    loader = DataLoader(ds, 2)
    for x, y in loader:
        print("Batch X:", x.shape, "Batch Y:", y.shape)
        break
