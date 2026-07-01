# Lesson 7: Dataset & DataLoader

## 1. Why This Folder Exists
To prepare training samples for a next-character prediction task using sliding context windows.

## 2. What Problem It Solves
It slices token lists into parallel matching segments ($X$ and $Y$) and groups them into batches without relying on PyTorch's native `DataLoader` library wrapper.

## 3. How It Connects to the Rest of the Project
The batches output by this module are fed step-by-step to the neural network during training.
