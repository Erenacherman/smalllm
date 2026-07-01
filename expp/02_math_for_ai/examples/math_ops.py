# Pure python/numpy math operations.
import numpy as np

def manual_softmax(x):
    e_x = np.exp(x - np.max(x)) # subtract max for numerical stability
    return e_x / e_x.sum()

if __name__ == "__main__":
    logits = np.array([2.0, 1.0, 0.1])
    print("Softmax outputs:", manual_softmax(logits))
