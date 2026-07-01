import numpy as np

def matmul(a, b):
    return np.dot(a, b)

if __name__ == "__main__":
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5], [6]])
    print("Matrix multiplication result:
", matmul(a, b))
