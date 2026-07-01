# Simple sliding window visualization.
if __name__ == "__main__":
    tokens = [1, 2, 3, 4, 5]
    context_length = 2
    for i in range(len(tokens) - context_length):
        x = tokens[i:i+context_length]
        y = tokens[i+1:i+context_length+1]
        print(f"X: {x} -> Y: {y}")
