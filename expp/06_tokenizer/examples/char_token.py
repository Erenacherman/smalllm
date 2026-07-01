# Character level tokenization example
if __name__ == "__main__":
    text = "hello world"
    chars = sorted(list(set(text)))
    vocab = {c: i for i, c in enumerate(chars)}
    print("Vocabulary:", vocab)
    encoded = [vocab[c] for c in text]
    print("Encoded:", encoded)
