class SimpleTokenizer:
    def __init__(self, vocab_list):
        self.vocab = {char: idx for idx, char in enumerate(vocab_list)}
    def encode(self, text):
        # TODO: Implement mapping, returning -1 for missing characters
        return [self.vocab.get(c, -1) for c in text]

if __name__ == "__main__":
    t = SimpleTokenizer(['a', 'b', 'c'])
    assert t.encode("abcz") == [0, 1, 2, -1]
    print("Tokenizer Exercise Pass!")
