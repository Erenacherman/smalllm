# Detailed manual Tokenizer.
class Tokenizer:
    def __init__(self, text=""):
        special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        chars = sorted(list(set(text))) if text else []
        self.vocab = special_tokens + [c for c in chars if c not in special_tokens]
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for i, t in enumerate(self.vocab)}
        
    def encode(self, text: str) -> list[int]:
        return [self.token_to_id.get(c, self.token_to_id["<unk>"]) for c in text]
        
    def decode(self, ids: list[int]) -> str:
        return "".join([self.id_to_token.get(i, "<unk>") for i in ids])

if __name__ == "__main__":
    tokenizer = Tokenizer("hello world")
    encoded = tokenizer.encode("hello")
    print("Encoded 'hello':", encoded)
    print("Decoded back:", tokenizer.decode(encoded))
