# Modular chat loop.
class ChatSession:
    def __init__(self, tokenizer, model, context_len=128):
        self.tokenizer = tokenizer
        self.model = model
        self.context_len = context_len
        self.history_ids = []
        
    def add_message(self, text: str):
        self.history_ids.extend(self.tokenizer.encode(text))
        # Keep only the last context_len tokens
        if len(self.history_ids) > self.context_len:
            self.history_ids = self.history_ids[-self.context_len:]

if __name__ == "__main__":
    print("ChatInterface session class initialized.")
