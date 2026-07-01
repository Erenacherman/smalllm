import re

def preprocess(text):
    text = text.lower()
    # Normalize spaces
    text = re.sub(r'[\r\t\v\f]+', ' ', text)
    text = re.sub(r'\n+', ' \n ', text) # treat newline as a special structural indicator
    text = re.sub(r' +', ' ', text)
    return text.strip()

if __name__ == "__main__":
    sample = "Hello   \n World"
    print("Processed sample:", repr(preprocess(sample)))
