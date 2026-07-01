import re

def clean_extra(text):
    # TODO: Lowercase text and remove anything that is not a letter, number, space or period.
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\.]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

if __name__ == "__main__":
    assert clean_extra("Hello, World!!!") == "hello world"
    print("Preprocessing Exercise Pass!")
