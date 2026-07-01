import re

if __name__ == "__main__":
    dirty = "This IS an   Example!!!  "
    clean = dirty.lower().strip()
    clean = re.sub(r'\s+', ' ', clean)
    print(f"Before: '{dirty}'")
    print(f"After:  '{clean}'")
