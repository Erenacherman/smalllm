# Basic TXT reading demonstration.
import os

if __name__ == "__main__":
    temp_file = "temp_demo.txt"
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write("Hello World from Lesson 4!")
        
    with open(temp_file, "r", encoding="utf-8") as f:
        content = f.read()
    print("Read content:", content)
    os.remove(temp_file)
