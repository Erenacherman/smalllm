# Simulation of streaming terminal prints.
import time
import sys

if __name__ == "__main__":
    msg = "Streaming text token-by-token..."
    for char in msg:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(0.05)
    print()
