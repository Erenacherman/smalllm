# Fill in the blanks.
class SquareLayer:
    def __init__(self):
        pass
    def __call__(self, x):
        # TODO: return the square of x
        return x ** 2

if __name__ == "__main__":
    layer = SquareLayer()
    assert layer(4) == 16
    print("OOP Exercise Pass!")
