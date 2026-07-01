# Basic class implementation.
class StandardModule:
    def __init__(self):
        self.name = "BaseModule"
    def forward(self, x):
        return x

if __name__ == "__main__":
    m = StandardModule()
    print("Module initialized:", m.name)
