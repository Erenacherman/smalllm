# Write dot product from scratch
def dot_product(v1, v2):
    # TODO: implement dot product
    return sum(a*b for a, b in zip(v1, v2))

if __name__ == "__main__":
    assert dot_product([1, 2], [3, 4]) == 11
    print("Math Exercise Pass!")
