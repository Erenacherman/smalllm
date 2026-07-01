# Implement manual batching.
def make_batches(data, batch_size):
    # TODO: group data list into sublists of size batch_size
    return [data[i:i+batch_size] for i in range(0, len(data), batch_size)]

if __name__ == "__main__":
    batches = make_batches([1, 2, 3, 4, 5], 2)
    assert batches == [[1, 2], [3, 4], [5]]
    print("Dataset Exercise Pass!")
