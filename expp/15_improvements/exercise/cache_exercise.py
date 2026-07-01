def update_cache(cache, new_k):
    # TODO: Append the new Key vector to the cache
    cache.append(new_k)
    return cache

if __name__ == "__main__":
    c = [[0.1]]
    updated = update_cache(c, [0.2])
    assert updated == [[0.1], [0.2]]
    print("Cache Exercise Pass!")
