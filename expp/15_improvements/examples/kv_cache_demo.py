# Conceptual mock of KV caching.
if __name__ == "__main__":
    cache_k = []
    print("Empty cache:", cache_k)
    # Add token 1 key
    cache_k.append([0.1, 0.2])
    # Add token 2 key
    cache_k.append([-0.3, 0.5])
    print("Cached keys after 2 tokens:", cache_k)
