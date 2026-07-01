def format_prompt(user_text):
    # TODO: wrap user text in standard chat structure
    return f"User: {user_text}\nAI:"

if __name__ == "__main__":
    assert format_prompt("hello") == "User: hello\nAI:"
    print("Chat Exercise Pass!")
