from llm_client import generate_text


def main():
    prompt = """
    You are an AI assistant.
    Explain what Python is in three sentences.
    """
    response = generate_text(prompt)
    print("\nRESPONSE FROM GEMINI:\n")
    print(response)


if __name__ == "__main__":
    main()
