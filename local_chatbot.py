from ollama import chat  # top-level function

# Make sure Ollama server is running locally:
# ollama serve
# And the model is pulled: ollama pull llama3

print("Local Chatbot Ready! Type 'exit' to stop.")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    # Directly use SDK function
    response = chat(
        model="llama3",
        messages=[{"role": "user", "content": user_input}]
    )

    # response is an object with message content
    print("AI:", response.message.content)
