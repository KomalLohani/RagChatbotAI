from transformers import AutoTokenizer, AutoModelForCausalLM
from query_index import query_index

# Load LLaMA 3 model
MODEL_PATH = "meta-llama/Llama-3-7b-hf"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto")

# Chat loop
conversation_history = []

def chat_with_context(user_input):
    # Add user input to history
    conversation_history.append(f"User: {user_input}")
    
    # Retrieve top documents from FAISS
    retrieved_docs = query_index(user_input, top_k=2)
    context = "\n".join(retrieved_docs)
    
    # Prepare prompt
    prompt = f"Answer the question based on the context below:\n\nContext: {context}\n\nQuestion: {user_input}\nAnswer:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=150, do_sample=True, temperature=0.7)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract answer (after last "Answer:")
    if "Answer:" in response:
        response = response.split("Answer:")[-1].strip()
    
    # Add AI response to history
    conversation_history.append(f"AI: {response}")
    
    return response

# Run chatbot
if __name__ == "__main__":
    print("RAG Chatbot Ready! Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        answer = chat_with_context(user_input)
        print("AI:", answer)
