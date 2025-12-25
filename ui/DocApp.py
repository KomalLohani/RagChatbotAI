import streamlit as st
import requests

API_URL = "http://localhost:8000/query"  # FastAPI backend

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

# --- Initialize Chat History ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.title("🤖 RAG Chatbot")
st.write("Ask questions about your documents. Powered by FAISS + Ollama.")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.number_input("Top K retrieved chunks", min_value=1, max_value=10, value=3)
    max_tokens = st.number_input("Max Tokens", min_value=50, max_value=500, value=200)
    st.markdown("---")
    if st.button("Clear Chat"):
        st.session_state.messages = []

# --- Display Chat History ---
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.write(msg["content"])

# --- User Input Box ---
if prompt := st.chat_input("Type your question..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display it immediately
    with st.chat_message("user"):
        st.write(prompt)

    # Make API request
    payload = {
        "question": prompt,
        "top_k": top_k,
        "max_tokens": max_tokens
    }

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Thinking..."):
            try:
                response = requests.post(API_URL, json=payload)
                data = response.json()

                answer = data.get("answer", "No answer received.")
                retrieved_chunks = data.get("retrieved", [])

                # Render answer
                message_placeholder.write(answer)

                # Add to history
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

                # Retrieved Docs Section
                with st.expander("📄 Retrieved Chunks"):
                    for i, chunk in enumerate(retrieved_chunks):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.info(chunk)

            except Exception as e:
                message_placeholder.error(f"Error: {e}")
