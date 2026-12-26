
import streamlit as st
import sys

sys.path.insert(0, "/content/ShopEase_AI")

from chatbot import get_response

st.set_page_config(
    page_title="ShopEase AI",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ ShopEase AI")
st.subheader("Your Smart Shopping Assistant")

st.write("Welcome! Ask me about orders, payments, returns and products.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask ShopEase AI anything...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.write(question)

    answer = get_response(question)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    with st.chat_message("assistant"):
        st.write(answer)
