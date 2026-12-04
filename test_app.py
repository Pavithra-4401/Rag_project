import streamlit as st

st.title("My AI Chatbot")
st.write("Streamlit is working successfully!")

question = st.chat_input("Type your question")

if question:
    st.write("You asked:", question)