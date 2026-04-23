import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatMistralAI(model='mistral-small-2506')

# Define the Prompt Template
chat_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a specialized information extraction agent. "
        "Your goal is to parse text and return key metadata and a summary. "
        "Strictly adhere to the 100-word limit for the summary."
    ),
    (
        "human",
        "Please extract the Director, Cast, Release Year, and Main Themes from the following text:\n\n{text_input}"
    )
])

# --- Streamlit UI ---
st.title("Information Extraction Tool")

# Input field
para = st.text_area("Give your paragraph:", height=200)

# Execution button
if st.button("Extract Information"):
    if para.strip():
        with st.spinner("Processing..."):
            # Invoke the chain
            final_prompt = chat_prompt.invoke({"text_input": para})
            response = llm.invoke(final_prompt)
            
            # Display Result
            st.subheader("Results")
            st.write(response.content)
    else:
        st.warning("Please provide a paragraph before clicking extract.")