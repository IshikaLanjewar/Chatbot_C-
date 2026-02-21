import os 
import streamlit as st
from langchain_community.document_loaders import TextLoader
from  langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompts = ChatPromptTemplate.from_messages(
    [
        # System message defines AI behaviour
        ("system", "You are a helpful assistant. Please respond clearly to the question asked."),
       
        # User message contains placeholder {question}
        ("human", "Question:  {question}")
    ]
)

st.set_page_config(page_title="C++ RAG Chatbot", layout="wide")
st.title("💭C++ RAG Chatbot")
st.write("Ask any question related to C++ introduction")

load_dotenv()

@st.cache_resource 
def load_vector_store():
    loader = TextLoader(r"C:\Users\lanje\OneDrive\Desktop\SDP_GenAI\C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
          chunk_size = 200,
          chunk_overlap = 20 
     )
    final_documents = text_splitter.split_documents(documents)
    embedding = HuggingFaceEmbeddings(
          model_name = "all-miniLM-L6-v2"
     )
    db = FAISS.from_documents(final_documents, embedding)
    return db

db = load_vector_store()
llm = Ollama(model="gemma2:2b")
input_text = st.text_input("What question do you have in your mind ?")

if(input_text):
    with st.spinner(text="Thinking...."):
       docs = db.similarity_search(input_text)
       context = "\n".join([doc.page_content for doc in docs])
    prompt = f"""
  Answer the question using the context below

  Context: {context}
  Question: {input_text} 
  Answer: 
"""
formatted_prompt = prompts.format(question=input_text)
response = llm.invoke(formatted_prompt)
st.subheader("Answer")
st.write(response)





         