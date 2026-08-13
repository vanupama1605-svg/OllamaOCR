## to run this python code --> streamlist run OllamaApp.py
##  Ollama run gemma:2b from command prompt to install gemma:2b

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.llms import Ollama
from langchain_community.llms import ollama
from ollama import chat
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")

os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]=os.getenv("LANGCHAIN_PROJECT")

##Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful Assistant. Please respond to the question asked"),
        ("user", "Question:{question}"),
    ]
)

##streamlit framework
st.title("Langchain demo with gemma:2b model")
input_text=st.text_input("What question do you have in mind?")

##Ollama2 model call
llm = Ollama(model="gemma:2b")  ## 
output_parser = StrOutputParser()
chain = prompt|llm|output_parser

if input_text:
    # invoke expects a mapping for prompt variables
    st.write(chain.invoke({"question": input_text}))


