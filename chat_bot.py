import streamlit as st
from PyPDF2 import PdfReader
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document

OpenAI_API_KEY = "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"

st.header("NoteBot")

# Sidebar for file upload
with st.sidebar:
    st.title("My Notes")
    file = st.file_uploader("Upload notes PDF and start asking questions", type="pdf")

if file is not None:
  
    my_pdf = PdfReader(file)
    text = ""
    for page in my_pdf.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_text(text)

    embeddings = OpenAIEmbeddings(api_key=OpenAI_API_KEY)
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    user_query = st.text_input("Type your query here")

    if user_query:
        matching_chunks = vector_store.similarity_search(user_query)
        
        llm = ChatOpenAI(
            api_key=OpenAI_API_KEY,
            max_tokens=300,
            temperature=0,
            model="gpt-3.5-turbo"
        )

        customized_prompt = ChatPromptTemplate.from_template(
            """You are my assistant tutor. Answer the question based on the following context.
If the answer is not in the context, simply say "I don't know".

Context:
{context}

Question:
{question}
"""
        )
        chain = create_stuff_documents_chain(llm, customized_prompt)

        output = chain.invoke({
            "question": user_query,
            "context": matching_chunks
        })

        if isinstance(output, dict):
            st.write(output.get("answer", output))
        else:
            st.write(output)
