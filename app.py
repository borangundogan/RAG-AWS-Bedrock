import os
import boto3
import streamlit as st

from langchain_community.embeddings import BedrockEmbeddings
from langchain.llms.bedrock import Bedrock
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# AWS + LangChain setup
@st.cache_resource
def get_bedrock_client():
    return boto3.client(service_name="bedrock-runtime")

@st.cache_resource
def get_bedrock_embeddings(client):
    return BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=client)

# Data ingestion
def load_and_split_pdfs(data_dir: str = "data"):
    loader = PyPDFDirectoryLoader(data_dir)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,  # smaller = faster retrieval + better context recall
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

# Vector Store
def build_vector_store(docs, embeddings, persist_dir="faiss_index"):
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(persist_dir)
    return vs

@st.cache_resource
def load_vector_store(embeddings, persist_dir="faiss_index"):
    if not os.path.exists(persist_dir):
        st.warning("Vector store not found. Please create it from the sidebar.")
        return None
    return FAISS.load_local(persist_dir, embeddings)

# LLMs
@st.cache_resource
def get_llm(model_name: str, client):
    model_map = {
        "claude": ("anthropic.claude-v2", {"max_tokens_to_sample": 512}),
        "llama2": ("meta.llama2-70b-chat-v1", {"max_gen_len": 512}),
        "ai21": ("ai21.j2-mid-v1", {"maxTokens": 512}),
    }
    model_id, kwargs = model_map[model_name]
    return Bedrock(model_id=model_id, client=client, model_kwargs=kwargs)


# Prompt Template
PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Human: Use the following context to answer the question in ~250 words, "
        "with detailed explanations. If unsure, say 'I don't know.'\n\n"
        "<context>\n{context}\n</context>\n\n"
        "Question: {question}\n\nAssistant:"
    ),
)

# Retrieval QA
def query_vector_store(llm, vectorstore, question: str):
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3}),
        chain_type="stuff",
        return_source_documents=False,
        chain_type_kwargs={"prompt": PROMPT},
    )
    result = qa({"query": question})
    return result["result"]

# Streamlit App
def main():
    st.set_page_config("Chat with PDF (AWS Bedrock)")
    st.title("Chat with PDFs using AWS Bedrock")

    client = get_bedrock_client()
    embeddings = get_bedrock_embeddings(client)

    # Sidebar
    with st.sidebar:
        st.header("Vector Store")
        if st.button("📦 Build / Update Vectors"):
            with st.spinner("Processing and embedding PDFs..."):
                docs = load_and_split_pdfs("data")
                build_vector_store(docs, embeddings)
                st.success("Vector store updated successfully!")

    # Load vector store
    vectorstore = load_vector_store(embeddings)
    if not vectorstore:
        return

    user_query = st.text_input("Ask a question about the PDF content:")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Claude Output"):
            with st.spinner("Generating response..."):
                llm = get_llm("ai21", client)
                answer = query_vector_store(llm, vectorstore, user_query)
                st.write(answer)
    with col2:
        if st.button("🦙 Llama2 Output"):
            with st.spinner("Generating response..."):
                llm = get_llm("llama2", client)
                answer = query_vector_store(llm, vectorstore, user_query)
                st.write(answer)


if __name__ == "__main__":
    main()
