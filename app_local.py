import os
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch


@st.cache_resource
def get_local_embeddings():
    """Return a lightweight local embedding model."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource
def get_local_llm():
    """Load a small local HuggingFace model."""
    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )
    return HuggingFacePipeline(pipeline=pipe)


def load_and_split_pdfs(data_dir: str = "data"):
    """Load PDF files and split into chunks."""
    loader = PyPDFDirectoryLoader(data_dir)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    return splitter.split_documents(documents)


def build_vector_store(docs, embeddings, persist_dir="faiss_index"):
    """Create a FAISS vector store and save locally."""
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(persist_dir)
    return vs


@st.cache_resource
def load_vector_store(_embeddings, persist_dir="faiss_index"):
    """Load a FAISS vector store from disk."""
    if not os.path.exists(persist_dir):
        st.warning("Vector store not found. Please create it first.")
        return None
    return FAISS.load_local(
            persist_dir,
            _embeddings,
            allow_dangerous_deserialization=True
            )


PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are an expert assistant. Use the following context to answer the question clearly. "
        "If the answer is not in the context, say 'I don't know.'\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    ),
)


def query_vector_store(llm, vectorstore, question: str):
    """Query the retriever and LLM in a modern runnable chain."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain.invoke(question)


def main():
    st.set_page_config("Chat with PDF (Local)")
    st.title("Chat with PDFs - Local Mode")

    embeddings = get_local_embeddings()
    llm = get_local_llm()

    with st.sidebar:
        st.header("Vector Store")
        if st.button("Build or Update Vectors"):
            with st.spinner("Processing PDFs..."):
                docs = load_and_split_pdfs("data")
                build_vector_store(docs, embeddings)
                st.success("Vector store updated.")

    vectorstore = load_vector_store(embeddings)
    if not vectorstore:
        return

    user_query = st.text_input("Enter your question:")

    if st.button("Generate Answer"):
        with st.spinner("Generating response..."):
            answer = query_vector_store(llm, vectorstore, user_query)
            st.write(answer)


if __name__ == "__main__":
    main()
