
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

load_dotenv()

def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def embed_and_store(chunks: list[Document], persist_dir: str = "chroma_db") -> Chroma:
    embeddings = get_embeddings()
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    
    return vectorstore

def load_existing_store(persist_dir: str = "chroma_db") -> Chroma:
    embeddings = get_embeddings()
    
    return Chroma(
        persist_directory=persist_dir, 
        embedding_function=embeddings
    )
