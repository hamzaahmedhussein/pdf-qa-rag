
from langchain_community.vectorstores import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.documents import Document

def get_retriever(vector_store: Chroma, k: int = 4) -> VectorStoreRetriever:

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

def retrieve_chunks(retriever: VectorStoreRetriever, query: str) -> list[Document]:

    chunks = retriever.invoke(query)
    
    print(f"\n--- Retrieved {len(chunks)} chunks for query: '{query}' ---")
    for i, chunk in enumerate(chunks, 1):
        page_num = chunk.metadata.get("page", "Unknown")
        source = chunk.metadata.get("source", "Unknown")
        
        print(f"\n[Chunk {i}] (Source: {source} | Page: {page_num})")
        print(f"{chunk.page_content}")
        
    return chunks

if __name__ == "__main__":
    from embedder import load_existing_store
    
    try:
        vector_store = load_existing_store("chroma_db")
        
        retriever = get_retriever(vector_store, k=4)
        
        question = "What is the main topic of this document?"
        
        retrieve_chunks(retriever, question)
        
    except Exception as e:
        print(f"Failed to test retrieval: {e}")
        print("Make sure 'chroma_db' exists. Have you run embedder.py to populate it?")
