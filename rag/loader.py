
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os

def load_and_chunk_pdf(file_path: str) -> list[Document]:
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    filename = os.path.basename(file_path)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    for chunk in chunks:
        chunk.metadata["source"] = filename
        
    print(f"Created {len(chunks)} chunks from {filename}")
    
    return chunks

if __name__ == "__main__":
    import sys
    
    sample_path = "sample.pdf"
    if len(sys.argv) > 1:
        sample_path = sys.argv[1]
        
    if os.path.exists(sample_path):
        test_chunks = load_and_chunk_pdf(sample_path)
        print("\n--- First 3 Chunks ---")
        for i, chunk in enumerate(test_chunks[:3]):
            print(f"\nChunk {i+1}:")
            print(f"Metadata: {chunk.metadata}")
            print(f"Content:\n{chunk.page_content}")
    else:
        print(f"Skipping test: '{sample_path}' does not exist. Run with `python loader.py <path_to_pdf>` to test.")
