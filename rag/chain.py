
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
import json

load_dotenv()

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about a document.
Use ONLY the context below to answer. If the answer is not in the context,
say "I don't know based on the provided document."
Always cite which page you got the answer from.

Context:
{context}

Question: {question}
Answer:"""

def build_qa_chain(vector_store: Chroma) -> dict:
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    return {"llm": llm, "retriever": retriever}

def ask(chain: dict, question: str) -> dict:
    llm = chain["llm"]
    retriever = chain["retriever"]
    
    source_documents = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in source_documents])
    
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    
    result = llm.invoke(prompt)
    
    raw_content = result.content
    if isinstance(raw_content, list):
        answer_text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) 
            for part in raw_content
        )
    else:
        answer_text = str(raw_content)
        
    pages = []
    for doc in source_documents:
        page = doc.metadata.get("page", "Unknown")
        if page not in pages:
            pages.append(page)
            
    return {
        "answer": answer_text,
        "sources": pages,
        "source_documents": source_documents
    }

def check_faithfulness(answer: str, source_chunks: list) -> dict:
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    context = "\n\n".join([doc.page_content for doc in source_chunks])
    
    prompt = f"""You are a fact-checker. Given a context and an answer, determine if the
answer is faithful to the context or if it contains information not present
in the context (hallucination).

Context: {context}
Answer: {answer}

Respond ONLY with valid JSON:
{{"faithful": true/false, "confidence": 0.0-1.0, "reason": "short explanation"}}"""

    try:
        response = llm.invoke(prompt)
        
        raw_content = response.content
        if isinstance(raw_content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in raw_content
            )
        else:
            content = str(raw_content)
            
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        return json.loads(content)
    except Exception as e:
        return {"faithful": True, "confidence": 0.0, "reason": f"Failed to check faithfulness: {str(e)}"}

if __name__ == "__main__":
    import sys
    import os
    
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from rag.embedder import load_existing_store
    
    try:
        store = load_existing_store("chroma_db")
        
        qa_chain = build_qa_chain(store)
        
        sample_question = "What is the main topic of this document?"
        print(f"Question: {sample_question}\n")
        
        response = ask(qa_chain, sample_question)
        
        print(f"Answer: {response['answer']}")
        print(f"Sources (Pages): {response['sources']}")
        
    except Exception as e:
        print(f"Test failed: {e}")
        print("Ensure 'chroma_db' exists. Run embedder.py to populate it first.")
