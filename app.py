
import streamlit as st
import tempfile
import os

from rag.loader import load_and_chunk_pdf
from rag.embedder import embed_and_store
from rag.chain import build_qa_chain, ask, check_faithfulness

st.set_page_config(page_title="PDF Q&A")

st.title("PDF Q&A  Ask your document anything")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "processed" not in st.session_state:
    st.session_state.processed = False

def clear_session():
    st.session_state.chat_history = []
    st.session_state.chain = None
    st.session_state.processed = False

with st.sidebar:
    st.header("Upload Document")
    
    uploaded_file = st.file_uploader(
        "Upload a PDF", 
        type=["pdf"], 
        on_change=clear_session, 
        key="pdf_uploader"
    )
    
    if uploaded_file and not st.session_state.processed:
        with st.spinner("Processing your PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
                
            try:
                chunks = load_and_chunk_pdf(tmp_path)
                
                vector_store = embed_and_store(chunks, persist_dir="chroma_db")
                
                chain = build_qa_chain(vector_store)
                
                st.session_state.chain = chain
                st.session_state.processed = True
                st.session_state.num_chunks = len(chunks)
            except Exception as e:
                st.error(f"Error processing the PDF: {str(e)}")
                st.session_state.processed = False
            finally:
                os.unlink(tmp_path)
                
    if st.session_state.processed:
        st.success(f"Ready! {st.session_state.num_chunks} chunks indexed.")
        
    if st.button("Clear and upload new PDF"):
        clear_session()
        st.rerun()

if not st.session_state.processed:
    st.info("Welcome! Please upload a PDF in the sidebar to get started.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                faithful_data = msg.get("faithfulness")
                if faithful_data:
                    is_faithful = faithful_data.get("faithful", True)
                    conf = faithful_data.get("confidence", 0.0)
                    if is_faithful:
                        st.success(f"Faithful to document ({conf:.1%})")
                    else:
                        st.warning(f"Answer may contain info not in document ({conf:.1%})")
                        
                if "sources" in msg:
                    if msg["sources"] or msg.get("source_documents"):
                        with st.expander("Source pages"):
                            st.write(f"**Pages identified:** {', '.join(map(str, msg['sources']))}")
                            for doc in msg.get("source_documents", []):
                                page_num = doc.metadata.get("page", "?")
                                snippet = doc.page_content.replace('\n', ' ')
                                st.markdown(f"- **Page {page_num}**: _{snippet[:200]}..._")

    if question := st.chat_input("Ask a question about your document..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
            
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    response = ask(st.session_state.chain, question)
                    
                    answer = response["answer"]
                    sources = response["sources"]
                    source_docs = response.get("source_documents", [])
                    
                st.write(answer)
                
                faithfulness_result = None
                if source_docs:
                    with st.spinner("Checking answer faithfulness..."):
                        faithfulness_result = check_faithfulness(answer, source_docs)
                        is_faithful = faithfulness_result.get("faithful", True)
                        conf = faithfulness_result.get("confidence", 0.0)
                        if is_faithful:
                            st.success(f"Faithful to document ({conf:.1%})")
                        else:
                            st.warning(f"Answer may contain info not in document ({conf:.1%})")
                
                if sources or source_docs:
                    with st.expander("Source pages"):
                        st.write(f"**Pages identified:** {', '.join(map(str, sources))}")
                        for doc in source_docs:
                            page_num = doc.metadata.get("page", "?")
                            snippet = doc.page_content.replace('\n', ' ')
                            st.markdown(f"- **Page {page_num}**: _{snippet[:200]}..._")
                            
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "source_documents": source_docs,
                    "faithfulness": faithfulness_result
                })
            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")
