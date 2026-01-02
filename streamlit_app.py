import streamlit as st
import requests
import json
from pathlib import Path

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="ClarifyAI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 ClarifyAI - Your PDF Assistant")
st.markdown("Upload PDFs and ask questions with guaranteed source citations")

if 'messages' not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📊 System Status")
    
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            stats = response.json()
            st.success("✅ System Online")
            st.metric("Documents", stats['total_documents'])
            st.metric("Chunks", stats['total_chunks'])
            st.caption(f"Model: {stats['llm_model']}")
        else:
            st.error("❌ System Offline")
    except:
        st.error("❌ Cannot connect to API")
        st.info("Run: `python main.py`")
    
    st.divider()
    
    st.header("📄 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=['pdf'])
    
    if uploaded_file:
        if st.button("📤 Upload & Index", use_container_width=True):
            with st.spinner("Processing PDF..."):
                try:
                    files = {'file': (uploaded_file.name, uploaded_file, 'application/pdf')}
                    response = requests.post(f"{API_URL}/upload_pdf", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"✅ Uploaded: {result['filename']}")
                        st.info(f"Pages: {result['pages_processed']} | Chunks: {result['chunks_created']}")
                    else:
                        st.error(f"❌ Upload failed: {response.text}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    st.divider()
    
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "citations" in message:
            if message["citations"]:
                with st.expander("📚 Sources"):
                    for citation in message["citations"]:
                        st.caption(f"📄 {citation['document']} - Page {citation['page']}")
            st.caption(f"🎯 Confidence: {message.get('confidence', 'N/A')}")

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": prompt},
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result['answer']
                    
                    st.markdown(answer)
                    
                    if result['citations']:
                        with st.expander("📚 Sources"):
                            for citation in result['citations']:
                                st.caption(f"📄 {citation['document']} - Page {citation['page']}")
                    
                    st.caption(f"🎯 Confidence: {result['confidence']}")
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": result['citations'],
                        "confidence": result['confidence']
                    })
                else:
                    error_msg = f"❌ Error: {response.text}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

with st.expander("ℹ️ About Hallucination Prevention"):
    st.markdown("""
    **This system prevents hallucinations through:**
    
    1. ✅ **Similarity Threshold**: Only relevant context is used
    2. ✅ **Empty Context Refusal**: Won't answer without sources
    3. ✅ **Strict Grounding**: LLM uses only provided context
    4. ✅ **Mandatory Citations**: Every answer includes sources
    5. ✅ **Confidence Scoring**: Rates answer reliability
    6. ✅ **Output Validation**: Checks for refusal phrases
    """)
