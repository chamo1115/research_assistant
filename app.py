# app.py - Streamlit interface
import streamlit as st
from query import IntelligentResearchAssistant

st.title("📚 Research Assistant")
assistant = IntelligentResearchAssistant()

question = st.text_input("Ask about your research papers:")
if question:
    with st.spinner("Thinking..."):
        response = assistant.query(question)
    st.write("### Answer")
    st.write(response['answer'])
    
    with st.expander("View Sources"):
        for i, doc in enumerate(response['retrieved_chunks']):
            st.write(f"**Source {i+1}:** {doc.metadata.get('source', 'Unknown')}")
            st.write(doc.page_content[:200] + "...")