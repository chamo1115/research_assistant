# app.py - Streamlit interface with session memory
import streamlit as st
from query import IntelligentResearchAssistant

# Initialize session state
if "assistant" not in st.session_state:
    st.session_state.assistant = IntelligentResearchAssistant(
        verbose=False,
        session_id="streamlit_user"
    )
if "messages" not in st.session_state:
    st.session_state.messages = []

st.set_page_config(page_title="Research Assistant", page_icon="📚")
st.title("📚 Intelligent Research Assistant")

# Sidebar with info
with st.sidebar:
    st.header("About")
    st.write("This assistant searches your research papers and falls back to web search when needed.")
    
    if st.button("Clear Conversation"):
        st.session_state.assistant.clear_history()
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    st.caption("Powered by Gemini + LangChain")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("View Sources"):
                for i, source in enumerate(msg["sources"]):
                    st.markdown(f"**Source {i+1}:** {source['source']} (Page {source['page']})")
                    st.caption(source['content_preview'])
                    if i < len(msg["sources"]) - 1:
                        st.divider()

# Chat input
if prompt := st.chat_input("Ask about your research papers..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.assistant.query(prompt)
        
        st.markdown(response['answer'])
        
        # Display sources immediately if available
        if response.get('sources'):
            with st.expander("View Sources"):
                for i, source in enumerate(response['sources']):
                    st.markdown(f"**Source {i+1}:** {source['source']} (Page {source['page']})")
                    st.caption(source['content_preview'])
                    if i < len(response['sources']) - 1:
                        st.divider()
        
        # Add to history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response['answer'],
            "sources": response.get('sources', [])
        })