#!/usr/bin/env python3
"""
Intelligent Research Assistant - Query Interface
RAG system for querying knowledge base with Google Gemini
"""

import sys
import argparse
from typing import List, Dict, Any, Optional
from datetime import datetime

# === Imports for Agent ===
# For Chroma vector store
from langchain_chroma import Chroma
# For other components
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_core.callbacks import StdOutCallbackHandler

# NEW AGENT IMPORTS
from langchain.agents import create_agent
from langchain_core.tools.retriever import create_retriever_tool
from langchain_tavily import TavilySearch
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

from config import config

session_histories = {}

class IntelligentResearchAssistant:
    """Agent-based RAG system with tools and memory"""
    
    def __init__(self, verbose: bool = False, session_id: str = "default"):
        print("=" * 60)
        print("INTELLIGENT RESEARCH ASSISTANT AGENT")
        print("=" * 60)
        print(f"Model: {config.LLM_MODEL}")
        print(f"Knowledge base: {config.VECTOR_STORE_PATH}")
        print("=" * 60)
        
        self.verbose = verbose
        self.session_id = session_id
        self.callback_handler = StdOutCallbackHandler() if verbose else None
        
        # Initialize components
        self._initialize_embeddings()
        self._initialize_vector_store()
        self._initialize_llm()
        self._initialize_tools()
        self._initialize_agent()

        print("✅ Agent initialized with tools + memory!")
        print("Type 'help' for commands or 'quit' to exit\n")
    
    def _initialize_embeddings(self):
        """Initialize Gemini embeddings"""
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=config.GOOGLE_API_KEY
        )
    
    def _initialize_vector_store(self):
        """Load existing vector store"""
        try:
            self.vector_store = Chroma(
                persist_directory=config.VECTOR_STORE_PATH,
                embedding_function=self.embeddings,
                collection_name="research_documents_fixed"
            )
            
            # Get collection info
            collection = self.vector_store._collection
            if collection:
                count = collection.count()
                print(f"📚 Loaded knowledge base with {count} document chunks")
            else:
                print("⚠ Vector store appears empty. Run 'python ingest.py' first.")
                
        except Exception as e:
            print(f"❌ Error loading vector store: {e}")
            print("Please run 'python ingest.py' to create the knowledge base first.")
            sys.exit(1)
    
    def _initialize_llm(self):
        """Initialize Gemini LLM"""
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            google_api_key=config.GOOGLE_API_KEY,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            safety_settings={item["category"]: item["threshold"] for item in config.SAFETY_SETTINGS}
        )
    
    
    def _initialize_tools(self):
        """Create tools for the agent: PDF retriever + Tavily search"""

        self.tools = []

        # 1. Create retriever from vector_store

        self.retriever = self.vector_store.as_retriever(
            search_kwargs = {
                "k": config.RETRIEVER_K
            }
        )

        # 2. Wrap retriever as a tool

        retriever_tool = create_retriever_tool(
            self.retriever,
            name="research_paper_search",
            description="""Search through your personal research papers and PDF documents. Returns relevant chunks with source filenames and page numbers. Use this for questions about agent systems, LLM frameworks, memory, and any topics covered in document collection"""
        )

        self.tools.append(retriever_tool)

        # 3. Add Tavily search tool if API key is available 

        if hasattr(config, 'TAVILY_API_KEY') and config.TAVILY_API_KEY:
            try:
                search_tool = TavilySearch(
                    api_key=config.TAVILY_API_KEY,
                    max_results=3,
                    description="""Use this ONLY when the answer is not in your research papers or you believe research paper does not include the most up-to-date or best possible answer. Searches the web for current information, recent developments, or topics not covered in your document collection."""
                )

                self.tools.append(search_tool)
                print("🌐 Web search enabled (Tavily)")
            except Exception as e:
                print(f"⚠️ Tavily search disabled: {e}")
        else:
            print("ℹ️ Web search disabled (no API key)")
    

    def _initialize_agent(self):

        """Create the agent with tools and memory"""
        # System prompt for the agent
        system_prompt = """You are an intelligent research assistant with access to:
        
        1. A collection of research papers (use research_paper_search)
        2. Web search (use tavily_search_results_json) - only when needed

        Rules: 
        - Always check your research papers first before using web search
        - If you find the answer in papers, cite them with the actual filename from the metadata, NOT "research_paper_search"
        - Example citation: [Source: 2309.0786v3.pdf, Page 13]
        - Use web search ONLY if the papers don't contain the information
        - For follow-up questions, use the conversation history for context
        - Be concise but thorough
        - Maintain the total token output at less than or equal to 2048 tokens
        """

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=system_prompt
        )

        # Set up memory wrapper
        self.agent_with_memory = RunnableWithMessageHistory(
            self.agent,
            self._get_session_history,
            input_messages_key="messages",
            history_messages_key="chat_history"
        )

    def _get_session_history(self,session_id: str) -> BaseChatMessageHistory:

        """Get or create chat history for a session"""

        if session_id not in session_histories:
            session_histories[session_id] = ChatMessageHistory()
        return session_histories[session_id]
    
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query using agent with tools and memory"""
        print(f"\n🔍 Query: {question}")
        print("-" * 40)
        
        try:
            retrieved_docs = self.retriever.invoke(question)

            # Agent invocation with session memory
            result = self.agent_with_memory.invoke(
                {"messages": [{"role":"user","content":question}]},
                config={"configurable": {"session_id": self.session_id}}
            )

            # Extract the answer from the messages
            messages = result.get("messages", [])
            answer = "No answer generated"
            
            if messages:
                # Get the last message (assistant's response)
                last_message = messages[-1]
                
                # Handle different message formats
                if hasattr(last_message, 'content'):
                    # If it's a message object with content attribute
                    answer = last_message.content
                elif isinstance(last_message, dict):
                    # If it's a dictionary
                    answer = last_message.get('content', str(last_message))
                else:
                    # Fallback to string representation
                    answer = str(last_message)
                
                # If the answer contains structured content blocks, extract just the text
                if isinstance(answer, list):
                    # Extract text from content blocks
                    text_parts = []
                    for block in answer:
                        if isinstance(block, dict) and block.get('type') == 'text':
                            text_parts.append(block.get('text', ''))
                        elif isinstance(block, str):
                            text_parts.append(block)
                    answer = ' '.join(text_parts) if text_parts else str(answer)

            response = {
                "answer": answer,
                "sources": self._format_sources(retrieved_docs),
                "retrieved_chunks": retrieved_docs,
                "query": question
            }
            
            return response
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
            return {
                "answer": f"I encountered an error while processing your query: {str(e)}",
                "sources": [],
                "retrieved_chunks": [],
                "query": question
            }
    
    def _format_sources(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Format source documents for display"""
        sources = []
        for doc in documents:
            source_info = {
                "content_preview": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "full_content": doc.page_content,
                "similarity_score": getattr(doc, "score", None)
            }
            sources.append(source_info)
        return sources
    
    def debug_retrieval(self, question: str):
        """Debug function to see what's being retrieved"""
        print(f"\n🔧 DEBUG - Retrieval for: '{question}'")
        print("-" * 50)
        
        try:
            docs = self.retriever.invoke(question)
            
            if not docs:
                print("No documents retrieved (possibly below similarity threshold)")
                return
            
            print(f"Retrieved {len(docs)} document(s):")
            
            for i, doc in enumerate(docs):
                print(f"\n📄 Document {i+1}:")
                print(f"   Source: {doc.metadata.get('source', 'Unknown')}")
                print(f"   Page: {doc.metadata.get('page', 'N/A')}")
                if hasattr(doc, 'score'):
                    print(f"   Score: {doc.score:.4f}")
                print(f"   Content preview:")
                print(f"   '{doc.page_content[:200]}...'")
                print("-" * 30)
                
        except Exception as e:
            print(f"Error during debug: {e}")
    
    def show_help(self):
        """Display help information"""
        print("\n" + "=" * 60)
        print("HELP - AGENT COMMANDS")
        print("=" * 60)
        print("📝 Ask any question - the agent will:")
        print("   1. Search your research papers first")
        print("   2. Fall back to web search if needed")
        print("   3. Remember conversation context")
        print("\n⚙️ Commands:")
        print("  debug <question>  - Show raw retrieval (bypass agent)")
        print("  history          - Show conversation history")
        print("  clear            - Clear conversation memory")
        print("  verbose          - Toggle detailed output")
        print("  help             - Show this help")
        print("  quit             - Exit")
        print("=" * 60)

    def show_history(self):
        """Display conversation history"""

        history = session_histories.get(self.session_id)
        if history and history.messages:
            print("\n📜 Conversation History:")
            for msg in history.messages:
                print(f"  {msg.type}: {msg.content[:50]}...")
        else:
            print("No history yet")


    def clear_history(self):
        """Clear conversation history"""
        if self.session_id in session_histories:
            del session_histories[self.session_id]
        print("✅ Conversation history cleared")


def main():
    """Interactive loop with session support"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--verbose', '-v', action='store_true')
    parser.add_argument('--session', '-s', default='user_1')
    args = parser.parse_args()
    
    assistant = IntelligentResearchAssistant(
        verbose=args.verbose,
        session_id=args.session
    )
    
    while True:
        try:
            user_input = input("\n🤔 You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                assistant.show_help()
            elif user_input.lower() == 'history':
                assistant.show_history()
            elif user_input.lower() == 'clear':
                assistant.clear_history()
            elif user_input.lower().startswith('debug '):
                q = user_input[6:].strip()
                assistant.debug_retrieval(q)
            elif user_input.lower() == 'verbose':
                assistant.verbose = not assistant.verbose
                #Recreate agent with new verbose setting
                assistant.callback_handler = StdOutCallbackHandler() if assistant.verbose else None
                assistant._initialize_agent()
                print(f"Verbose mode: {'ON' if assistant.verbose else 'OFF'}")
                continue
            else:
                # Reinitialize agent with new verbose setting
                assistant._initialize_agent()  # This recreates the agent with new verbose flag
                print(f"Verbose mode: {'ON' if assistant.verbose else 'OFF'}")
                continue
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()





## Code to chain the tools without giving an agent the power to decide when to use them (will also need to modify other functions to use this)
#     def _initialize_modern_qa_chain(self):
#         """Create the QA chain with retrieval"""
#         # Create retriever
#         self.retriever = self.vector_store.as_retriever(
#             search_kwargs={
#                 "k": config.RETRIEVER_K
#             }
#         )
        
#         system_template = """You are an Intelligent Research Assistant. Your task is to answer questions based ONLY on the provided context.

# CONTEXT:
# {context}

# INSTRUCTIONS:
# 1. Answer the question using ONLY information from the context above
# 2. If the context doesn't contain relevant information, say: "I cannot find relevant information in the provided documents."
# 3. Always cite your sources using [Source: filename, page X]
# 4. Keep answers concise but complete
# 5. Do not make up information or use external knowledge"""

        
#         # Create prompt template
#         self.prompt_template = ChatPromptTemplate.from_messages([
#             ("system", system_template),
#             ("human", "Question: {input}")
#         ])

#         # Create the document processing chain (STEP 1)
#         # This defines how retrieved documents are combined and passed to the LLM
#         self.document_chain = create_stuff_documents_chain(
#             llm=self.llm,
#             prompt=self.prompt_template,
#         )
        
#         # Create the final retrieval chain (STEP 2)
#         # This links the retriever with the document processing chain
#         self.qa_chain = create_retrieval_chain(
#             retriever=self.retriever,
#             combine_docs_chain=self.document_chain
#         )
        
#         print("✓ Modern RAG chain initialized (using create_retrieval_chain)")