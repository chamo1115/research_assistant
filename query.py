#!/usr/bin/env python3
"""
Intelligent Research Assistant - Query Interface
RAG system for querying knowledge base with Google Gemini
"""

import sys
from typing import List, Dict, Any, Optional
from datetime import datetime

# === CORRECT IMPORTS PER OFFICIAL DOCS ===
# For Chroma vector store
from langchain_chroma import Chroma
# For other components
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.callbacks import StdOutCallbackHandler

from config import config

class IntelligentResearchAssistant:
    """Main RAG system for querying the knowledge base"""
    
    def __init__(self, verbose: bool = False):
        print("=" * 60)
        print("INTELLIGENT RESEARCH ASSISTANT")
        print("=" * 60)
        print(f"Model: {config.LLM_MODEL}")
        print(f"Knowledge base: {config.VECTOR_STORE_PATH}")
        print("=" * 60)
        
        self.verbose = verbose
        self.callback_handler = StdOutCallbackHandler() if verbose else None
        
        # Initialize components
        self._initialize_embeddings()
        self._initialize_vector_store()
        self._initialize_llm()
        self._initialize_modern_qa_chain()
        
        print("✅ System initialized and ready!")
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
    
    def _initialize_modern_qa_chain(self):
        """Create the QA chain with retrieval"""
        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={
                "k": config.RETRIEVER_K
            }
        )
        
        system_template = """You are an Intelligent Research Assistant. Your task is to answer questions based ONLY on the provided context.

CONTEXT:
{context}

INSTRUCTIONS:
1. Answer the question using ONLY information from the context above
2. If the context doesn't contain relevant information, say: "I cannot find relevant information in the provided documents."
3. Always cite your sources using [Source: filename, page X]
4. Keep answers concise but complete
5. Do not make up information or use external knowledge"""

        
        # Create prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_template),
            ("human", "Question: {input}")
        ])

        # Create the document processing chain (STEP 1)
        # This defines how retrieved documents are combined and passed to the LLM
        self.document_chain = create_stuff_documents_chain(
            llm=self.llm,
            prompt=self.prompt_template,
        )
        
        # Create the final retrieval chain (STEP 2)
        # This links the retriever with the document processing chain
        self.qa_chain = create_retrieval_chain(
            retriever=self.retriever,
            combine_docs_chain=self.document_chain
        )
        
        print("✓ Modern RAG chain initialized (using create_retrieval_chain)")
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the knowledge base and return response with sources"""
        print(f"\n🔍 Query: {question}")
        print("-" * 40)
        
        try:
            # Get response from modern QA chain
            # Note: Uses "input" key instead of "query" in the old API
            # STEP 1 — Manually retrieve documents
            retrieved_docs = self.retriever.invoke(question)

            # STEP 2 — Run document chain directly (bypass create_retrieval_chain)
            result = self.document_chain.invoke({
                "input": question,
                "context": retrieved_docs
            })

            # The document chain returns the final answer string directly
            answer = result

            # Use raw retrieved docs (NOT chain-returned context)
            context_docs = retrieved_docs
            
            # Format response to match your expected structure
            response = {
                "answer": answer,
                "sources": self._format_sources(context_docs),
                "retrieved_chunks": context_docs,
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
        print("HELP - AVAILABLE COMMANDS")
        print("=" * 60)
        print("📝 Query Commands:")
        print("  Just type your question to get an answer")
        print("  Example: 'What is retrieval-augmented generation?'")
        print("\n⚙️ System Commands:")
        print("  debug <question>  - Show retrieved documents")
        print("  sources <question> - Show sources without answer")
        print("  verbose          - Toggle detailed output")
        print("  help             - Show this help message")
        print("  quit/exit        - Exit the program")
        print("\nℹ️  Information:")
        print(f"  Model: {config.LLM_MODEL}")
        print(f"  Retrieval: Top {config.RETRIEVER_K} chunks")
        print(f"  Min similarity: {config.SIMILARITY_THRESHOLD}")
        print("=" * 60)

def main():
    """Main interactive loop"""
    # Parse command line arguments
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    
    # Initialize assistant
    assistant = IntelligentResearchAssistant(verbose=verbose)
    
    # Command history
    history = []
    
    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = input("\n🤔 Your question (or 'help'): ").strip()
            
            if not user_input:
                continue
            
            # Check for commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Happy researching!")
                break
            
            elif user_input.lower() == 'help':
                assistant.show_help()
                continue
            
            elif user_input.lower() == 'verbose':
                assistant.verbose = not assistant.verbose
                # Reinitialize with new verbose setting
                assistant.callback_handler = StdOutCallbackHandler() if assistant.verbose else None
                assistant._initialize_modern_qa_chain()
                print(f"Verbose mode: {'ON' if assistant.verbose else 'OFF'}")
                continue
            
            elif user_input.lower().startswith('debug '):
                question = user_input[6:].strip()
                if question:
                    assistant.debug_retrieval(question)
                else:
                    print("Please provide a question after 'debug'")
                continue
            
            elif user_input.lower().startswith('sources '):
                question = user_input[8:].strip()
                if question:
                    response = assistant.query(question)
                    if response["sources"]:
                        print(f"\n📚 Sources for: '{question}'")
                        for i, source in enumerate(response["sources"]):
                            print(f"\nSource {i+1}:")
                            print(f"  From: {source['source']}")
                            print(f"  Page: {source['page']}")
                            print(f"  Content: {source['content_preview']}")
                    else:
                        print("No sources found")
                else:
                    print("Please provide a question after 'sources'")
                continue
            
            # Normal query
            response = assistant.query(user_input)
            
            # Display answer
            print(f"\n💡 Answer: {response['answer']}")
            
            # Ask if user wants to see sources
            if response["sources"]:
                show_sources = input("\n📚 Show sources? (y/n): ").lower()
                if show_sources == 'y':
                    print("\nSources used:")
                    for i, source in enumerate(response["sources"]):
                        print(f"\n{i+1}. {source['source']} [Page {source['page']}]")
                        print(f"   {source['content_preview']}")
            
            # Add to history
            history.append({
                "query": user_input,
                "timestamp": datetime.now().isoformat()
            })
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue
    
    # Save history if needed
    if history:
        print(f"\n📊 Session summary: {len(history)} queries processed")

if __name__ == "__main__":
    main()