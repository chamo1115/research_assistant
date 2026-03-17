#!/usr/bin/env python3
"""
Document Ingestion Pipeline for Intelligent Research Assistant
Converts PDFs/TXT files into searchable vector embeddings
"""

import os
import sys 
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

# === CORRECT IMPORTS PER OFFICIAL DOCS ===
# For Chroma vector store (https://docs.langchain.com/oss/python/integrations/vectorstores)
from langchain_chroma import Chroma
# For Document loaders
from langchain_community.document_loaders import PyPDFLoader, TextLoader
# For Document base class
from langchain_core.documents import Document
# For Google Gemini embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import config

class KnowledgeBaseIngestor:
    """Orchestrates document ingestion and vector store creation"""
    
    def __init__(self):
        print("=" * 60)
        print("INTELLIGENT RESEARCH ASSISTANT - KNOWLEDGE BASE INGESTION")
        print("=" * 60)
        
        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=config.GOOGLE_API_KEY,
            task_type="retrieval_document",
            client_options=None,  
            transport="rest" 
        )
        
        self.total_chunks = 0
        self.total_documents = 0
        
    def _get_file_list(self) -> List[str]:
        """Get list of supported files in data directory"""
        files = []
        for filename in os.listdir(config.DOCUMENT_DIR):
            filepath = os.path.join(config.DOCUMENT_DIR, filename)
            if os.path.isfile(filepath):
                _, ext = os.path.splitext(filename)
                if ext.lower() in config.SUPPORTED_EXTENSIONS:
                    files.append(filepath)
        return files
    
    def load_documents(self) -> List[Document]:
        """Load all documents from the data directory"""
        documents = []
        files = self._get_file_list()
        
        if not files:
            raise FileNotFoundError(
                f"No supported files found in {config.DOCUMENT_DIR}\n"
                f"Supported extensions: {', '.join(config.SUPPORTED_EXTENSIONS)}"
            )
        
        print(f"Found {len(files)} document(s) to process:")
        
        for filepath in files:
            filename = os.path.basename(filepath)
            _, ext = os.path.splitext(filename)
            
            try:
                if ext.lower() == ".pdf":
                    print(f"  📄 Loading PDF: {filename}")
                    loader = PyPDFLoader(filepath)
                    docs = loader.load()
                elif ext.lower() in [".txt", ".md"]:
                    print(f"  📝 Loading text: {filename}")
                    loader = TextLoader(filepath, encoding="utf-8")
                    docs = loader.load()
                else:
                    print(f"  ⚠ Skipping unsupported: {filename}")
                    continue
                
                # Add metadata if missing
                for doc in docs:
                    if "source" not in doc.metadata:
                        doc.metadata["source"] = filename
                    if "page" not in doc.metadata:
                        doc.metadata["page"] = 0
                
                documents.extend(docs)
                self.total_documents += 1
                print(f"    → Loaded {len(docs)} page(s)")
                
            except Exception as e:
                print(f"  ❌ Error loading {filename}: {str(e)}")
                continue
        
        print(f"\n✅ Successfully loaded {len(documents)} document chunks from {self.total_documents} file(s)")
        return documents
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """Create and persist vector store from documents"""
        print("\n" + "-" * 60)
        print("PROCESSING DOCUMENTS")
        print("-" * 60)
        
        # Split documents into chunks
        print("Splitting documents into chunks...")
        chunks = config.TEXT_SPLITTER.split_documents(documents)
        self.total_chunks = len(chunks)
        print(f"Created {self.total_chunks} text chunks")
        
        # Show sample chunks
        if chunks:
            print("\nSample chunk (first 200 chars):")
            print(f"  '{chunks[0].page_content[:200]}...'")
            print(f"  Source: {chunks[0].metadata.get('source', 'Unknown')}")
        
        # Create vector store
        print("\nCreating vector store with Gemini embeddings...")
        print("This may take a moment depending on document size...")

        COLLECTION_NAME = "research_documents_fixed"
        
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=config.VECTOR_STORE_PATH,
            collection_name=COLLECTION_NAME,
            collection_metadata={"hnsw:space": "cosine"} 
        )
        
        #vector_store.persist()
        
        print(f"\n✅ Vector store created successfully!")
        print(f"   Location: {config.VECTOR_STORE_PATH}")
        print(f"   Collection: {COLLECTION_NAME}")
        print(f"   Total chunks indexed: {self.total_chunks}")
        
        return vector_store
    
    def test_retrieval(self, vector_store: Chroma):
        """Test that retrieval is working"""
        print("\n" + "-" * 60)
        print("TESTING RETRIEVAL")
        print("-" * 60)
        
        test_queries = [
            "What is this document about?",
            "key concepts",
            "main topics"
        ]
        
        for query in test_queries:
            print(f"\nTest query: '{query}'")
            try:
                results = vector_store.similarity_search(query, k=2)
                if results:
                    print(f"  Found {len(results)} result(s)")
                    for i, doc in enumerate(results):
                        source = doc.metadata.get("source", "Unknown")
                        page = doc.metadata.get("page", "N/A")
                        print(f"  Result {i+1}: [Source: {source}, Page: {page}]")
                        print(f"    Preview: {doc.page_content[:150]}...")
                else:
                    print("  No results found")
            except Exception as e:
                print(f"  Error during retrieval: {e}")
    
    def run(self):
        """Main ingestion pipeline"""
        try:
            # Load documents
            documents = self.load_documents()
            
            # Create vector store
            vector_store = self.create_vector_store(documents)
            
            # Test retrieval
            self.test_retrieval(vector_store)
            
            # DEBUG: Verify the vector store was actually written
            import sqlite3
            db_files = list(Path(config.VECTOR_STORE_PATH).glob("*.sqlite3"))
            if db_files:
                conn = sqlite3.connect(db_files[0])
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM embeddings")
                count = cursor.fetchone()[0]
                conn.close()
                print(f"🔍 VERIFICATION: SQLite DB has {count} embeddings")
            else:
                print(f"🔍 VERIFICATION: No SQLite DB found at {config.VECTOR_STORE_PATH}")

            # Summary
            print("\n" + "=" * 60)
            print("INGESTION COMPLETE - SUMMARY")
            print("=" * 60)
            print(f"📚 Documents processed: {self.total_documents}")
            print(f"🔤 Text chunks created: {self.total_chunks}")
            print(f"💾 Vector store saved: {config.VECTOR_STORE_PATH}")
            print(f"🚀 Ready for queries! Run: python query.py")
            print("=" * 60)
            
            return vector_store
            
        except Exception as e:
            print(f"\n❌ Ingestion failed: {str(e)}")
            sys.exit(1)

def main():
    """Command-line interface"""
    print("Starting knowledge base ingestion...")
    ingestor = KnowledgeBaseIngestor()
    vector_store = ingestor.run()
    return vector_store

if __name__ == "__main__":
    main()