#!/usr/bin/env python3
"""
One-time setup script for Intelligent Research Assistant
Creates directory structure and verifies installation
"""

import os
import sys
from pathlib import Path

def create_directory_structure():
    """Create the required directory structure"""
    print("📁 Creating directory structure...")
    
    directories = [
        "data",
        "vector_store",
        "evaluation",
        "evaluation/test_sets",
        "evaluation/results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ Created: {directory}/")
    
    # Create sample files
    sample_docs = [
        ("data/sample_ai_engineering.txt", 
         "Retrieval-Augmented Generation (RAG) combines information retrieval with language models. "
         "It allows LLMs to access external knowledge sources without retraining."),
        ("data/README.md",
         "# Research Documents\n\nAdd your PDFs and text files here.\n"
         "Supported formats: .pdf, .txt, .md")
    ]
    
    for filepath, content in sample_docs:
        if not os.path.exists(filepath):
            with open(filepath, "w") as f:
                f.write(content)
            print(f"  ✓ Created sample: {filepath}")

def check_installation():
    """Verify all required packages are installed"""
    print("\n🔧 Checking package installation...")
    
    required_packages = [
        "langchain",
        "langchain-google-genai", 
        "chromadb",
        "google-generativeai",
        "pypdf",
        "python-dotenv",
        "pandas"
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - MISSING")
            missing.append(package)
    
    return missing

def check_api_key():
    """Check if API key is set"""
    print("\n🔑 Checking API key...")
    
    env_file = ".env"
    if os.path.exists(env_file):
        with open(env_file, "r") as f:
            content = f.read()
            if "GOOGLE_API_KEY=" in content:
                print("  ✓ API key found in .env")
                return True
            else:
                print("  ⚠ .env exists but no GOOGLE_API_KEY found")
    else:
        print("  ⚠ .env file not found")
    
    print("\n  To set up your API key:")
    print("  1. Get a key from: https://makersuite.google.com/app/apikey")
    print(f"  2. Create a file named '.env' in {os.getcwd()}")
    print("  3. Add: GOOGLE_API_KEY=your_key_here")
    return False

def main():
    """Main setup function"""
    print("=" * 60)
    print("INTELLIGENT RESEARCH ASSISTANT - SETUP")
    print("=" * 60)
    
    # Create directories
    create_directory_structure()
    
    # Check installation
    #missing = check_installation()
    #if missing:
    #    print(f"\n❌ Missing packages: {', '.join(missing)}")
    #    print("Install with: pip install " + " ".join(missing))
    #    return False
    
    # Check API key
    has_api_key = check_api_key()
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETE")
    print("=" * 60)
    
    if has_api_key:
        print("\n🚀 You're ready to go! Next steps:")
        print("1. Add PDFs to the 'data/' folder")
        print("2. Run: python ingest.py")
        print("3. Then run: python query.py")
    else:
        print("\n⚠ Please set up your API key first (see instructions above)")
    
    print("=" * 60)
    return has_api_key

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)