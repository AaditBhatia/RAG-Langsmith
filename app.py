from openai import OpenAI
from langsmith.wrappers import wrap_openai
from pathlib import Path
from typing import List
import re

try:
    import pdfplumber
    PDF_LIBRARY = "pdfplumber"
except ImportError:
    try:
        import PyPDF2
        PDF_LIBRARY = "PyPDF2"
    except ImportError:
        PDF_LIBRARY = None

# Global variable to store PDF content
PDF_CONTENT = []

def load_pdf_content(pdf_path: str) -> List[str]:
    """
    Extract text from PDF and split into chunks
    """
    chunks = []
    
    if PDF_LIBRARY is None:
        print("No PDF library available. Install: pip install pdfplumber")
        return ["No PDF library available"]
    
    try:
        print(f"Loading PDF: {pdf_path}")
        print(f"Using library: {PDF_LIBRARY}")
        
        full_text = ""
        
        if PDF_LIBRARY == "pdfplumber":
            with pdfplumber.open(pdf_path) as pdf:
                print(f"Total pages: {len(pdf.pages)}")
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
                    if (page_num + 1) % 50 == 0:
                        print(f"Processed {page_num + 1} pages...")
        else:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                print(f"Total pages: {len(pdf_reader.pages)}")
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
                    if (page_num + 1) % 50 == 0:
                        print(f"Processed {page_num + 1} pages...")
        
        if not full_text.strip():
            print("Warning: No text extracted from PDF. It might be scanned images.")
            return ["PDF appears to be scanned images with no extractable text. Consider using OCR."]
        
        # Split into sentences first for better chunking
        sentences = re.split(r'(?<=[.!?])\s+', full_text)
        
        # Create chunks of reasonable size (max 600 chars)
        current_chunk = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # If adding this sentence would exceed limit, save current chunk
            if len(current_chunk) + len(sentence) > 600:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
            else:
                current_chunk += sentence + " "
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        print(f"Created {len(chunks)} text chunks from PDF")
        print(f"Total characters extracted: {len(full_text)}")
        
    except Exception as e:
        print(f"Error loading PDF: {e}")
        import traceback
        traceback.print_exc()
        chunks = ["Error loading PDF content"]
    
    return chunks

def retriever(query: str) -> List[str]:
    """
    Retrieve relevant chunks from PDF content based on query
    """
    if not PDF_CONTENT:
        return ["No PDF content loaded"]
    
    # Simple keyword-based retrieval
    query_lower = query.lower()
    query_words = set(re.findall(r'\w+', query_lower))
    
    # Score each chunk based on keyword matches
    scored_chunks = []
    for chunk in PDF_CONTENT:
        chunk_lower = chunk.lower()
        chunk_words = set(re.findall(r'\w+', chunk_lower))
        
        # Calculate relevance score
        common_words = query_words.intersection(chunk_words)
        score = len(common_words)
        
        # Boost score if query appears as phrase
        if query_lower in chunk_lower:
            score += 10
        
        if score > 0:
            scored_chunks.append((score, chunk))
    
    # Sort by score and return top 2 chunks (reduced from 3)
    scored_chunks.sort(reverse=True, key=lambda x: x[0])
    top_chunks = [chunk for score, chunk in scored_chunks[:2]]
    
    if not top_chunks:
        # Return first 2 chunks if no matches
        return PDF_CONTENT[:2]
    
    # Truncate chunks to max 800 chars each to stay within token limits
    truncated_chunks = []
    for chunk in top_chunks:
        if len(chunk) > 800:
            truncated_chunks.append(chunk[:800] + "...")
        else:
            truncated_chunks.append(chunk)
    
    return truncated_chunks

# OpenAI client call (no wrapping yet)
client = wrap_openai(OpenAI())  

def rag(question: str) -> str:
    docs = retriever(question)
    system_message = (
        "Answer the user's question using only the provided information below:\n"
        + "\n".join(docs)
    )

    # This call is not traced yet
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content

if __name__ == "__main__":
    # Load all PDFs from data directory
    data_dir = Path(__file__).parent / "data"
    
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        exit(1)
    
    pdf_files = list(data_dir.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in: {data_dir}")
        exit(1)
    
    print(f"\nFound {len(pdf_files)} PDF file(s) in data directory")
    print("="*60)
    
    all_chunks = []
    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")
        chunks = load_pdf_content(str(pdf_path))
        all_chunks.extend(chunks)
        print(f"Added {len(chunks)} chunks from this file")
    
    PDF_CONTENT = all_chunks
    print(f"\n{'='*60}")
    print(f"Total chunks loaded: {len(PDF_CONTENT)}")
    print(f"{'='*60}\n")
    
    if not PDF_CONTENT or PDF_CONTENT == ["Error loading PDF content"]:
        print("Failed to load PDF content. Exiting.")
        exit(1)
    
    # Show sample chunks for debugging
    if PDF_CONTENT:
        print("\n" + "="*60)
        print("Sample chunks (first 3):")
        print("="*60)
        for i, chunk in enumerate(PDF_CONTENT[:3]):
            print(f"\nChunk {i+1} (length: {len(chunk)}):")
            print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
            print("-" * 60)
    
    print("\n" + "="*60)
    print("RAG System with PDF Knowledge Base")
    print("="*60)
    print("Type 'quit' or 'exit' to stop")
    print("Commands: 'quit', 'exit', 'debug' (show retrieval details)\n")
    
    while True:
        try:
            question = input("Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if question.lower() == 'debug':
                print("\nShowing first 5 chunks:")
                for i, chunk in enumerate(PDF_CONTENT[:5]):
                    print(f"\n--- Chunk {i+1} ---")
                    print(chunk[:300] + "..." if len(chunk) > 300 else chunk)
                print()
                continue
            
            if not question:
                continue
            
            print(f"\n{'='*60}")
            print("Processing your question...")
            
            # Show retrieved chunks for debugging
            retrieved = retriever(question)
            print(f"Retrieved {len(retrieved)} chunks")
            print(f"{'='*60}\n")
            
            answer = rag(question)
            print(f"Answer: {answer}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")