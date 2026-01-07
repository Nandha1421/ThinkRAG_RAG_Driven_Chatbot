from dotenv import load_dotenv
import os
import sys

# Lightweight RAG with Groq (works on Windows)
# Requires: pypdf, numpy, langchain_groq, python-dotenv
try:
    from pypdf import PdfReader
    import numpy as np
    from langchain_groq import ChatGroq
except ModuleNotFoundError as e:
    print(f"Missing required package: {e.name}")
    print("Install with:\n  pip install --upgrade langchain-groq pypdf numpy python-dotenv")
    sys.exit(1)

load_dotenv()

GROQ_API_KEY = os.getenv("GEOQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GEOQ_API_KEY not found in .env")

client = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=GROQ_API_KEY
)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 3


def load_pdf_pages(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found at {path}")
    reader = PdfReader(path)
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        try:
            text = p.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": i, "text": text})
    return pages


def split_text_to_chunks(text, page_num, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    L = len(text)
    if L == 0:
        return chunks
    while start < L:
        end = min(start + chunk_size, L)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({"page": page_num, "text": chunk_text})
        if end >= L:
            break
        start = end - overlap
        if start <= 0:
            start = end
    return chunks


def build_embeddings(chunks):
    """Simple embedding using text similarity with Groq API"""
    # For free tier, we'll use a simple keyword-based retrieval
    # Store text chunks as is - retrieval will use semantic matching via Groq
    return chunks


def retrieve(query, chunk_emb, chunks, k=TOP_K):
    """Retrieve chunks using Groq to find semantically similar content"""
    # Use Groq to score chunks based on relevance
    chunk_texts = [c["text"][:200] for c in chunks]  # Use first 200 chars for scoring
    
    # Create a prompt for Groq to rank chunks
    prompt = f"""Given this query: "{query}"
    
Rank these text chunks by relevance (most to least relevant):
"""
    for i, text in enumerate(chunk_texts):
        prompt += f"{i+1}. {text}\n"
    
    prompt += f"\nReturn only the top {k} chunk numbers (comma-separated) that are most relevant to the query."
    
    try:
        resp = client.invoke(prompt)
        # Parse response to get indices
        indices_str = resp.content.strip()
        indices = []
        try:
            # Extract numbers from response
            for num in indices_str.split(','):
                idx = int(num.strip()) - 1
                if 0 <= idx < len(chunks):
                    indices.append(idx)
        except:
            # Fallback: use first k chunks
            indices = list(range(min(k, len(chunks))))
        
        return [(chunks[i], 1.0) for i in indices[:k]]
    except Exception as e:
        print(f"Ranking error: {e}")
        # Fallback: return first k chunks
        return [(chunks[i], 1.0) for i in range(min(k, len(chunks)))]


def generate_answer(query, contexts):
    system = "You are a helpful assistant. Use the context to answer; if not present, say you don't know. Cite pages like [Page X]."
    context_text = "\n\n".join([f"[Page {c['page']}] {c['text']}" for c in contexts])
    prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer concisely, citing pages."
    try:
        resp = client.invoke(prompt)
        return resp.content.strip()
    except Exception as e:
        return f"Groq API error: {e}"


def main():
    pdf_path = "data/data.pdf"
    try:
        pages = load_pdf_pages(pdf_path)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    print(f"Loaded {len(pages)} pages")
    chunks = []
    for p in pages:
        chunks.extend(split_text_to_chunks(p["text"], p["page"]))

    if not chunks:
        print("No text extracted from PDF. Make sure it's not scanned images.")
        sys.exit(1)

    print(f"Created {len(chunks)} chunks")
    chunk_emb = build_embeddings(chunks)
    print("Ready! Chatbot is ready to answer queries.")

    while True:
        try:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            results = retrieve(query, chunk_emb, chunks, k=TOP_K)
            contexts = [r[0] for r in results]
            answer = generate_answer(query, contexts)
            print("\nAnswer:\n", answer)
            print("\nSources:")
            for c, score in results:
                print(f" - Page {c['page']}")
            print()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error processing query: {e}")
            continue


if __name__ == "__main__":
    main()
