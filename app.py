import os
import glob
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import google.generativeai as genai

load_dotenv()

DOCS_DIR = os.getenv("DOCS_DIR", "D:\\ADV-RAG\\DATA\\Annual_Report_Of_Microsoft.pdf")
STORAGE_PATH = os.getenv("STORAGE_PATH", "./chroma_persistent_storage")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_qa_collection")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_KEY:
    raise ValueError("GEMINI_API_KEY is missing in your .env file")

genai.configure(api_key=GEMINI_KEY)


def get_clean_models():
    """Return production-ready Gemini models (no preview, exp, tts, image)."""
    clean = []
    for m in genai.list_models():
        if "generateContent" in m.supported_generation_methods:
            if any(x in m.name for x in ["preview", "exp", "tts", "image"]):
                continue
            clean.append(m.name)
    return clean

def pick_model():
    """Pick the best Gemini model (from .env if valid, else fallback)."""
    env_model = os.getenv("GEN_MODEL")
    clean = get_clean_models()

    if env_model and env_model in clean:
        return env_model
    elif "models/gemini-flash-latest" in clean:
        return "models/gemini-flash-latest"
    elif "models/gemini-2.5-flash" in clean:
        return "models/gemini-2.5-flash"
    elif clean:
        return clean[0]
    else:
        raise ValueError(" No valid Gemini model found!")

gen_model_name = pick_model()


def normalize_text(text: str) -> str:
    """Clean whitespace and handle numeric-only cases."""
    if not text or not text.strip():
        return ""
    text = " ".join(text.split())
    if text.isnumeric():
        return f"This document contains only numeric data: {text}"
    return text


def split_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split text into chunks by paragraphs first, then by size."""
    if not text:
        return []

    paragraphs = text.split("\n")
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current += " " + para
        else:
            if current.strip():
                chunks.append(current.strip())
            current = current[-chunk_overlap:] + " " + para

    if current.strip():
        chunks.append(current.strip())

    return chunks


print("Loading embedding model...")
try:
    st_model = SentenceTransformer(MODEL_NAME)
except Exception as e:
    raise RuntimeError(f"Failed to load embedding model '{MODEL_NAME}': {e}")

print("Connecting to ChromaDB...")
try:
    chroma_client = chromadb.PersistentClient(path=STORAGE_PATH)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
except Exception as e:
    raise RuntimeError(f"Failed to initialize ChromaDB: {e}")



if os.path.isdir(DOCS_DIR):
    pdf_files = glob.glob(os.path.join(DOCS_DIR, "*.pdf"))
else:
    pdf_files = [DOCS_DIR] if DOCS_DIR.lower().endswith(".pdf") else []

if not pdf_files:
    print(f"No PDF files found in {DOCS_DIR}. Please add PDFs and rerun.")
else:
    print(f"Found {len(pdf_files)} PDFs in {DOCS_DIR}")

for pdf in pdf_files:
    print(f"Processing {pdf}")
    try:
        reader = PdfReader(pdf)
    except Exception as e:
        print(f"Could not open {pdf}: {e}")
        continue

    filename = os.path.basename(pdf)

    for page_idx, page in enumerate(reader.pages):
        try:
            raw = page.extract_text() or ""
        except Exception as e:
            print(f"Could not extract text from {filename} page {page_idx+1}: {e}")
            continue

        text = normalize_text(raw)
        if not text:
            continue

        page_chunks = split_text(text)
        if not page_chunks:
            continue

        docs, ids, metas = [], [], []
        for i, chunk in enumerate(page_chunks):
            doc_id = f"{filename}::p{page_idx+1}::c{i+1}"
            ids.append(doc_id)
            docs.append(chunk)
            metas.append({"source": filename, "page": page_idx+1, "chunk_index": i+1})

        for j in range(0, len(docs), BATCH_SIZE):
            batch_docs = docs[j:j+BATCH_SIZE]
            batch_ids = ids[j:j+BATCH_SIZE]
            batch_metas = metas[j:j+BATCH_SIZE]

            try:
                embeddings = st_model.encode(batch_docs, convert_to_numpy=True).tolist()
                collection.upsert(
                    ids=batch_ids,
                    documents=batch_docs,
                    embeddings=embeddings,
                    metadatas=batch_metas,
                )
            except Exception as e:
                print(f"Failed to embed/upsert batch in {filename} page {page_idx+1}: {e}")

print("Ingestion complete. PDFs are now indexed in Chroma.")



def query_documents(question, top_k=5):
    """Search similar chunks in Chroma."""
    if not question or not question.strip():
        print("Hey, Dude! You forgot why you are here. 🤔😂.")
        return []

    try:
        q_emb = st_model.encode(question, convert_to_numpy=True).tolist()
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        print(f"Query failed: {e}")
        return []

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    distances = res.get("distances", [[]])[0]

    return [
        {"text": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(docs, metas, distances)
        if d and m
    ]


def generate_response(question, contexts, model_name=gen_model_name):
    """Generate answer from Gemini given retrieved context."""
    if not contexts:
        return "I could not find any relevant information."

    ctx_text = "\n\n".join(
        [
            f"Source: {c['metadata'].get('source')} (p{c['metadata'].get('page')}, chunk{c['metadata'].get('chunk_index')})\n{c['text']}"
            for c in contexts[:3]
        ]
    )

    prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following retrieved context to answer the question. "
        "If the question is financial, clarify revenue, operating income, and net income if available. "
        "If you don't know, say you don't know. "
        "Keep the answer concise.\n\n"
        f"Context:\n{ctx_text}\n\nQuestion:\n{question}\n\nAnswer:"
    )

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)

        if hasattr(response, "candidates") and response.candidates:
            return response.candidates[0].content.parts[0].text.strip()
        elif hasattr(response, "text"):
            return response.text.strip()
        else:
            return "No response generated."
    except Exception as e:
        return f"Failed to generate response: {e}"




print("\nAsk me questions about your PDFs! (type 'exit' to quit)\n")
while True:
    q = input("Enter your question: ").strip()
    if q.lower() == "exit":
        print("Exiting.")
        break
    hits = query_documents(q, top_k=5)
    answer = generate_response(q, hits)

    print(f"\nQuestion: {q}")
    print("\nAnswer:")
    print(answer)

    print("\nTop sources:")
    for h in hits[:3]:
        print(h["metadata"])
