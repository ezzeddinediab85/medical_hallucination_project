from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "medical_corpus"
METADATA_PATH = CORPUS_DIR / "corpus_metadata.csv"


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    return pd.read_csv(metadata_path)


def load_corpus_documents(corpus_dir: Path) -> list:
    txt_files = sorted(corpus_dir.glob("*.txt"))
    documents = []

    for file_path in txt_files:
        if file_path.name == "README.txt":
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
            documents.append({
                "doc_name": file_path.name,
                "content": content
            })
        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")

    return documents


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list:
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap

    return chunks


def build_chunks(documents: list) -> list:
    all_chunks = []

    for doc in documents:
        chunks = chunk_text(doc["content"], chunk_size=120, overlap=30)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{doc['doc_name']}_chunk_{i+1}",
                "doc_name": doc["doc_name"],
                "content": chunk
            })

    return all_chunks


def build_chunk_embeddings(chunks: list, model):
    texts = [chunk["content"] for chunk in chunks]
    embeddings = model.encode(texts, convert_to_tensor=False, show_progress_bar=True)
    return embeddings


def retrieve_top_k_chunks(query: str, chunks: list, chunk_embeddings, model, top_k: int = 5):
    query_embedding = model.encode([query], convert_to_tensor=False)
    similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]
    ranked_indices = similarities.argsort()[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "doc_name": chunks[idx]["doc_name"],
            "score": float(similarities[idx]),
            "content": chunks[idx]["content"]
        })

    return results


def main():
    print("=== Loading corpus ===")
    metadata_df = load_metadata(METADATA_PATH)
    documents = load_corpus_documents(CORPUS_DIR)

    print(f"Metadata rows: {len(metadata_df)}")
    print(f"Documents loaded: {len(documents)}")

    print("\n=== Building chunks ===")
    chunks = build_chunks(documents)
    print(f"Total chunks created: {len(chunks)}")

    print("\n=== Loading embedding model ===")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("\n=== Building chunk embeddings ===")
    chunk_embeddings = build_chunk_embeddings(chunks, model)

    test_query = "Quels sont les symptômes principaux de la maladie de Parkinson ?"
    print(f"\n=== Retrieval test ===")
    print(f"Query: {test_query}\n")

    results = retrieve_top_k_chunks(test_query, chunks, chunk_embeddings, model, top_k=5)

    for i, result in enumerate(results, start=1):
        print(f"--- Top {i} ---")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Document: {result['doc_name']}")
        print(f"Score: {result['score']:.4f}")
        print("Content:")
        print(result["content"])
        print()

    print("Step 6 completed successfully.")


if __name__ == "__main__":
    main()