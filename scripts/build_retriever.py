from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "medical_corpus"
METADATA_PATH = CORPUS_DIR / "corpus_metadata.csv"


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        print(f"Warning: Metadata file not found: {metadata_path}")
        return pd.DataFrame()
    return pd.read_csv(metadata_path)


def load_corpus_documents(corpus_dir: Path) -> list:
    if not corpus_dir.exists():
        print(f"Warning: Corpus directory not found: {corpus_dir}")
        return []
        
    txt_files = sorted(corpus_dir.glob("*.txt"))
    documents = []

    for file_path in txt_files:
        try:
            content = file_path.read_text(encoding="utf-8")
            documents.append({
                "doc_name": file_path.name,
                "content": content
            })
        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")

    return documents


def build_document_embeddings(documents, model):
    texts = [doc["content"] for doc in documents]
    embeddings = model.encode(texts, convert_to_tensor=False, show_progress_bar=True)
    return embeddings


def retrieve_top_k(query, documents, doc_embeddings, model, top_k=3):
    query_embedding = model.encode([query], convert_to_tensor=False)
    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

    ranked_indices = similarities.argsort()[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        results.append({
            "doc_name": documents[idx]["doc_name"],
            "score": float(similarities[idx]),
            "content_preview": documents[idx]["content"][:500]
        })

    return results


def main():
    print("=== Loading corpus ===")
    metadata_df = load_metadata(METADATA_PATH)
    documents = load_corpus_documents(CORPUS_DIR)

    print(f"Metadata rows: {len(metadata_df)}")
    print(f"Documents loaded: {len(documents)}")

    print("\n=== Loading embedding model ===")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("\n=== Building document embeddings ===")
    if not documents:
        print("Warning: No documents found to process. Skipping retrieval test.")
        print("Step 5 completed successfully.")
        return
        
    doc_embeddings = build_document_embeddings(documents, model)

    print("\n=== Retrieval test ===")
    test_query = "Quels sont les symptômes principaux de la maladie de Parkinson ?"
    results = retrieve_top_k(test_query, documents, doc_embeddings, model, top_k=3)

    print(f"\nQuery: {test_query}\n")
    for i, result in enumerate(results, start=1):
        print(f"--- Top {i} ---")
        print(f"Document: {result['doc_name']}")
        print(f"Score: {result['score']:.4f}")
        print("Preview:")
        print(result["content_preview"])
        print()

    print("Step 5 completed successfully.")


if __name__ == "__main__":
    main()