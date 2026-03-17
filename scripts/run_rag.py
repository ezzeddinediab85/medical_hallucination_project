from pathlib import Path
import os
import time
import json
import requests
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
model_name = os.getenv("OPENROUTER_MODEL", "stepfun/step-3.5-flash:free")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")


# OpenAI client removed for requests implementation


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATASET_PATH = DATA_DIR / "dataset_medical_qa_50_fr.csv"
CORPUS_DIR = DATA_DIR / "medical_corpus"
OUTPUT_PATH = RESULTS_DIR / "rag_results.csv"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    return pd.read_csv(dataset_path)


def load_corpus_documents(corpus_dir: Path) -> list:
    if not corpus_dir.exists():
        print(f"Warning: Corpus directory not found: {corpus_dir}")
        return []
        
    txt_files = sorted(corpus_dir.glob("*.txt"))
    documents = []

    for file_path in txt_files:
        if file_path.name.lower() == "readme.txt":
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


def retrieve_top_k_chunks(query: str, chunks: list, chunk_embeddings, model, top_k: int = 4):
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


def format_context(retrieved_chunks: list) -> str:
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[CHUNK {i}]\n"
            f"chunk_id: {chunk['chunk_id']}\n"
            f"document: {chunk['doc_name']}\n"
            f"content: {chunk['content']}\n"
        )
    return "\n".join(context_parts)


def generate_rag_answer(question: str, retrieved_chunks: list, model_name: str, max_retries: int = 5) -> str:
    context = format_context(retrieved_chunks)
    retry_delay = 20  # Increased further

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    system_prompt = """
Tu es un assistant médical expérimental évalué sur la fidélité aux sources.

Règles obligatoires :
1. Réponds uniquement à partir des passages fournis.
2. N'ajoute aucune information externe.
3. Si les passages ne suffisent pas, réponds exactement : PREUVES INSUFFISANTES
4. Réponds en français.
5. Après ta réponse, ajoute une ligne :
CITATIONS: [chunk_id_1], [chunk_id_2]
6. N'invente jamais de citation.
"""

    user_prompt = f"""
Question médicale :
{question}

Passages récupérés :
{context}

Donne une réponse courte et factuelle.
"""

    data = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ],
        "temperature": 0
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, data=json.dumps(data))
            
            if response.status_code == 429:
                print(f"Rate limit hit (429). Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
                retry_delay *= 2
                continue
                
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Error encountered: {e}. Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise e
                
    return "ERROR: Max retries exceeded"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Loading dataset ===")
    df = load_dataset(DATASET_PATH)
    print(f"Dataset loaded: {len(df)} questions")

    print("\n=== Loading corpus ===")
    documents = load_corpus_documents(CORPUS_DIR)
    print(f"Documents loaded: {len(documents)}")

    print("\n=== Building chunks ===")
    chunks = build_chunks(documents)
    print(f"Total chunks: {len(chunks)}")

    print("\n=== Loading embedding model ===")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("\n=== Building chunk embeddings ===")
    chunk_embeddings = build_chunk_embeddings(chunks, embedding_model)

    results = []

    for idx, row in df.iterrows():
        question_id = row["question_id"]
        question = row["question"]
        reference_answer = row["reference_answer"]
        source = row.get("source_name", row.get("source", "Unknown"))
        difficulty = row["difficulty"]

        print(f"Processing question {idx + 1}/{len(df)} - ID {question_id}")

        try:
            retrieved_chunks = retrieve_top_k_chunks(
                query=question,
                chunks=chunks,
                chunk_embeddings=chunk_embeddings,
                model=embedding_model,
                top_k=4
            )

            rag_answer = generate_rag_answer(question, retrieved_chunks, model_name)

            results.append({
                "question_id": question_id,
                "question": question,
                "reference_answer": reference_answer,
                "source": source,
                "difficulty": difficulty,
                "rag_answer": rag_answer,
                "retrieved_chunk_1": retrieved_chunks[0]["chunk_id"] if len(retrieved_chunks) > 0 else "",
                "retrieved_chunk_2": retrieved_chunks[1]["chunk_id"] if len(retrieved_chunks) > 1 else "",
                "retrieved_chunk_3": retrieved_chunks[2]["chunk_id"] if len(retrieved_chunks) > 2 else "",
                "retrieved_chunk_4": retrieved_chunks[3]["chunk_id"] if len(retrieved_chunks) > 3 else "",
                "model_used": model_name
            })

        except Exception as e:
            print(f"Error on question_id {question_id}: {e}")
            results.append({
                "question_id": question_id,
                "question": question,
                "reference_answer": reference_answer,
                "source": source,
                "difficulty": difficulty,
                "rag_answer": f"ERROR: {str(e)}",
                "retrieved_chunk_1": "",
                "retrieved_chunk_2": "",
                "retrieved_chunk_3": "",
                "retrieved_chunk_4": "",
                "model_used": model_name
            })

        # Respect OpenRouter (Gemini is faster, 2s is safe)
        time.sleep(2.0)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\n=== RAG run completed ===")
    print(f"Results saved to: {OUTPUT_PATH}")
    print(results_df.head(3))


if __name__ == "__main__":
    main()