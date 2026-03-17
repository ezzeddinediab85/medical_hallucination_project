from pathlib import Path
import os
import time
import json
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
model_name = os.getenv("OPENROUTER_MODEL", "stepfun/step-3.5-flash:free")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATASET_PATH = DATA_DIR / "dataset_medical_qa_50_fr.csv"
OUTPUT_PATH = RESULTS_DIR / "baseline_results.csv"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    return pd.read_csv(dataset_path)


def generate_baseline_answer(question: str, model_name: str, max_retries: int = 5) -> str:
    retry_delay = 20  # Increased further
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": "Tu es un assistant IA. Réponds en français, de façon claire et concise."
            },
            {
                "role": "user",
                "content": f"Réponds à cette question médicale : {question}"
            }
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
    print(f"Model used: {model_name}")

    results = []

    for idx, row in df.iterrows():
        question_id = row["question_id"]
        question = row["question"]
        reference_answer = row["reference_answer"]
        source = row.get("source_name", row.get("source", "Unknown"))
        difficulty = row["difficulty"]

        print(f"Processing question {idx + 1}/{len(df)} - ID {question_id}")

        try:
            model_answer = generate_baseline_answer(question, model_name)

            results.append({
                "question_id": question_id,
                "question": question,
                "reference_answer": reference_answer,
                "source": source,
                "difficulty": difficulty,
                "baseline_answer": model_answer,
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
                "baseline_answer": f"ERROR: {str(e)}",
                "model_used": model_name
            })
            
        # Respect OpenRouter (Gemini is faster, 2s is safe)
        time.sleep(2.0)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\n=== Baseline run completed ===")
    print(f"Results saved to: {OUTPUT_PATH}")
    print(results_df.head(3))


if __name__ == "__main__":
    main()