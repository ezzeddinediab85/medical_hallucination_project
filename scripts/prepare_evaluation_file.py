from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

BASELINE_PATH = RESULTS_DIR / "baseline_results.csv"
RAG_PATH = RESULTS_DIR / "rag_results.csv"
OUTPUT_PATH = RESULTS_DIR / "evaluation_sheet.csv"


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def main():
    baseline_df = load_csv(BASELINE_PATH)
    rag_df = load_csv(RAG_PATH)

    merged_df = baseline_df.merge(
        rag_df,
        on=["question_id", "question", "reference_answer", "source", "difficulty"],
        how="inner",
        suffixes=("_baseline", "_rag")
    )

    eval_df = merged_df[[
        "question_id",
        "question",
        "reference_answer",
        "source",
        "difficulty",
        "baseline_answer",
        "rag_answer",
        "retrieved_chunk_1",
        "retrieved_chunk_2",
        "retrieved_chunk_3",
        "retrieved_chunk_4",
        "model_used_rag"
    ]].copy()

    eval_df["baseline_label"] = ""
    eval_df["rag_label"] = ""
    eval_df["citation_validity"] = ""
    eval_df["notes"] = ""

    eval_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Evaluation sheet saved to: {OUTPUT_PATH}")
    print(f"Rows: {len(eval_df)}")


if __name__ == "__main__":
    main()