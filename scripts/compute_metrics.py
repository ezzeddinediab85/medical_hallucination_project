from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
EVAL_PATH = RESULTS_DIR / "evaluation_sheet.csv"


def load_eval(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    return pd.read_csv(path)


def percentage(count, total):
    return round((count / total) * 100, 2) if total > 0 else 0.0


def main():
    df = load_eval(EVAL_PATH)
    total = len(df)

    baseline_correct = (df["baseline_label"] == "correct").sum()
    baseline_partial = (df["baseline_label"] == "partially_correct").sum()
    baseline_hallucinated = (df["baseline_label"] == "hallucinated").sum()

    rag_correct = (df["rag_label"] == "correct").sum()
    rag_partial = (df["rag_label"] == "partially_correct").sum()
    rag_hallucinated = (df["rag_label"] == "hallucinated").sum()
    rag_abstained_correctly = (df["rag_label"] == "abstained_correctly").sum()
    rag_abstained_incorrectly = (df["rag_label"] == "abstained_incorrectly").sum()

    citation_valid = (df["citation_validity"] == "valid").sum()
    citation_partial = (df["citation_validity"] == "partially_valid").sum()
    citation_invalid = (df["citation_validity"] == "invalid").sum()
    citation_none = (df["citation_validity"] == "no_citation").sum()

    print("=== BASELINE METRICS ===")
    print(f"Correct: {baseline_correct}/{total} ({percentage(baseline_correct, total)}%)")
    print(f"Partially correct: {baseline_partial}/{total} ({percentage(baseline_partial, total)}%)")
    print(f"Hallucinated: {baseline_hallucinated}/{total} ({percentage(baseline_hallucinated, total)}%)")

    print("\n=== RAG METRICS ===")
    print(f"Correct: {rag_correct}/{total} ({percentage(rag_correct, total)}%)")
    print(f"Partially correct: {rag_partial}/{total} ({percentage(rag_partial, total)}%)")
    print(f"Hallucinated: {rag_hallucinated}/{total} ({percentage(rag_hallucinated, total)}%)")
    print(f"Abstained correctly: {rag_abstained_correctly}/{total} ({percentage(rag_abstained_correctly, total)}%)")
    print(f"Abstained incorrectly: {rag_abstained_incorrectly}/{total} ({percentage(rag_abstained_incorrectly, total)}%)")

    print("\n=== CITATION METRICS ===")
    print(f"Valid citations: {citation_valid}/{total} ({percentage(citation_valid, total)}%)")
    print(f"Partially valid citations: {citation_partial}/{total} ({percentage(citation_partial, total)}%)")
    print(f"Invalid citations: {citation_invalid}/{total} ({percentage(citation_invalid, total)}%)")
    print(f"No citation: {citation_none}/{total} ({percentage(citation_none, total)}%)")


if __name__ == "__main__":
    main()