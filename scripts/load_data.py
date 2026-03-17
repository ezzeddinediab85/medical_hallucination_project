from pathlib import Path
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "dataset_medical_qa_50_fr.csv"
CORPUS_DIR = DATA_DIR / "medical_corpus"
METADATA_PATH = CORPUS_DIR / "corpus_metadata.csv"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        print(f"Warning: Dataset file not found: {dataset_path}")
        return pd.DataFrame()
    df = pd.read_csv(dataset_path)
    return df


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        print(f"Warning: Metadata file not found: {metadata_path}")
        return pd.DataFrame()
    df = pd.read_csv(metadata_path)
    return df


def load_corpus_documents(corpus_dir: Path) -> dict:
    if not corpus_dir.exists():
        print(f"Warning: Corpus directory not found: {corpus_dir}")
        return {}
    
    documents = {}
    txt_files = list(corpus_dir.glob("*.txt"))
    
    for file_path in txt_files:
        try:
            content = file_path.read_text(encoding="utf-8")
            documents[file_path.name] = content
        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")
    
    return documents


def main():
    print("=== Loading dataset ===")
    dataset_df = load_dataset(DATASET_PATH)
    print(f"Dataset loaded successfully: {len(dataset_df)} rows")
    print(dataset_df.head(3))
    print()

    print("=== Loading corpus metadata ===")
    metadata_df = load_metadata(METADATA_PATH)
    print(f"Metadata loaded successfully: {len(metadata_df)} rows")
    print(metadata_df.head(3))
    print()

    print("=== Loading corpus documents ===")
    corpus_docs = load_corpus_documents(CORPUS_DIR)
    print(f"Documents loaded successfully: {len(corpus_docs)} text files")
    print()

    if corpus_docs:
        first_doc_name = list(corpus_docs.keys())[0]
        print("=== Example document preview ===")
        print(f"Document name: {first_doc_name}")
        print(corpus_docs[first_doc_name][:500])
        print()

    print("=== Sanity checks ===")
    print(f"Dataset columns: {list(dataset_df.columns)}")
    print(f"Metadata columns: {list(metadata_df.columns)}")
    print("Step 4 completed successfully.")


if __name__ == "__main__":
    main()