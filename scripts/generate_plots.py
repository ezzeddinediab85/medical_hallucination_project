from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
EVAL_FILE = RESULTS_DIR / "evaluation_sheet.csv"
FIG_DIR = BASE_DIR / "figures"

FIG_DIR.mkdir(exist_ok=True)


df = pd.read_csv(EVAL_FILE)

total = len(df)

baseline_counts = df["baseline_label"].value_counts()
rag_counts = df["rag_label"].value_counts()
citation_counts = df["citation_validity"].value_counts()


def save_bar_chart(data, title, filename):
    labels = data.index.tolist()
    values = data.values.tolist()

    plt.figure(figsize=(7,5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel("Number of Questions")
    plt.xlabel("Category")

    for i, v in enumerate(values):
        plt.text(i, v + 0.2, str(v), ha="center")

    plt.tight_layout()
    plt.savefig(FIG_DIR / filename)
    plt.close()


def save_pie_chart(data, title, filename):
    labels = data.index.tolist()
    values = data.values.tolist()

    plt.figure(figsize=(6,6))
    plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename)
    plt.close()


save_bar_chart(baseline_counts, "Baseline Answer Quality", "baseline_bar.png")
save_bar_chart(rag_counts, "RAG Answer Quality", "rag_bar.png")
save_bar_chart(citation_counts, "Citation Validity", "citation_bar.png")

save_pie_chart(baseline_counts, "Baseline Distribution", "baseline_pie.png")
save_pie_chart(rag_counts, "RAG Distribution", "rag_pie.png")

comparison = pd.DataFrame({
    "Baseline Correct": [(df["baseline_label"] == "correct").sum()],
    "RAG Correct": [(df["rag_label"] == "correct").sum()]
})

plt.figure(figsize=(6,5))
plt.bar(["Baseline","RAG"], comparison.values[0])
plt.title("Correct Answers Comparison")
plt.ylabel("Number of Correct Answers")

for i, v in enumerate(comparison.values[0]):
    plt.text(i, v + 0.2, str(v), ha="center")

plt.tight_layout()
plt.savefig(FIG_DIR / "correct_comparison.png")
plt.close()

print("Figures saved in /figures folder")