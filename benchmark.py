"""Evaluate emotion classifiers with the official DAIR.AI train and test splits."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
EMOTIONS = ("sadness", "joy", "love", "anger", "fear", "surprise")
DATASET = "dair-ai/emotion"
DESCRIPTIONS = [
    "A message expressing sadness, unhappiness, or grief",
    "A message expressing happiness, excitement, or pleasure",
    "A message expressing affection, love, or caring for someone",
    "A message expressing anger, frustration, or irritation",
    "A message expressing fear, worry, or anxiety",
    "A message expressing surprise, shock, or something unexpected",
]


def parse_label(value):
    key = str(value).strip().lower()
    if key in EMOTIONS:
        return EMOTIONS.index(key)
    try:
        label = int(key)
    except ValueError:
        raise ValueError(f"Unknown label: {value!r}") from None
    if not 0 <= label < len(EMOTIONS):
        raise ValueError(f"Unknown label: {value!r}")
    return label


def validate_rows(rows):
    texts, labels = [], []
    for row in rows:
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Input contains a missing or empty text value.")
        texts.append(row["text"])
        labels.append(parse_label(row["label"]))
    if not texts:
        raise ValueError("Dataset split is empty.")
    return texts, np.asarray(labels, dtype=int)


def load_splits(local_dir=None):
    if local_dir is not None:
        splits = {}
        for name in ("train", "test"):
            with (Path(local_dir) / f"{name}.csv").open(encoding="utf-8", newline="") as file:
                splits[name] = validate_rows(csv.DictReader(file))
        return splits
    from datasets import load_dataset
    data = load_dataset(DATASET, "split")
    if tuple(data["train"].features["label"].names) != EMOTIONS:
        raise ValueError("Unexpected source label order.")
    return {name: validate_rows(data[name]) for name in ("train", "test")}


def train_baselines(train_x, train_y, test_x):
    # New lightweight comparison, independent of original notebook results.
    for name, weight in (("tfidf_logistic", None), ("tfidf_balanced", "balanced")):
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=60000),
            LogisticRegression(max_iter=1000, random_state=42, class_weight=weight),
        )
        model.fit(train_x, train_y)
        yield name, model.predict(test_x), None


def embedding_runs(train_x, train_y, test_x, device):
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
    train_v = embedder.encode(train_x, batch_size=32, show_progress_bar=True)
    test_v = embedder.encode(test_x, batch_size=32, show_progress_bar=True)
    for name, weight in (("embedding_logistic", None), ("embedding_balanced", "balanced")):
        model = LogisticRegression(random_state=42, max_iter=1000, class_weight=weight)
        model.fit(train_v, train_y)
        yield name, model.predict(test_v), None
    desc = embedder.encode(DESCRIPTIONS)
    yield "description_similarity", np.argmax(cosine_similarity(test_v, desc), axis=1), None
    centroids = np.array([train_v[train_y == i].mean(axis=0) for i in range(len(EMOTIONS))])
    yield "class_centroid", np.argmax(cosine_similarity(test_v, centroids), axis=1), None


def task_specific_run(test_x, device):
    from transformers import pipeline
    clf = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base",
                   device=0 if device == "cuda" else -1)
    # Match the mapping used in the coursework; the checkpoint has no love class.
    label_map = {"neutral": "joy", "disgust": "anger"}
    results = clf(test_x, batch_size=16, truncation=True)
    predictions = [parse_label(label_map.get(r["label"].lower(), r["label"].lower())) for r in results]
    return "task_specific", np.array(predictions), None


def flan_run(test_x, model_id, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device).eval()
    predictions, outside = [], 0
    instruction = "Classify the following sentence as sadness, joy, love, anger, fear, or surprise. Respond with one word: "
    for start in range(0, len(test_x), 16):
        prompts = [instruction + text for text in test_x[start:start + 16]]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=5)
        for raw in tokenizer.batch_decode(outputs, skip_special_tokens=True):
            answer = raw.strip().lower()
            if answer not in EMOTIONS:
                outside += 1
                answer = "joy"
            predictions.append(parse_label(answer))
    return model_id.rsplit("/", 1)[-1].replace("-", "_"), np.array(predictions), outside


def save_metrics(name, actual, predicted, outside, output):
    import matplotlib.pyplot as plt
    ids = list(range(len(EMOTIONS)))
    report = classification_report(actual, predicted, labels=ids, target_names=EMOTIONS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=ids, normalize="true")
    with (output / f"{name}_report.json").open("w") as f:
        json.dump(report, f, indent=2)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=EMOTIONS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=".2f")
    ax.set_title(name.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(output / f"{name}_confusion.png", dpi=160)
    plt.close(fig)
    return {"method": name, "accuracy": float(np.mean(actual == predicted)),
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"], "out_of_label": outside}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, help="Optional folder with train.csv and test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--suite", choices=("baseline", "embeddings", "all"), default="baseline")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True, exist_ok=True)
    print("Loading train and test splits...", flush=True)
    splits = load_splits(args.local_dir)
    train_x, train_y = splits["train"]
    test_x, test_y = splits["test"]
    if set(train_y) != set(range(len(EMOTIONS))):
        raise ValueError("Training data must contain all six emotion labels.")
    print(f"Training: {len(train_x):,}; test: {len(test_x):,}", flush=True)
    counts = np.bincount(train_y, minlength=len(EMOTIONS))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(EMOTIONS, counts, color="#345f87")
    ax.set(ylabel="Training examples", title="Training class distribution")
    fig.tight_layout()
    fig.savefig(args.output / "class_distribution.png", dpi=160)
    plt.close(fig)
    metrics = []

    def record(run):
        name, prediction, outside = run
        row = save_metrics(name, test_y, prediction, outside, args.output)
        metrics.append(row)
        print(f"{name}: macro F1={row['macro_f1']:.3f}; weighted F1={row['weighted_f1']:.3f}", flush=True)
        # Write after each approach so completed outputs survive optional model failures.
        with (args.output / "benchmark_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(metrics)

    for run in train_baselines(train_x, train_y, test_x):
        record(run)
    if args.suite != "baseline":
        import torch
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; select CPU.")
        for run in embedding_runs(train_x, train_y, test_x, device):
            record(run)
        if args.suite == "all":
            record(task_specific_run(test_x, device))
            for model_id in ("google/flan-t5-small", "google/flan-t5-large"):
                record(flan_run(test_x, model_id, device))

    fig, ax = plt.subplots(figsize=(9, max(3, len(metrics) * .65)))
    positions = np.arange(len(metrics))
    ax.barh(positions - .18, [r["macro_f1"] for r in metrics], height=.32, label="Macro F1", color="#76334c")
    ax.barh(positions + .18, [r["weighted_f1"] for r in metrics], height=.32, label="Weighted F1", color="#345f87")
    ax.set_yticks(positions, [r["method"] for r in metrics])
    ax.invert_yaxis()
    ax.set(xlabel="F1 score", xlim=(0, 1), title="Local benchmark results")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "benchmark_comparison.png", dpi=160)
    plt.close(fig)
    (args.output / "run_summary.json").write_text(json.dumps({
        "source": str(args.local_dir) if args.local_dir else DATASET,
        "train_size": len(train_x), "test_size": len(test_x), "suite": args.suite,
        "labels": list(EMOTIONS), "methods": [r["method"] for r in metrics]}, indent=2) + "\n")
    print(f"Complete. Outputs saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
