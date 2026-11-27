import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from sentiment import LABELS, SentimentNetwork, clean_review


DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_DIR = Path(__file__).resolve().parent / "model"
DATASETS = (
    DATA_DIR / "imdb_balanced_10k.csv",
    DATA_DIR / "imdb_top_500.csv",
    DATA_DIR / "generated" / "imdb_balanced_10k.csv",
)
LABEL_IDS = {"0": 0, "negative": 0, "neg": 0, "1": 1, "positive": 1, "pos": 1}
SEED = 42
HIDDEN_SIZE = 64
BATCH_SIZE = 128


def read_reviews(path):
    if not path.is_file():
        raise ValueError(f"Dataset not found: {path}. See data/README.md.")

    reviews = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().lower(): name for name in reader.fieldnames or []}
        text_column = next((columns[key] for key in ("review", "text", "sentence", "comment") if key in columns), None)
        label_column = next((columns[key] for key in ("sentiment", "label", "target", "polarity") if key in columns), None)
        if not text_column or not label_column:
            raise ValueError(f"Expected review and sentiment columns. Found: {reader.fieldnames}")

        for row in reader:
            review = clean_review(row[text_column] or "")
            label = (row[label_column] or "").strip().lower()
            if not review or label not in LABEL_IDS:
                raise ValueError(f"CSV line {reader.line_num}: expected a nonempty review and a binary label.")
            labels = reviews.setdefault(review.lower(), (review, set()))[1]
            labels.add(LABEL_IDS[label])

    texts, labels = [], []
    for review, label_ids in reviews.values():
        if len(label_ids) == 1:
            texts.append(review)
            labels.append(next(iter(label_ids)))

    if min(labels.count(0), labels.count(1)) < 5:
        raise ValueError("Training requires at least five distinct reviews per class.")
    return texts, labels


def save_results(output_dir, model, vectorizer, config, metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model.pt")
    with (output_dir / "vectorizer.pkl").open("wb") as output:
        pickle.dump(vectorizer, output, protocol=pickle.HIGHEST_PROTOCOL)
    for filename, values in (("config.json", config), ("metrics.json", metrics)):
        (output_dir / filename).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    project = os.environ.get("GITHUB_REPOSITORY")
    source = f"\n[Training and inference code](https://github.com/{project}).\n" if project else ""
    (output_dir / "README.md").write_text(
        "---\nlanguage: en\npipeline_tag: text-classification\ntags:\n"
        "- pytorch\n- sentiment-analysis\n---\n\n"
        "# IMDb Sentiment Classifier\n\n"
        "A TF-IDF vectorizer and a PyTorch feedforward network classify English movie reviews "
        "as positive or negative. Use the project's `predict.py` with the files in this repository.\n"
        f"{source}\n"
        f"Evaluated on {metrics['test_count']:,} held-out reviews from `{config['dataset']}`. "
        f"Accuracy: {metrics['accuracy']:.2%}. Macro F1: {metrics['macro_f1']:.4f}.\n\n"
        "The model is a course baseline. Predictions can be unreliable for mixed sentiment, "
        "sarcasm, and text outside English movie reviews.\n",
        encoding="utf-8",
    )


def train(data_path, output_dir, epochs):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    reviews, labels = read_reviews(data_path)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        reviews, labels, test_size=0.2, stratify=labels, random_state=SEED
    )

    vectorizer = TfidfVectorizer(max_features=12_000, ngram_range=(1, 2), dtype=np.float32)
    train_features = vectorizer.fit_transform(train_texts)
    test_features = vectorizer.transform(test_texts)
    targets = torch.tensor(train_labels, dtype=torch.long)

    model = SentimentNetwork(train_features.shape[1], HIDDEN_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(train_labels))
        loss_sum = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            features = torch.from_numpy(train_features[batch].toarray())
            optimizer.zero_grad()
            loss = criterion(model(features), targets[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}/{epochs}: loss {loss_sum / len(order):.4f}", flush=True)

    model.eval()
    predicted = []
    with torch.inference_mode():
        for start in range(0, len(test_labels), BATCH_SIZE):
            features = torch.from_numpy(test_features[start : start + BATCH_SIZE].toarray())
            predicted.extend(model(features).argmax(dim=1).tolist())
    metrics = {
        "accuracy": accuracy_score(test_labels, predicted),
        "macro_f1": f1_score(test_labels, predicted, average="macro", zero_division=0),
        "train_count": len(train_labels),
        "test_count": len(test_labels),
        "confusion_matrix": confusion_matrix(test_labels, predicted, labels=[0, 1]).tolist(),
        "label_order": LABELS,
    }
    config = {
        "input_size": train_features.shape[1],
        "hidden_size": HIDDEN_SIZE,
        "labels": LABELS,
        "seed": SEED,
        "epochs": epochs,
        "dataset": data_path.name,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "github_commit": os.environ.get("GITHUB_SHA"),
    }
    save_results(output_dir, model, vectorizer, config, metrics)
    print(json.dumps(metrics, indent=2))


def main():
    default_data = next((path for path in DATASETS if path.is_file()), DATASETS[0])
    parser = argparse.ArgumentParser(description="Train the IMDb sentiment classifier.")
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    try:
        train(args.data, args.output_dir, args.epochs)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
