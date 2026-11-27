import argparse
import json
import pickle
from pathlib import Path

import torch

from sentiment import SentimentNetwork, clean_review


def predict(text, model_dir):
    cleaned = clean_review(text)
    if not cleaned:
        raise ValueError("Enter a nonempty movie review.")

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    with (model_dir / "vectorizer.pkl").open("rb") as source:
        vectorizer = pickle.load(source)
    model = SentimentNetwork(config["input_size"], config["hidden_size"])
    weights = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    features = torch.from_numpy(vectorizer.transform([cleaned]).toarray())
    with torch.inference_mode():
        probabilities = model(features).softmax(dim=1)[0]
    label_id = probabilities.argmax().item()
    return {
        "label": config["labels"][label_id],
        "probabilities": dict(zip(config["labels"], probabilities.tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description="Classify an English movie review.")
    parser.add_argument("review")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "model")
    args = parser.parse_args()
    try:
        result = predict(args.review, args.model_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
