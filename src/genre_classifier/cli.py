import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .data import load_dataset
from .features import extract_features
from .model import build_model, load_model, save_model


def train(args) -> int:
    X, y = load_dataset(args.data)
    classes, counts = __import__("numpy").unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Training requires at least two genre folders.")
    if counts.min() < 2:
        raise ValueError("Each genre needs at least two audio files for a stratified split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    model = build_model()
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"Held-out accuracy: {accuracy_score(y_test, predicted):.3f}")
    print(classification_report(y_test, predicted, zero_division=0))
    save_model(model, args.model)
    print(f"Saved model to {Path(args.model)}")
    return 0


def predict(args) -> int:
    model = load_model(args.model)
    vector = extract_features(args.audio).reshape(1, -1)
    genre = model.predict(vector)[0]
    result = {"audio": str(args.audio), "genre": str(genre)}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
        result["confidence"] = float(probabilities.max())
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Music genre classification")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="Train and evaluate a genre classifier")
    train_parser.add_argument("--data", default="data/genres", help="Folder containing one subfolder per genre")
    train_parser.add_argument("--model", default="models/genre_model.joblib", help="Output model file")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction, between 0 and 1")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed for the split")
    train_parser.set_defaults(func=train)
    predict_parser = subparsers.add_parser("predict", help="Predict the genre of one audio file")
    predict_parser.add_argument("--model", default="models/genre_model.joblib", help="Saved model file")
    predict_parser.add_argument("--audio", required=True, help="Path to audio file")
    predict_parser.set_defaults(func=predict)
    args = parser.parse_args()
    if args.command == "train" and not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
