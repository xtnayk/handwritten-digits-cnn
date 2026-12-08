"""Train an offline handwritten-digit classifier with a small NumPy CNN."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


class TinyCNN:
    """One shared-kernel conv layer followed by ReLU and a linear head."""

    def __init__(self, seed, channels=12):
        rng = np.random.default_rng(seed)
        self.kernels = (rng.normal(size=(9, channels)) * np.sqrt(2 / 9)).astype(np.float32)
        self.bias = np.zeros(channels, dtype=np.float32)
        self.head = (rng.normal(size=(36 * channels, 10)) * np.sqrt(2 / (36 * channels))).astype(np.float32)
        self.output_bias = np.zeros(10, dtype=np.float32)

    @staticmethod
    def patches(images):
        return np.ascontiguousarray(sliding_window_view(images, (3, 3), axis=(1, 2)).reshape(len(images), 36, 9))

    def forward(self, patches):
        preactivation = patches @ self.kernels + self.bias
        features = np.maximum(preactivation, 0).reshape(len(patches), -1)
        return features @ self.head + self.output_bias, features, preactivation

    def step(self, patches, labels, learning_rate):
        logits, features, preactivation = self.forward(patches)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-8)).mean()
        probs[np.arange(len(labels)), labels] -= 1
        d_logits = probs / len(labels)
        d_conv = (d_logits @ self.head.T).reshape(preactivation.shape) * (preactivation > 0)
        d_kernel = patches.reshape(-1, 9).T @ d_conv.reshape(-1, self.bias.size)
        d_head = features.T @ d_logits
        self.kernels -= learning_rate * d_kernel
        self.bias -= learning_rate * d_conv.sum(axis=(0, 1))
        self.head -= learning_rate * d_head
        self.output_bias -= learning_rate * d_logits.sum(axis=0)
        return float(loss)

    def predict(self, patches):
        return self.forward(patches)[0].argmax(axis=1)


def metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(10))).tolist(),
    }


def run(seed, epochs):
    rng = np.random.default_rng(seed)
    digits = load_digits()
    # Sensor scale documented for this dataset; no holdout-dependent transform.
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.25, stratify=labels, random_state=seed
    )
    model = TinyCNN(seed)
    train_patches, test_patches = model.patches(x_train), model.patches(x_test)
    losses = []
    with threadpool_limits(limits=1):
        baseline = LogisticRegression(max_iter=500).fit(x_train.reshape(len(x_train), -1), y_train)
        for epoch in range(epochs):
            batches = np.array_split(rng.permutation(len(y_train)), int(np.ceil(len(y_train) / 48)))
            loss = [model.step(train_patches[b], y_train[b], 0.08 / (1 + 0.015 * epoch)) for b in batches]
            losses.append(round(float(np.mean(loss)), 5))
        return {
            "dataset": "scikit-learn load_digits",
            "seed": seed,
            "epochs": epochs,
            "split": {"train": len(y_train), "test": len(y_test)},
            "train_cross_entropy": losses,
            "baseline_logistic": metrics(y_test, baseline.predict(x_test.reshape(len(x_test), -1))),
            "cnn": metrics(y_test, model.predict(test_patches)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Train for five epochs.")
    parser.add_argument("--epochs", type=int, help="Override the epoch count.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Write the results as JSON.")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    result = run(args.seed, args.epochs if args.epochs is not None else (5 if args.quick else 35))
    serialized = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
