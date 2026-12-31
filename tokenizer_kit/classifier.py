"""Bag-of-tokens logistic regression, from scratch (stdlib only).

Binary classifier over token-count features. Zero initialisation and
full-batch gradient descent make training fully deterministic -- no
seed to tune, no randomness to hide.
"""
import math


def build_feature_vocab(tokenized_docs):
    vocab = {}
    for doc in tokenized_docs:
        for tok in doc:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def vectorize(tokenized_docs, vocab):
    rows = []
    for doc in tokenized_docs:
        row = {}
        for tok in doc:
            j = vocab.get(tok)
            if j is not None:
                row[j] = row.get(j, 0.0) + 1.0
        rows.append(row)
    return rows


class LogisticRegression:
    def __init__(self, n_features, l2=0.01):
        self.w = [0.0] * n_features
        self.b = 0.0
        self.l2 = l2

    def _score(self, row):
        return self.b + sum(self.w[j] * v for j, v in row.items())

    def predict_proba(self, row):
        z = max(-35.0, min(35.0, self._score(row)))
        return 1.0 / (1.0 + math.exp(-z))

    def predict(self, row):
        return 1 if self.predict_proba(row) >= 0.5 else 0

    def loss(self, rows, labels):
        total = 0.0
        for row, y in zip(rows, labels):
            p = min(1 - 1e-12, max(1e-12, self.predict_proba(row)))
            total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
        reg = 0.5 * self.l2 * sum(v * v for v in self.w)
        return total / len(rows) + reg

    def fit(self, rows, labels, epochs=300, lr=0.5):
        n = len(rows)
        for _ in range(epochs):
            grad_w = [0.0] * len(self.w)
            grad_b = 0.0
            for row, y in zip(rows, labels):
                err = self.predict_proba(row) - y
                for j, v in row.items():
                    grad_w[j] += err * v
                grad_b += err
            for j in range(len(self.w)):
                grad = grad_w[j] / n + self.l2 * self.w[j]
                self.w[j] -= lr * grad
            self.b -= lr * grad_b / n
        return self


def accuracy(model, rows, labels):
    correct = sum(1 for r, y in zip(rows, labels) if model.predict(r) == y)
    return correct / len(labels) if labels else 0.0


def train_and_evaluate(encode_fn, train_docs, train_labels, test_sets):
    """encode_fn: text -> token list. Returns (model, {set_name: acc})."""
    tokenized_train = [encode_fn(d) for d in train_docs]
    vocab = build_feature_vocab(tokenized_train)
    model = LogisticRegression(len(vocab))
    model.fit(vectorize(tokenized_train, vocab), train_labels)
    results = {}
    for name, (docs, labels) in test_sets.items():
        tokenized = [encode_fn(d) for d in docs]
        results[name] = accuracy(model, vectorize(tokenized, vocab), labels)
    return model, results
