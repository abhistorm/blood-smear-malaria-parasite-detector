"""MLP classifier implemented from scratch in NumPy (backprop + Adam)."""
from __future__ import annotations
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, in_dim, hidden=(64, 32), n_classes=5, seed=0, l2=1e-4):
        rng = np.random.default_rng(seed)
        dims = [in_dim, *hidden, n_classes]
        self.W = [rng.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        self.l2 = l2
        self.mean_ = np.zeros(in_dim); self.std_ = np.ones(in_dim)
        self.history = []

    def _forward(self, X):
        acts = [X]; pre = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]; pre.append(z)
            a = np.maximum(z, 0); acts.append(a)
        z = a @ self.W[-1] + self.b[-1]; pre.append(z)
        return softmax(z), acts, pre

    def fit(self, X, y, epochs=260, lr=0.006, batch=64, seed=1, class_weight=True):
        rng = np.random.default_rng(seed)
        self.mean_ = X.mean(axis=0); self.std_ = X.std(axis=0) + 1e-9
        Xs = (X - self.mean_) / self.std_
        n, C = len(X), len(self.b[-1])
        Y = np.eye(C)[y]
        if class_weight:
            counts = np.bincount(y, minlength=C).astype(float)
            w = n / (C * np.maximum(counts, 1))
            sample_w = w[y]
        else:
            sample_w = np.ones(n)
        # Adam state
        mW = [np.zeros_like(w_) for w_ in self.W]; vW = [np.zeros_like(w_) for w_ in self.W]
        mb = [np.zeros_like(b_) for b_ in self.b]; vb = [np.zeros_like(b_) for b_ in self.b]
        step = 0
        for epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb, wb = Xs[idx], Y[idx], sample_w[idx]
                probs, acts, pre = self._forward(xb)
                epoch_loss += float(-np.sum(wb * np.sum(yb * np.log(probs + 1e-12), axis=1)))
                dz = (probs - yb) * wb[:, None] / wb.sum()
                grads_W = [None] * len(self.W); grads_b = [None] * len(self.b)
                for i in reversed(range(len(self.W))):
                    grads_W[i] = acts[i].T @ dz + self.l2 * self.W[i]
                    grads_b[i] = dz.sum(axis=0)
                    if i > 0:
                        dz = (dz @ self.W[i].T) * (pre[i - 1] > 0)
                step += 1
                for i in range(len(self.W)):
                    for param, grad, m, v in ((self.W, grads_W, mW, vW), (self.b, grads_b, mb, vb)):
                        m[i] = 0.9 * m[i] + 0.1 * grad[i]
                        v[i] = 0.999 * v[i] + 0.001 * grad[i] ** 2
                        mh = m[i] / (1 - 0.9 ** step); vh = v[i] / (1 - 0.999 ** step)
                        param[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
            self.history.append(epoch_loss / n)
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        probs, _, _ = self._forward(Xs)
        return probs

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def n_parameters(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))
