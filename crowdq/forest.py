"""A dependency-free random forest / ridge regressor (NumPy only).

scikit-learn is the obvious choice for the fusion stage, but it cannot be
imported on every machine (here its compiled extensions are blocked by a
Windows Application Control policy), so the fusion stage ships with its own
implementation and uses scikit-learn only if it happens to import.

`HistRegressionTree` is a histogram-based CART regressor: every feature is
quantised into at most `n_bins` bins once, and each split is then found with
two `np.bincount` calls (sum and count per bin) plus a prefix scan, which is
what keeps training fast in pure NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ----------------------------------------------------------------------
# binning
# ----------------------------------------------------------------------
class Binner:
    """Quantile binning of the feature matrix (fit once, reused by all trees)."""

    def __init__(self, n_bins: int = 64):
        self.n_bins = int(n_bins)
        self.edges: List[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "Binner":
        X = np.asarray(X, dtype=np.float32)
        self.edges = []
        qs = np.linspace(0, 100, self.n_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            e = np.unique(np.percentile(X[:, j], qs)).astype(np.float32)
            self.edges.append(e)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = np.zeros(X.shape, dtype=np.uint8)
        for j, e in enumerate(self.edges):
            if e.size:
                out[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def n_bin_max(self) -> int:
        return max(2, max((e.size + 1) for e in self.edges)) if self.edges else 2


# ----------------------------------------------------------------------
# a single tree
# ----------------------------------------------------------------------
@dataclass
class _Node:
    feature: int = -1
    bin_thr: int = 0
    left: int = -1
    right: int = -1
    value: float = 0.0
    gain: float = 0.0


class HistRegressionTree:
    def __init__(self, max_depth: int = 12, min_samples_leaf: int = 2,
                 min_samples_split: int = 8, max_features: Optional[int] = None,
                 n_bin_max: int = 64, rng: Optional[np.random.Generator] = None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.n_bin_max = n_bin_max
        self.rng = rng or np.random.default_rng(0)
        self.nodes: List[_Node] = []

    # ------------------------------------------------------------------
    def _best_split(self, Xb: np.ndarray, y: np.ndarray, idx: np.ndarray):
        n = idx.size
        B = self.n_bin_max
        n_feat = Xb.shape[1]
        k = self.max_features or n_feat
        feats = (np.arange(n_feat) if k >= n_feat
                 else self.rng.choice(n_feat, size=k, replace=False))

        y_idx = y[idx]
        total_sum = float(y_idx.sum())
        best = (0.0, -1, 0)          # (gain, feature, bin threshold)

        for f in feats:
            b = Xb[idx, f]
            cnt = np.bincount(b, minlength=B).astype(np.float64)
            s = np.bincount(b, weights=y_idx, minlength=B)
            cl = np.cumsum(cnt)[:-1]
            sl = np.cumsum(s)[:-1]
            cr = n - cl
            sr = total_sum - sl
            ok = (cl >= self.min_samples_leaf) & (cr >= self.min_samples_leaf)
            if not ok.any():
                continue
            # variance reduction == sum_l^2/n_l + sum_r^2/n_r - total^2/n
            gain = np.where(ok, sl * sl / np.maximum(cl, 1)
                            + sr * sr / np.maximum(cr, 1), -np.inf)
            j = int(np.argmax(gain))
            g = float(gain[j]) - total_sum * total_sum / n
            if g > best[0]:
                best = (g, int(f), j)
        return best

    # ------------------------------------------------------------------
    def fit(self, Xb: np.ndarray, y: np.ndarray) -> "HistRegressionTree":
        self.nodes = []
        root = np.arange(Xb.shape[0])
        stack = [(root, 0, self._new_leaf(y, root))]
        while stack:
            idx, depth, node_id = stack.pop()
            if depth >= self.max_depth or idx.size < self.min_samples_split:
                continue
            gain, f, thr = self._best_split(Xb, y, idx)
            if f < 0 or gain <= 1e-12:
                continue
            mask = Xb[idx, f] <= thr
            li, ri = idx[mask], idx[~mask]
            if li.size < self.min_samples_leaf or ri.size < self.min_samples_leaf:
                continue
            node = self.nodes[node_id]
            node.feature, node.bin_thr, node.gain = f, thr, gain
            node.left = self._new_leaf(y, li)
            node.right = self._new_leaf(y, ri)
            stack.append((li, depth + 1, node.left))
            stack.append((ri, depth + 1, node.right))
        self._compile()
        return self

    def _compile(self) -> None:
        """Flatten the node list into arrays once, so predict stays cheap."""
        self.t_feature = np.array([nd.feature for nd in self.nodes], dtype=np.int32)
        self.t_thr = np.array([nd.bin_thr for nd in self.nodes], dtype=np.int32)
        self.t_left = np.array([nd.left for nd in self.nodes], dtype=np.int32)
        self.t_right = np.array([nd.right for nd in self.nodes], dtype=np.int32)
        self.t_value = np.array([nd.value for nd in self.nodes], dtype=np.float64)
        self.t_gain = np.array([max(0.0, nd.gain) for nd in self.nodes],
                               dtype=np.float64)
        self.nodes = []          # arrays are all predict needs from here on

    def _new_leaf(self, y: np.ndarray, idx: np.ndarray) -> int:
        self.nodes.append(_Node(value=float(y[idx].mean()) if idx.size else 0.0))
        return len(self.nodes) - 1

    # ------------------------------------------------------------------
    def apply(self, Xb: np.ndarray) -> np.ndarray:
        """Leaf node index for every row."""
        cur = np.zeros(Xb.shape[0], dtype=np.int32)
        rows = np.arange(Xb.shape[0])
        while True:
            f = self.t_feature[cur]
            internal = f >= 0
            if not internal.any():
                break
            idx = rows[internal]
            node = cur[idx]
            go_left = Xb[idx, self.t_feature[node]] <= self.t_thr[node]
            cur[idx] = np.where(go_left, self.t_left[node], self.t_right[node])
        return cur

    def predict(self, Xb: np.ndarray) -> np.ndarray:
        return self.t_value[self.apply(Xb)]

    def feature_gains(self, n_features: int) -> np.ndarray:
        g = np.zeros(n_features, dtype=np.float64)
        internal = self.t_feature >= 0
        if internal.any():
            np.add.at(g, self.t_feature[internal], self.t_gain[internal])
        return g


# ----------------------------------------------------------------------
# the forest
# ----------------------------------------------------------------------
class RandomForestRegressorNP:
    def __init__(self, n_estimators: int = 120, max_depth: int = 12,
                 min_samples_leaf: int = 2, max_features: Optional[int] = None,
                 n_bins: int = 64, max_samples: int = 30000, random_state: int = 0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_bins = n_bins
        self.max_samples = max_samples
        self.random_state = random_state
        self.binner: Optional[Binner] = None
        self.trees: List[HistRegressionTree] = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressorNP":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.binner = Binner(self.n_bins)
        Xb = self.binner.fit_transform(X)
        B = self.binner.n_bin_max
        mf = self.max_features or max(1, int(round(d / 3)))
        rng = np.random.default_rng(self.random_state)
        boot_n = min(n, self.max_samples)

        self.trees = []
        imp = np.zeros(d)
        for t in range(self.n_estimators):
            rows = rng.integers(0, n, size=boot_n)
            tree = HistRegressionTree(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=mf, n_bin_max=B,
                rng=np.random.default_rng(self.random_state + 1000 + t))
            tree.fit(Xb[rows], y[rows])
            self.trees.append(tree)
            imp += tree.feature_gains(d)
        self.feature_importances_ = imp / max(1.0, imp.sum())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self.binner.transform(np.asarray(X, dtype=np.float32))
        acc = np.zeros(Xb.shape[0], dtype=np.float64)
        for tree in self.trees:
            acc += tree.predict(Xb)
        return acc / max(1, len(self.trees))


class RidgeRegressorNP:
    """Standardised ridge regression, closed form."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.mu = None
        self.sd = None
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressorNP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        Z = (X - self.mu) / self.sd
        d = Z.shape[1]
        A = Z.T @ Z + self.alpha * np.eye(d)
        self.coef_ = np.linalg.solve(A, Z.T @ (y - y.mean()))
        self.intercept_ = float(y.mean())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return Z @ self.coef_ + self.intercept_
