"""Coherence projection of per-response confidences, the alternative to the joint softmax in the ablation
"softmax → projection".

For one question with K responses, the correctness vector y ∈ {0,1}^K is coherent under (A1)-(A2): responses with
equivalent answers share one label, responses without an extractable answer are incorrect, and at most one answer
is correct. The convex hull of the coherent label vectors is

    C = { q ∈ [0,1]^K : q constant within clusters, q_k = 0 without an answer, Σ_c q_c ≤ 1 }.

The Euclidean projection onto C averages the confidences within each answer, zeros unanswered responses and, when
the answers' confidences sum to more than one, shrinks them onto the sum constraint. Whenever the labels satisfy
(A1)-(A2), it never increases the response-level Brier score, so it turns any estimator into a coherent one without
labels. ANSON's own forecasts are coherent by construction and do not use it.
"""

from __future__ import annotations

import numpy as np

from uqbench.estimator import Estimator


def _project_capped_simplex(means: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """argmin_q Σ_c w_c (q_c − m_c)^2  s.t.  q ≥ 0, Σ_c q_c ≤ 1."""
    q = np.clip(means, 0.0, 1.0)
    if q.sum() <= 1.0:
        return q
    lo, hi = 0.0, float(np.max(weights * means))
    for _ in range(100):  # bisection on the multiplier λ of Σ q = 1
        lam = 0.5 * (lo + hi)
        if np.maximum(means - lam / weights, 0.0).sum() > 1.0:
            lo = lam
        else:
            hi = lam
    return np.maximum(means - hi / weights, 0.0)


def project_coherent(p: np.ndarray, clusters: list[int], has_answer: np.ndarray) -> np.ndarray:
    """Euclidean projection of response probabilities ``p`` onto the coherent set C."""
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    ids = sorted({c for c, h in zip(clusters, has_answer, strict=True) if h})
    if not ids:
        return out
    members = [np.array([i for i, c in enumerate(clusters) if c == cid and has_answer[i]]) for cid in ids]
    weights = np.array([len(m) for m in members], dtype=float)
    means = np.array([p[m].mean() for m in members])
    for m, q in zip(members, _project_capped_simplex(means, weights), strict=True):
        out[m] = q
    return out


class CoherentProjection(Estimator):
    """A fitted estimator with its calibration map: calibrate, then project onto C (label-free). Its scores are stored
    under the estimator's name with the suffix ``+Coh``."""

    probabilistic = True
    main = False

    def __init__(self, inner: Estimator, calibrator):
        self.inner, self.calibrator = inner, calibrator
        self.name = f"{inner.name}+Coh"
        self.paper = inner.paper

    def score(self, q):
        p = self.calibrator(np.asarray(self.inner.score(q), dtype=float))
        has_answer = np.array([s["pred"] is not None for s in q.samples])
        return project_coherent(p, q.clusters, has_answer)
