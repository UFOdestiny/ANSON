"""Diagnostics of the scored test sets.

For each test set: answer-structure statistics (no-answer rate, clusters per question, unanimous and
unanimous-wrong rates, where the latter lower-bounds the Brier score of any normalized vote, and the share of
questions whose correct responses fall into several clusters), and the mean confidence on unanimous-correct,
unanimous-wrong and split questions. Called by ``uqbench.pipeline.evaluate``; results go to
``RESULTS_DIR/<model>/{answer_structure,null_mass}.csv``.
"""

from __future__ import annotations

import numpy as np


def structure_stats(questions) -> dict:
    n_clusters, unanimous, unanimous_wrong, split_gold, no_answer = [], 0, 0, 0, 0
    for q in questions:
        has = [s["pred"] is not None for s in q.samples]
        no_answer += q.k - sum(has)
        ids = {c for c, h in zip(q.clusters, has, strict=True) if h}
        n_clusters.append(len(ids))
        if len(ids) == 1 and all(has):
            unanimous += 1
            unanimous_wrong += int(q.labels.max() == 0)
        correct_ids = {c for c, y in zip(q.clusters, q.labels, strict=True) if y == 1}
        split_gold += int(len(correct_ids) > 1)
    n = len(questions)
    return {
        "questions": n,
        "no_answer_rate": no_answer / sum(q.k for q in questions),
        "clusters_per_q": float(np.mean(n_clusters)),
        "unanimous_rate": unanimous / n,
        "unanimous_wrong_rate": unanimous_wrong / n,
        "gold_split_rate": split_gold / n,
    }


def null_mass_rows(name: str, questions, prob: np.ndarray, method: str) -> list[dict]:
    """Mean confidence a method assigns on unanimous-correct, unanimous-wrong and split questions
    (normalized votes cannot tell unanimous-wrong from unanimous-correct questions)."""
    groups: dict[str, list[float]] = {"unanimous_correct": [], "unanimous_wrong": [], "split": []}
    start = 0
    for q in questions:
        p = prob[start : start + q.k]
        start += q.k
        has = [s["pred"] is not None for s in q.samples]
        unanimous = all(has) and len(set(q.clusters)) == 1
        key = ("unanimous_correct" if q.labels.max() == 1 else "unanimous_wrong") if unanimous else "split"
        groups[key].append(float(p.mean()))
    return [
        {
            "dataset": name,
            "method": method,
            "group": g,
            "questions": len(v),
            "mean_confidence": float(np.mean(v)) if v else float("nan"),
        }
        for g, v in groups.items()
    ]
