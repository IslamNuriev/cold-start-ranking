"""Offline evaluation on a fixed time cut, with a second masked-catalog stress test."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dataset import read
from ranking import K, rerank, targets, train_ranker

OUTPUT = Path("results")
METHODS = ["Popular", "ItemCF", "LambdaRank", "Reserve 1", "Reserve 2"]


def ndcg(items, truth):
    if not len(truth) or not len(items):
        return 0.0
    weights = 1 / np.log2(np.arange(len(items)) + 2)
    return float((np.isin(items, truth) @ weights) / weights[: len(truth)].sum())


def paired_interval(diff):
    draws = np.random.default_rng(42).choice(diff, size=(4000, len(diff))).mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def evaluate(data, hidden=()):
    s, m, folds = train_ranker(data, hidden)
    rows = []
    positives = 0
    cold_total = 0
    available = 0
    candidate_hits = 0
    cold_candidate_hits = 0
    for u, truth in targets(s, data[0], np.inf):
        q = s.query(u)
        cold = truth[s.cold[truth]]
        positives += len(truth)
        cold_total += len(cold)
        available += len(q.ids)
        candidate_hits += np.isin(q.ids, truth).sum()
        cold_candidate_hits += np.isin(q.ids, cold).sum()
        lists = [q.popular[:K], q.cf[:K]] + [rerank(q, m, s.cold, r) for r in range(3)]
        rows.append(
            [
                [
                    ndcg(ids, truth),
                    np.isin(ids, truth).sum() / len(truth),
                    np.isin(ids, cold).sum(),
                    s.cold[ids].mean(),
                ]
                for ids in lists
            ]
        )
    a = np.asarray(rows)
    metrics = {}
    for j, label in enumerate(METHODS):
        scores = a[:, j]
        delta = scores[:, 0] - a[:, 1, 0]
        metrics[label] = {
            "ndcg10": scores[:, 0].mean(),
            "recall10": scores[:, 1].mean(),
            "cold_hits": int(scores[:, 2].sum()),
            "cold_recall10": scores[:, 2].sum() / cold_total if cold_total else None,
            "cold_slot_share": scores[:, 3].mean(),
            "delta_vs_cf": delta.mean(),
            "ci95_delta": paired_interval(delta),
        }
    return {
        "cut": int(s.cut),
        "folds": folds,
        "hidden": len(hidden),
        "users": len(rows),
        "likes": positives,
        "cold_likes": cold_total,
        "cold_available": int((s.cold & s.available).sum()),
        "avg_candidates": available / len(rows),
        "candidate_recall": candidate_hits / positives,
        "cold_candidate_recall": cold_candidate_hits / cold_total
        if cold_total
        else None,
        "models": metrics,
    }


def plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, (case, r) in zip(axes, results.items()):
        metrics = r["models"]
        for j, key in enumerate(METHODS):
            entry = metrics[key]
            lo, hi = entry["ci95_delta"]
            ax.plot([lo, hi], [j, j], lw=3, color="#83b6c1", solid_capstyle="round")
            ax.scatter(entry["delta_vs_cf"], j, color="#103c60", zorder=3)
        ax.axvline(0, color="#bd5a35", ls="--", lw=1)
        ax.set_yticks(range(len(METHODS)), METHODS)
        ax.invert_yaxis()
        ax.set_title(f"{case}  ·  {r['users']} users", loc="left", fontweight="bold")
        ax.set_xlabel("Δ NDCG@10 vs ItemCF")
        ax.margins(y=0.16)
        ax.spines[["top", "left", "right"]].set_visible(False)
    fig.suptitle("MovieLens 100K   /   Paired 95% bootstrap intervals", fontsize=15)
    fig.savefig(OUTPUT / "comparison.png", dpi=155)


if __name__ == "__main__":
    data = read()
    n = len(data[1])
    hidden = np.random.default_rng(42).choice(n, round(0.15 * n), replace=False)
    results = {"Observed": evaluate(data), "Masked 15%": evaluate(data, hidden)}
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    plot(results)
    for name, row in results.items():
        print(name, {k: v for k, v in row.items() if k not in ("models", "folds")})
        for label, x in row["models"].items():
            print(
                label,
                *(
                    round(x[k], 5)
                    for k in (
                        "ndcg10",
                        "recall10",
                        "cold_hits",
                        "cold_recall10",
                        "cold_slot_share",
                    )
                ),
                np.round(x["ci95_delta"], 4),
            )
