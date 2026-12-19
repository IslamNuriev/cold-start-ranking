"""A small-catalog, two-stage recommender with explicit as-of boundaries."""

import itertools
from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMRanker
from sklearn.preprocessing import normalize

FEATURES = [
    "log_support",
    "smoothed_rating",
    "genre_cosine",
    "recent_genre",
    "item_cf",
    "age_years",
    "cold",
]
K = 10


def top(scores, valid, size):
    ids = np.flatnonzero(valid)
    return ids[np.lexsort((ids, -scores[ids]))[:size]]


@dataclass
class Query:
    ids: np.ndarray
    x: np.ndarray
    popular: np.ndarray
    cf: np.ndarray


class Snapshot:
    def __init__(self, ratings, genres, release, cut):
        self.cut = cut
        train = ratings[ratings[:, 3] < cut]
        n = len(genres)
        matrix = np.zeros((int(train[:, 0].max()) + 1, n), dtype=np.float32)
        matrix[train[:, 0], train[:, 1]] = train[:, 2]
        self.genres = normalize(genres)
        self.available = (release > 0) & (release <= cut)
        self.age = np.clip((cut - release) / 31557600, 0, 80)
        self.count = (matrix > 0).sum(axis=0)
        self.cold = self.count == 0
        self.rating = (matrix.sum(axis=0) + 15 * train[:, 2].mean()) / (self.count + 15)
        self.train = train
        self.by_user = {int(u): train[train[:, 0] == u] for u in np.unique(train[:, 0])}
        likes = (matrix >= 4).astype(np.float32)
        # Shrink similarities based on few co-ratings.
        shared = likes.T @ likes
        mag = np.sqrt(np.diag(shared))
        self.sim = shared / (mag[:, None] * mag[None, :] + 8)
        self.pop = np.log1p(self.count)

    def query(self, user):
        history = self.by_user.get(user)
        seen = np.zeros(len(self.count), dtype=bool)
        affinity = np.zeros(len(seen))
        latest = affinity.copy()
        cf = affinity.copy()
        if history is not None:
            seen[history[:, 1]] = True
            liked = history[history[:, 2] >= 4]
            if len(liked):
                ids = liked[:, 1]
                weight = np.exp(-(self.cut - liked[:, 3]) / (60 * 86400))

                def genre_score(vector):
                    return self.genres @ (vector / max(np.linalg.norm(vector), 1e-8))

                affinity = genre_score(self.genres[ids].sum(0))
                latest = genre_score(weight @ self.genres[ids])
                cf = np.average(self.sim[ids], axis=0, weights=weight)
        valid = self.available & ~seen
        popular = top(self.pop, valid, 40)
        neighbors = top(cf, valid, 80)
        content = top(affinity, valid, 60)
        # New titles get a separate candidate pool even with zero interaction history.
        fresh = top(latest, valid & self.cold, 30)
        candidates = np.unique(np.concatenate([popular, neighbors, content, fresh]))
        x = np.column_stack(
            [self.pop, self.rating, affinity, latest, cf, self.age, self.cold]
        )
        return Query(candidates, x[candidates], popular, neighbors)


def targets(snapshot, ratings, end):
    """Only score returning users with eligible held-out positives."""
    rows = ratings[
        (ratings[:, 3] >= snapshot.cut) & (ratings[:, 3] < end) & (ratings[:, 2] >= 4)
    ]
    for user in np.unique(rows[:, 0]):
        history = snapshot.by_user.get(user)
        if history is None or len(history) < 5:
            continue
        ids = rows[rows[:, 0] == user, 1]
        ids = np.setdiff1d(ids[snapshot.available[ids]], history[:, 1])
        if len(ids):
            yield int(user), ids


def train_ranker(data, hidden=()):
    ratings, genres, release = data
    cutpoints = np.quantile(ratings[:, 3], [0.2, 0.35, 0.5, 0.65, 0.8]).astype(int)
    # Keep time boundaries fixed across scenarios. Remove hidden items from labels too.
    ratings = ratings[~np.isin(ratings[:, 1], hidden)]
    xs, ys, groups, audit = [], [], [], []
    for start, end in itertools.pairwise(cutpoints):
        snap = Snapshot(ratings, genres, release, start)
        count = 0
        for user, positive in targets(snap, ratings, end):
            q = snap.query(user)
            y = np.isin(q.ids, positive).astype(int)
            if 0 < y.sum() < len(y):
                xs.append(q.x)
                ys.append(y)
                groups.append(len(y))
                count += 1
        audit.append(
            {
                "start": int(start),
                "label_end_exclusive": int(end),
                "training_queries": count,
            }
        )
    ranker = LGBMRanker(
        objective="lambdarank",
        n_estimators=65,
        learning_rate=0.05,
        num_leaves=12,
        min_child_samples=40,
        reg_lambda=2,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        lambdarank_truncation_level=13,
    )
    ranker.fit(np.vstack(xs), np.concatenate(ys), group=groups, feature_name=FEATURES)
    return Snapshot(ratings, genres, release, cutpoints[-1]), ranker.booster_, audit


def rerank(query, model, cold, reserve=0, k=K):
    """Move the best available cold candidates into the tail, without duplication."""
    if reserve < 0 or reserve > k:
        raise ValueError("Reserve must lie between 0 and k")
    if not len(query.ids):
        return query.ids
    score = model.predict(query.x, num_threads=1)
    ordered = query.ids[np.lexsort((query.ids, -score))]
    result = ordered[:k].copy()
    required = reserve - int(cold[result].sum())
    if required > 0:
        alternatives = ordered[k:][cold[ordered[k:]]][:required]
        if len(alternatives):
            slots = np.flatnonzero(~cold[result])[-len(alternatives) :]
            result[slots] = alternatives[: len(slots)]
    return result
