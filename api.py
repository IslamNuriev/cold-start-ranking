"""Local demonstration only. External identifiers use MovieLens numbering (1-based)."""

from fastapi import FastAPI, HTTPException, Query

from dataset import read
from ranking import rerank, train_ranker


def create_app(snapshot, model):
    app = FastAPI(title="Movie recommendation demo", version="1.0")

    @app.get("/health")
    def health():
        return {"ready": True, "as_of": int(snapshot.cut)}

    @app.get("/recommend/{user_id}")
    def recommend(
        user_id: int,
        k: int = Query(10, ge=1, le=30),
        reserve: int = Query(0, ge=0, le=30),
    ):
        if user_id < 1 or reserve > k:
            raise HTTPException(422, "Use a positive user ID and reserve <= k")
        user = user_id - 1
        query = snapshot.query(user)
        known = user in snapshot.by_user
        ids = (
            rerank(query, model, snapshot.cold, reserve, k)
            if known
            else query.popular[:k]
        )
        return {
            "strategy": "ranked" if known else "popular",
            "movie_ids": (ids + 1).tolist(),
            "cold_count": int(snapshot.cold[ids].sum()),
            "as_of": int(snapshot.cut),
        }

    return app


def demo():
    snapshot, model, _ = train_ranker(read())
    return create_app(snapshot, model)
