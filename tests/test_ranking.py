from unittest import TestCase

import numpy as np
from fastapi.testclient import TestClient

from api import create_app
from benchmark import ndcg, paired_interval
from ranking import Query, Snapshot, rerank, targets, top


class FirstFeature:
    def predict(self, x, num_threads=1):
        return x[:, 0]


class RankingTests(TestCase):
    def setUp(self):
        self.events = np.array(
            [[0, i, 5, 1 + i] for i in range(5)]
            + [[1, 6, 5, 1], [0, 7, 5, 10], [0, 8, 4, 11], [0, 5, 3, 11]]
        )
        self.genres = np.eye(9)
        self.release = np.array([1] * 8 + [11])
        self.s = Snapshot(self.events, self.genres, self.release, 10)
        self.model = FirstFeature()

    def test_future_ratings_do_not_change_features(self):
        alt = self.events.copy()
        alt[alt[:, 3] >= 10, 2] = 1
        other = Snapshot(alt, self.genres, self.release, 10)
        np.testing.assert_array_equal(self.s.query(0).x, other.query(0).x)
        self.assertTrue(self.s.cold[7])

    def test_seen_and_future_release_filtered(self):
        self.assertEqual(self.s.query(0).ids.tolist(), [5, 6, 7])
        y = list(targets(self.s, self.events, 12))
        self.assertEqual(len(y), 1)
        self.assertEqual(y[0][1].tolist(), [7])

    def test_ties(self):
        self.assertEqual(top(np.ones(4), np.array([0, 1, 1, 1]), 2).tolist(), [1, 2])

    def test_quota(self):
        q = Query(np.arange(5), -np.arange(5)[:, None], np.array([]), np.array([]))
        cold = np.array([False, False, False, True, True])
        self.assertEqual(rerank(q, self.model, cold, 1, k=3).tolist(), [0, 1, 3])
        self.assertEqual(rerank(q, self.model, cold, 3, k=3).tolist(), [0, 3, 4])
        self.assertEqual(rerank(q, self.model, cold, 1, k=4).tolist(), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            rerank(q, self.model, cold, 4, k=3)

    def test_metric(self):
        self.assertAlmostEqual(ndcg([2, 4, 5], [2, 4]), 1)
        self.assertAlmostEqual(ndcg([0, 1], [1]), 1 / np.log2(3))
        self.assertEqual(ndcg([2], [4]), 0)
        self.assertEqual(paired_interval(np.zeros(4)), [0, 0])

    def test_api(self):
        with TestClient(create_app(self.s, self.model)) as client:
            self.assertTrue(client.get("/health").json()["ready"])
            self.assertEqual(client.get("/recommend/1?k=2&reserve=3").status_code, 422)
            self.assertEqual(client.get("/recommend/1?k=1").json()["movie_ids"], [7])
            self.assertEqual(
                client.get("/recommend/9999").json()["strategy"], "popular"
            )
