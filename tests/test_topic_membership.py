import unittest

import hdbscan
import numpy as np
from hdbscan.prediction import membership_vector
from sklearn.datasets import make_blobs

from src.evaluater.topic_membership import TopicMembership


class TopicMembershipTest(unittest.TestCase):
    def test_cached_paths_match_hdbscan_across_batches(self):
        points, _ = make_blobs(n_samples=300, centers=5, n_features=5,
                               cluster_std=0.5, random_state=123)
        model = hdbscan.HDBSCAN(min_cluster_size=12, min_samples=5, prediction_data=True).fit(points)
        rng = np.random.default_rng(22)
        queries = np.vstack((points[::3] + 0.1, rng.uniform(-10, 10, size=(40, 5))))
        predictor = TopicMembership(model)
        actual = np.concatenate([predictor.predict(batch) for batch in np.array_split(queries, 4)])
        expected = membership_vector(model, queries)
        self.assertGreater(actual.shape[1], 1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
