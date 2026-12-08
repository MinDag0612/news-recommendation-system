"""Batch HDBSCAN soft prediction by reusing cluster-tree paths.

The public membership calculation traverses the same hierarchy for each
query and each selected cluster. Here, merge heights for unrelated branches
are cached by the neighboring point's parent. Ancestor-related pairs keep
the query-specific lambda. Distance memberships still use HDBSCAN.
"""

import numpy as np
from hdbscan._prediction_utils import dist_membership_vector


class TopicMembership:
    def __init__(self, clusterer):
        self.data = clusterer.prediction_data_
        self.min_samples = clusterer.min_samples or clusterer.min_cluster_size
        self.clusters = np.asarray(sorted(clusterer.condensed_tree_._select_clusters()), dtype=np.intp)
        tree = clusterer.condensed_tree_._raw_tree
        self.point_count = len(self.data.raw_data)
        points = tree[tree["child"] < self.point_count]
        self.point_parents = np.empty(self.point_count, dtype=np.intp)
        self.point_lambdas = np.empty(self.point_count, dtype=np.float64)
        self.point_parents[points["child"]] = points["parent"]
        self.point_lambdas[points["child"]] = points["lambda_val"]

        size = int(tree["child"].max()) + 1
        self.parents = np.arange(size, dtype=np.intp)
        self.edge_lambdas = np.zeros(size, dtype=np.float64)
        self.max_lambdas = np.zeros(size, dtype=np.float64)
        edges = self.data.cluster_tree
        self.parents[edges["child"]] = edges["parent"]
        self.edge_lambdas[edges["child"]] = edges["lambda_val"]
        for cluster, max_lambda in self.data.leaf_max_lambdas.items():
            self.max_lambdas[cluster] = max_lambda
        self.merge_cache = {}

    def merge_heights(self, point_parent):
        if point_parent not in self.merge_cache:
            left = np.full_like(self.clusters, point_parent)
            right = self.clusters.copy()
            moved_left = np.zeros(left.shape, dtype=bool)
            moved_right = moved_left.copy()
            last_edge = np.zeros_like(left)
            while np.any(left != right):
                up_left = left > right
                up_right = right > left
                moved_left |= up_left
                moved_right |= up_right
                last_edge[up_left] = left[up_left]
                last_edge[up_right] = right[up_right]
                left[up_left] = self.parents[left[up_left]]
                right[up_right] = self.parents[right[up_right]]
            self.merge_cache[point_parent] = (
                self.edge_lambdas[last_edge],
                ~(moved_left & moved_right),
            )
        return self.merge_cache[point_parent]

    def predict(self, queries):
        queries = np.asarray(queries, dtype=np.float64)
        distances, neighbors = self.data.tree.query(queries, k=2 * self.min_samples)
        mutual = np.maximum(np.maximum(self.data.core_distances[neighbors], distances),
                            distances[:, self.min_samples, None])
        positions = mutual.argmin(axis=1)
        rows = np.arange(len(queries))
        nearest = neighbors[rows, positions]
        selected_distance = mutual[rows, positions]
        maximum_float = np.finfo(np.float64).max
        query_lambda = np.divide(1, selected_distance,
                                 out=np.full(len(queries), maximum_float),
                                 where=selected_distance > 0)
        query_lambda = np.minimum(query_lambda, self.point_lambdas[nearest])
        parents = self.point_parents[nearest]
        results = np.empty((len(queries), len(self.clusters)), dtype=np.float64)
        for i, point in enumerate(queries):
            shared_heights, dynamic = self.merge_heights(parents[i])
            # HDBSCAN's per-cluster score uses float32 query lambda.
            heights = np.where(dynamic, float(np.float32(query_lambda[i])), shared_heights)
            max_lambda = self.max_lambdas[parents[i]]
            denominator = max_lambda - heights
            scores = max_lambda / np.where(denominator <= 0, 1e-8, denominator)
            soft = np.exp(scores - np.nanmax(scores))
            soft /= soft.sum()
            distance = dist_membership_vector(point, self.data.exemplars, self.data.dist_metric)
            weights = distance ** 0.5 * soft ** 2.0
            weights /= weights.sum()

            precise_heights = np.where(dynamic, query_lambda[i], shared_heights)
            best = int(precise_heights.argmax())
            cluster_limit = self.max_lambdas[self.clusters[best]]
            mass = precise_heights[best] / (max(query_lambda[i], cluster_limit) + 1e-8)
            results[i] = weights * mass
        return results
