"""Run paired MIND Dev checks with a fixed set of article representations."""

import argparse
import json
import pickle
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata


METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10")
METHODS = ("semantic", "fusion", "position_weighted_fusion", "reciprocal_rank_fusion")
ALPHA = 0.75
DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def load_representations(path):
    with path.open("rb") as stream:
        vectors = pickle.load(stream)
    news_index = {news_id: i for i, news_id in enumerate(vectors)}
    semantic = np.stack([value[0] for value in vectors.values()])
    topic = np.stack([value[1] for value in vectors.values()])
    return news_index, semantic, topic


def impressions(path, news_index, coverage):
    with path.open() as stream:
        for line in stream:
            impression, user, _, history, candidates = line.rstrip("\r\n").split("\t")
            coverage["total"] += 1
            if not history.strip() or not candidates.strip():
                coverage["missing_history"] += not history.strip()
                coverage["missing_candidates_field"] += not candidates.strip()
                continue
            history_ids = [news_index[news_id] for news_id in history.split()]
            pairs = [token.rsplit("-", 1) for token in candidates.split()]
            candidate_ids = [news_index[news_id] for news_id, _ in pairs]
            labels = np.asarray([label == "1" for _, label in pairs])
            if labels.sum() == 0:
                raise ValueError(f"Impression {impression} has no clicked candidates")
            yield int(impression), user, history_ids, candidate_ids, labels


def scores(pool, norms, history, candidates, weights=None):
    history_vectors = pool[history]
    if weights is None:
        profile = np.add.accumulate(history_vectors, dtype=np.float32, axis=0)[-1] / len(history)
    else:
        profile = weights @ history_vectors
    denominator = np.linalg.norm(profile) * norms[candidates]
    if np.any(denominator == 0):
        raise ValueError("Zero vector encountered in an evaluated impression")
    return np.asarray([np.dot(profile, pool[i]) for i in candidates]) / denominator


def ranking_metrics(predictions, labels):
    labels = np.asarray(labels, dtype=bool)
    ranked = labels[np.argsort(-predictions, axis=1, kind="stable")]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    rank_numbers = np.arange(1, len(labels) + 1)
    mrr = (ranked / rank_numbers).sum(axis=1) / positives
    auc = np.zeros(len(predictions))
    if negatives:
        positive_scores = predictions[:, labels, None]
        negative_scores = predictions[:, None, ~labels]
        wins = (positive_scores > negative_scores).sum(axis=(1, 2))
        ties = (positive_scores == negative_scores).sum(axis=(1, 2))
        auc = (wins + 0.5 * ties) / (positives * negatives)
    ndcg = []
    for k in (5, 10):
        limit = min(k, len(labels))
        dcg = ranked[:, :limit] @ DISCOUNTS[:limit]
        ndcg.append(dcg / DISCOUNTS[:min(k, positives)].sum())
    return np.column_stack((auc, mrr, *ndcg))


def predict(semantic, topic, semantic_norms, topic_norms, history, candidates):
    semantic_score = scores(semantic, semantic_norms, history, candidates)
    topic_score = scores(topic, topic_norms, history, candidates)
    fusion = ALPHA * semantic_score.astype(np.float64) + (1 - ALPHA) * topic_score

    weights = np.arange(1, len(history) + 1, dtype=np.float64)
    weights /= weights.sum()
    position_score = (
        ALPHA * scores(semantic, semantic_norms, history, candidates, weights)
        + (1 - ALPHA) * scores(topic, topic_norms, history, candidates, weights)
    )
    # Average ranks preserve equal component scores before final stable ordering.
    reciprocal_score = (
        ALPHA / (60 + rankdata(-semantic_score))
        + (1 - ALPHA) / (60 + rankdata(-topic_score))
    )
    return np.stack((semantic_score, fusion, position_score, reciprocal_score))


def collect(args):
    started = perf_counter()
    index, semantic, topic = load_representations(args.vectors)
    norms = [np.asarray([np.linalg.norm(vector) for vector in pool]) for pool in (semantic, topic)]
    load_seconds = perf_counter() - started
    coverage = dict(total=0, missing_history=0, missing_candidates_field=0)
    values, impression_ids, user_ids, timing_rows = [], [], [], []
    for impression, user, history, candidates, labels in impressions(args.behaviors, index, coverage):
        if len(timing_rows) < 5000:
            timing_rows.append((history, candidates))
        predictions = predict(semantic, topic, *norms, history, candidates)
        values.append(ranking_metrics(predictions, labels))
        impression_ids.append(impression)
        user_ids.append(user)
        if len(values) % 50000 == 0:
            print(f"Scored {len(values):,} impressions", flush=True)
    if not values:
        raise ValueError("No eligible impressions")
    coverage["evaluated"] = len(values)
    ranking_seconds = measure_ranking(
        timing_rows, semantic, topic, *norms,
    )
    return {
        "metrics": np.stack(values),
        "impression_ids": np.asarray(impression_ids),
        "user_ids": np.asarray(user_ids),
        "coverage": coverage,
        "runtime": {
            "load_seconds": load_seconds,
            "article_vector_bytes": semantic.nbytes + topic.nbytes,
            "semantic_vector_bytes": semantic.nbytes,
            "topic_vector_bytes": topic.nbytes,
            "timing_impressions": len(timing_rows),
            "ranking_seconds": ranking_seconds,
            "scoring_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        },
    }


def measure_ranking(rows, semantic, topic, semantic_norms, topic_norms):
    timings = {"semantic": [], "fusion": []}
    for order in (("semantic", "fusion"), ("fusion", "semantic"), ("semantic", "fusion")):
        for method in order:
            started = perf_counter()
            for history, candidates in rows:
                similarity = scores(semantic, semantic_norms, history, candidates)
                if method == "fusion":
                    similarity = (
                        ALPHA * similarity.astype(np.float64)
                        + (1 - ALPHA) * scores(topic, topic_norms, history, candidates)
                    )
                np.argsort(-similarity, kind="stable")
            timings[method].append(perf_counter() - started)
    return {method: {"samples": samples, "median": float(np.median(samples))}
            for method, samples in timings.items()}


def bootstrap_user_clusters(values, user_ids, repeats, seed):
    """Resample users, retaining all impressions of each sampled user."""
    _, users = np.unique(user_ids, return_inverse=True)
    sample_size = int(users.max()) + 1
    counts = np.bincount(users, minlength=sample_size)
    differences = values[:, 1] - values[:, 0]
    totals = np.zeros((sample_size, len(METRICS)))
    np.add.at(totals, users, differences)
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(METRICS)))
    for i in range(repeats):
        sampled = rng.integers(sample_size, size=sample_size)
        draws[i] = totals[sampled].sum(axis=0) / counts[sampled].sum()
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "user_clusters": sample_size,
        "replicates": repeats,
        "seed": seed,
        "unit": "user",
        "interval": "pointwise percentile 95%",
        "fusion_minus_semantic": {
            metric: dict(mean=float(mean), lower=float(low), upper=float(high))
            for metric, mean, low, high in zip(METRICS, differences.mean(axis=0), lower, upper)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behaviors", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True, help="Trusted local representation pickle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        parser.error("--bootstrap-repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    result = collect(args)
    values = result.pop("metrics")
    user_ids = result.pop("user_ids")
    impression_ids = result.pop("impression_ids")
    np.savez_compressed(args.output / "per_impression.npz", metrics=values,
                        impression_ids=impression_ids, user_ids=user_ids,
                        method_names=METHODS, metric_names=METRICS)
    result["alpha"] = ALPHA
    result["method_means"] = {
        method: dict(zip(METRICS, row.tolist())) for method, row in zip(METHODS, values.mean(axis=0))
    }
    result["bootstrap"] = bootstrap_user_clusters(values, user_ids, args.bootstrap_repeats, args.bootstrap_seed)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
