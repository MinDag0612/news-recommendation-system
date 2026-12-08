"""Evaluate MIND Dev under a common fallback and user-disjoint holdout."""

import argparse
import csv
import hashlib
import json
import pickle
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.evaluater.reviewer2_experiments import METRICS, bootstrap_user_clusters, ranking_metrics

ALPHAS = np.arange(21, dtype=np.float64) / 20
FUSION = 15


def news_titles(path):
    with path.open(encoding="utf-8") as stream:
        return {row[0]: row[3] for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)}


def norm_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)


def cosine_scores(pool, normalized, history, candidates):
    profile = np.add.accumulate(pool[history], axis=0, dtype=np.float32)[-1] / len(history)
    length = np.linalg.norm(profile)
    if not length:
        return np.zeros(len(candidates))
    return normalized[candidates] @ (profile / length)


def on_holdout(user):
    digest = hashlib.blake2b(user.encode(), digest_size=8, person=b"mind-dev-split").digest()
    return int.from_bytes(digest, "big") % 5 == 0


def batch_records(lines, news_index):
    for line in lines:
        impression, user, _, history, candidates = line.rstrip("\r\n").split("\t")
        tokens = [entry.rsplit("-", 1) for entry in candidates.split()]
        labels = np.asarray([int(label) for _, label in tokens], dtype=bool)
        if not labels.any():
            raise ValueError(f"Impression {impression} has no positive candidate")
        yield (int(impression), user, [news_index[item] for item in history.split()],
               [news_index[item] for item, _ in tokens], labels)


def lexical_predictions(lexical, records):
    offsets, history, candidates, sizes = [0], [], [], []
    for _, _, history_ids, candidate_ids, _ in records:
        history.extend(history_ids)
        candidates.extend(candidate_ids)
        offsets.append(len(history))
        sizes.append(len(candidate_ids))
    membership = csr_matrix((np.ones(len(history)), history, offsets),
                            shape=(len(records), lexical.shape[0]))
    profiles = normalize(membership @ lexical)
    rows = np.repeat(np.arange(len(records)), sizes)
    scores = np.asarray(lexical[candidates].multiply(profiles[rows]).sum(axis=1)).ravel()
    return np.split(scores, np.cumsum(sizes)[:-1])


def mean_metrics(values, mask):
    return dict(zip(METRICS, values[mask].mean(axis=0).tolist()))


def score_full_dev(args):
    with args.vectors.open("rb") as stream:
        representations = pickle.load(stream)
    dev_titles = news_titles(args.dev_news)
    index = {item: i for i, item in enumerate(dev_titles)}
    semantic = np.stack([representations[item][0] for item in dev_titles])
    topic = np.stack([representations[item][1] for item in dev_titles])
    del representations
    semantic_norm, topic_norm = norm_rows(semantic), norm_rows(topic)
    vectorizer = TfidfVectorizer()
    vectorizer.fit(news_titles(args.train_news).values())
    lexical = vectorizer.transform(dev_titles.values()).tocsr()
    ids, users, lengths, grid, tfidf = [], [], [], [], []
    with args.behaviors.open() as source:
        while lines := list(islice(source, 1024)):
            records = list(batch_records(lines, index))
            for (impression, user, history, candidates, labels), lexical_scores in zip(
                records, lexical_predictions(lexical, records)
            ):
                if history:
                    sem = cosine_scores(semantic, semantic_norm, history, candidates)
                    top = cosine_scores(topic, topic_norm, history, candidates)
                    fused = ALPHAS[:, None] * sem + (1 - ALPHAS[:, None]) * top
                    grid.append(ranking_metrics(fused, labels))
                    tfidf.append(ranking_metrics(lexical_scores[None, :], labels)[0])
                else:
                    fallback = ranking_metrics(np.zeros((1, len(candidates))), labels)[0]
                    grid.append(np.broadcast_to(fallback, (len(ALPHAS), len(METRICS))))
                    tfidf.append(fallback)
                ids.append(impression)
                users.append(user)
                lengths.append(len(history))
            if len(ids) % 51200 == 0:
                print(f"Scored {len(ids):,} impressions", flush=True)
    return np.asarray(ids), np.asarray(users), np.asarray(lengths), np.stack(grid), np.stack(tfidf)


def summarize(ids, users, lengths, grid, tfidf):
    cold = lengths == 0
    warm = ~cold
    full = np.ones(len(ids), dtype=bool)
    holdout = np.fromiter((on_holdout(user) for user in users), dtype=bool, count=len(users))
    tuning = ~holdout
    tuning_scores = grid[tuning].mean(axis=(0, 2))
    selected = int(tuning_scores.argmax())
    # Predefined two-bin rule. Choose each weight using tuning users only.
    short = lengths <= 10
    bins = [short, ~short]
    adaptive_indices = [int(grid[mask & tuning & warm].mean(axis=(0, 2)).argmax()) for mask in bins]
    adaptive = grid[np.arange(len(ids)), np.where(short, *adaptive_indices)]

    cohorts = {}
    for name, cohort in (("full", full), ("warm", warm), ("cold", cold)):
        cohorts[name] = {
            "impressions": int(cohort.sum()),
            "tfidf": mean_metrics(tfidf, cohort),
            "semantic": mean_metrics(grid[:, -1], cohort),
            "fusion_075": mean_metrics(grid[:, FUSION], cohort),
        }
    return {
        "cohorts": cohorts,
        "fallback": "All scores equal; stable input candidate order for every method.",
        "zero_vector": "Zero cosine for a zero profile or candidate vector.",
        "holdout": {
            "split": "BLAKE2b user bucket 0 of 5; other four buckets tune.",
            "tuning_impressions": int(tuning.sum()),
            "holdout_impressions": int(holdout.sum()),
            "tuning_users": len(set(users[tuning])),
            "holdout_users": len(set(users[holdout])),
            "selected_alpha": float(ALPHAS[selected]),
            "adaptive": {"short_history_max": 10, "alphas": ALPHAS[adaptive_indices].tolist()},
            "semantic": mean_metrics(grid[:, -1], holdout),
            "tfidf": mean_metrics(tfidf, holdout),
            "fusion": mean_metrics(grid[:, selected], holdout),
            "adaptive_fusion": mean_metrics(adaptive, holdout),
        },
        "full_dev_grid": [
            {"alpha": float(alpha), **mean_metrics(grid[:, i], full)} for i, alpha in enumerate(ALPHAS)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vectors", "behaviors", "train-news", "dev-news"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-metrics", action="store_true")
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        parser.error("--bootstrap-repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.npz"
    if args.reuse_metrics:
        with np.load(metrics_path) as cached:
            ids, users, lengths, grid, tfidf = (cached[key] for key in (
                "impression_ids", "user_ids", "history_lengths", "grid", "tfidf"
            ))
    else:
        if not all((args.vectors, args.behaviors, args.train_news, args.dev_news)):
            parser.error("Fresh scoring requires --vectors, --behaviors, --train-news and --dev-news")
        ids, users, lengths, grid, tfidf = score_full_dev(args)
        np.savez_compressed(metrics_path, impression_ids=ids, user_ids=users,
                            history_lengths=lengths, alphas=ALPHAS, grid=grid, tfidf=tfidf)
    summary = summarize(ids, users, lengths, grid, tfidf)
    holdout = np.fromiter((on_holdout(user) for user in users), dtype=bool, count=len(users))
    alpha = summary["holdout"]["selected_alpha"]
    alpha_index = int(np.flatnonzero(np.isclose(ALPHAS, alpha))[0])
    paired = np.stack((grid[holdout, -1], grid[holdout, alpha_index]), axis=1)
    uncertainty = bootstrap_user_clusters(paired, users[holdout], args.bootstrap_repeats, args.bootstrap_seed)
    (args.output / "holdout_ci.json").write_text(json.dumps({
        "selected_alpha": alpha, "holdout_impressions": int(holdout.sum()), "bootstrap": uncertainty
    }, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "full_dev_grid"}, indent=2))


if __name__ == "__main__":
    main()
