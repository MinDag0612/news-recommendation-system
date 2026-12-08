"""Compare topic diversity and document-level NPMI on MIND Train titles."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from src.evaluater.reviewer_protocol import news_titles

TOP_WORDS = 10


def compute_quality(counts, labels):
    from bertopic.vectorizers import ClassTfidfTransformer

    if len(labels) != counts.shape[0]:
        raise ValueError("Cluster labels do not match Train news rows")
    classes, inverse = np.unique(labels, return_inverse=True)
    groups = csr_matrix((np.ones(len(labels)), (inverse, np.arange(len(labels)))),
                        shape=(len(classes), len(labels)))
    class_counts = groups @ counts
    weighted = ClassTfidfTransformer().fit_transform(class_counts).tocsr()
    words_by_topic = []
    for i, label in enumerate(classes):
        if label == -1:
            continue
        row = weighted.getrow(i)
        order = np.lexsort((row.indices, -row.data))[:TOP_WORDS]
        words_by_topic.append(row.indices[order])
    selected = np.unique(np.concatenate(words_by_topic))
    presence = counts[:, selected].copy().astype(np.int64)
    presence.data.fill(1)
    pairs = (presence.T @ presence).toarray()
    singles = np.diag(pairs)
    topic_scores = []
    for words in words_by_topic:
        indices = np.searchsorted(selected, words)
        i, j = np.triu_indices(len(indices), k=1)
        left, right = indices[i], indices[j]
        joint = pairs[left, right] / len(labels)
        baseline = singles[left] * singles[right] / len(labels)**2
        # Absent pairs receive the limiting NPMI value −1.
        scores = np.full(len(joint), -1.0)
        observed = (joint > 0) & (joint < 1)
        scores[observed] = np.log(joint[observed] / baseline[observed]) / -np.log(joint[observed])
        scores[joint == 1] = 0
        if len(scores):
            topic_scores.append(float(np.mean(scores)))
    return {"topics": len(words_by_topic), "outlier_fraction": float((labels == -1).mean()),
            "npmi_macro": float(np.mean(topic_scores)),
            "topics_with_two_or_more_words": len(topic_scores),
            "diversity": len(selected) / sum(map(len, words_by_topic)),
            "ranked_words": sum(map(len, words_by_topic))}


def main():
    from bertopic import BERTopic

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-news", "original", "alternative", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    titles = news_titles(args.train_news)
    counts = CountVectorizer(stop_words="english").fit_transform(titles.values())
    original = BERTopic.load(args.original).hdbscan_model.labels_
    alternate = joblib.load(args.alternative).labels_
    result = {"top_words": TOP_WORDS, "cooccurrence": "whole Train title",
              "train_documents": len(titles), "original": compute_quality(counts, original),
              "alternative": compute_quality(counts, alternate)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
