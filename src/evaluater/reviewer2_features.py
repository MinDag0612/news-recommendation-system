"""Compare abstract input and alternative HDBSCAN clustering on MIND Dev."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluater.reviewer2_experiments import (
    ALPHA, METRICS, impressions, load_representations, ranking_metrics, scores,
)


def encode_text_variants(news_path, news_index, output, device):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    titles = [""] * len(news_index)
    documents = [""] * len(news_index)
    abstract_count = 0
    with news_path.open() as stream:
        for news_id, _, _, title, abstract, *_ in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            if news_id in news_index:
                abstract_count += bool(abstract.strip())
                index = news_index[news_id]
                titles[index] = title
                documents[index] = f"{title} [SEP] {abstract}" if abstract.strip() else title
    if not all(titles):
        raise ValueError("Saved representations do not match the Dev news file")
    model = None
    embeddings = []
    timings = {}
    for name, texts in (("title_only", titles), ("title_abstract", documents)):
        path = output / f"{name}_{device}.npy"
        if path.exists():
            vectors = np.load(path)
        else:
            started = perf_counter()
            if model is None:
                model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
            vectors = model.encode(texts, batch_size=64, show_progress_bar=True)
            timings[name] = perf_counter() - started
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, vectors)
            temporary.replace(path)
        embeddings.append(vectors)
    return *embeddings, {"encoding_seconds": timings, "device": device,
                         "abstracts_present": abstract_count, "titles": len(titles)}


def init_topic_worker(model_path, reduced_path, directory):
    global worker_predictor, worker_embeddings, worker_output
    import joblib
    from src.evaluater.topic_membership import TopicMembership

    worker_predictor = TopicMembership(joblib.load(model_path))
    worker_embeddings = np.load(reduced_path, mmap_mode="r")
    worker_output = directory


def transform_topic_batch(start):
    values = worker_predictor.predict(worker_embeddings[start:start + 2048])
    path = worker_output / f"{start}.npy"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values)
    temporary.replace(path)
    return start


def alternative_topics(checkpoint, reduced_path, output, workers):
    from bertopic import BERTopic
    import hdbscan
    import joblib

    cluster_path = output / "hdbscan_40.joblib"
    if cluster_path.exists():
        clusterer = joblib.load(cluster_path)
        fit_seconds = None
    else:
        original = BERTopic.load(checkpoint).hdbscan_model
        started = perf_counter()
        # Keep the original effective min_samples while varying cluster size.
        clusterer = hdbscan.HDBSCAN(min_cluster_size=40, min_samples=20, metric="euclidean",
                                   cluster_selection_method="eom", prediction_data=True,
                                   core_dist_n_jobs=workers)
        clusterer.fit(original.prediction_data_.raw_data)
        fit_seconds = perf_counter() - started
        joblib.dump(clusterer, cluster_path)
        del original
    labels = clusterer.labels_
    clusters = len(np.unique(labels[labels != -1]))
    outlier_fraction = float((labels == -1).mean())
    del clusterer
    if not clusters:
        raise ValueError("Alternative HDBSCAN configuration produced no clusters")
    directory = output / "hdbscan_40_batches"
    directory.mkdir(exist_ok=True)
    starts = range(0, len(np.load(reduced_path, mmap_mode="r")), 2048)
    pending = [start for start in starts if not (directory / f"{start}.npy").exists()]
    started = perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_topic_worker,
                                 initargs=(cluster_path, reduced_path, directory)) as executor:
            for start in executor.map(transform_topic_batch, pending):
                print(f"Saved topic batch {start}", flush=True)
    vectors = np.concatenate([np.load(directory / f"{start}.npy") for start in starts])
    return vectors, {"clusters": clusters, "train_outlier_fraction": outlier_fraction,
                     "fit_seconds": fit_seconds,
                     "remaining_transform_seconds": perf_counter() - started,
                     "min_cluster_size": 40, "min_samples": 20}


def evaluate(args, index, semantic, second, name):
    norms = [np.asarray([np.linalg.norm(vector) for vector in pool]) for pool in (semantic, second)]
    coverage = dict(total=0, missing_history=0, missing_candidates_field=0)
    totals = np.zeros((2, len(METRICS)))
    count = 0
    for _, _, history, candidates, labels in impressions(args.behaviors, index, coverage):
        first = scores(semantic, norms[0], history, candidates)
        change = scores(second, norms[1], history, candidates)
        candidate_scores = change if name == "title_abstract" else ALPHA * first.astype(np.float64) + (1 - ALPHA) * change
        totals += ranking_metrics(np.stack((first, candidate_scores)), labels)
        count += 1
        if count % 100000 == 0:
            print(f"Scored {count:,} impressions for {name}", flush=True)
    if not count:
        raise ValueError("No eligible impressions")
    coverage["evaluated"] = count
    return {"coverage": coverage, "method_means": {
        method: dict(zip(METRICS, row.tolist()))
        for method, row in zip(("semantic", name), totals / count)
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("title_abstract", "hdbscan_40"))
    parser.add_argument("--news", type=Path)
    parser.add_argument("--behaviors", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dev-reduced", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.mode == "title_abstract" and not args.news:
        parser.error("title_abstract requires --news")
    if args.mode == "hdbscan_40" and not (args.checkpoint and args.dev_reduced):
        parser.error("hdbscan_40 requires --checkpoint and --dev-reduced")
    args.output.mkdir(parents=True, exist_ok=True)
    index, semantic, retained_topics = load_representations(args.vectors)
    del retained_topics
    if args.mode == "title_abstract":
        semantic, second, details = encode_text_variants(args.news, index, args.output, args.device)
    else:
        second, details = alternative_topics(args.checkpoint, args.dev_reduced, args.output, args.workers)
    if len(second) != len(index):
        raise ValueError("Feature rows do not match the retained Dev news order")
    result = evaluate(args, index, semantic, second, args.mode)
    result["feature_generation"] = details
    (args.output / f"{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
