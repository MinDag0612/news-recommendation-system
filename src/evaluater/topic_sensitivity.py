"""Run fixed-alpha MIND comparisons across UMAP seeds and text inputs."""

import argparse
import csv
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from time import perf_counter

import hdbscan
import joblib
import numpy as np
from umap import UMAP

from src.evaluater.reviewer2_experiments import METRICS, ranking_metrics
from src.evaluater.reviewer2_features import init_topic_worker, transform_topic_batch
from src.evaluater.reviewer_protocol import batch_records, cosine_scores, news_titles, norm_rows, on_holdout


def input_text(path, abstracts):
    if not abstracts:
        return list(news_titles(path).values())
    with path.open() as stream:
        return [f"{row[3]} [SEP] {row[4]}" if row[4].strip() else row[3]
                for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)]


def encode(args, path, output, timings):
    from sentence_transformers import SentenceTransformer

    if output.exists():
        return np.load(output, mmap_mode="r")
    started = perf_counter()
    model = SentenceTransformer("all-MiniLM-L6-v2", device=args.device)
    values = model.encode(input_text(path, args.abstracts), batch_size=64, show_progress_bar=True)
    save_array(output, values)
    timings[f"encoding_{output.stem}"] = perf_counter() - started
    return values


def save_array(path, values):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values)
    temporary.replace(path)


def train_transform(args, train_semantic, dev_semantic, timings):
    out = args.output
    model_path, dev_path = out / "hdbscan.joblib", out / "umap_dev.npy"
    train_path = out / "umap_train.npy"
    if not (train_path.exists() and dev_path.exists()):
        reducer = UMAP(n_neighbors=args.neighbors, n_components=5, min_dist=0.0, metric="cosine",
                       n_jobs=1, random_state=args.seed, low_memory=True)
        started = perf_counter()
        train_reduced = reducer.fit_transform(train_semantic)
        timings["umap_fit"] = perf_counter() - started
        started = perf_counter()
        dev_reduced = reducer.transform(dev_semantic)
        timings["umap_dev"] = perf_counter() - started
        save_array(train_path, train_reduced)
        save_array(dev_path, dev_reduced)
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        started = perf_counter()
        model = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=20, metric="euclidean",
                                cluster_selection_method="eom", prediction_data=True,
                                core_dist_n_jobs=args.workers).fit(np.load(train_path))
        timings["hdbscan_fit"] = perf_counter() - started
        temporary = model_path.with_suffix(".tmp")
        joblib.dump(model, temporary)
        temporary.replace(model_path)

    labels = model.labels_
    topics = len(set(labels) - {-1})
    if topics == 0:
        raise ValueError("HDBSCAN produced no clusters")
    outliers = float((labels == -1).mean())
    save_array(out / "train_labels.npy", labels)
    del model
    directory = out / "topic_batches"
    directory.mkdir(exist_ok=True)
    starts = range(0, len(dev_semantic), 2048)
    pending = [start for start in starts if not (directory / f"{start}.npy").exists()]
    if pending:
        started = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_topic_worker,
                                 initargs=(model_path, dev_path, directory)) as pool:
            for start in pool.map(transform_topic_batch, pending):
                print(f"Completed topic batch {start}", flush=True)
        timings["membership_pending_batches"] = perf_counter() - started
    values = np.concatenate([np.load(directory / f"{start}.npy") for start in starts])
    return values, topics, outliers


def evaluate(args, semantic, topic):
    dev_titles = news_titles(args.dev_news)
    index = {item: i for i, item in enumerate(dev_titles)}
    sem_norm, topic_norm = norm_rows(semantic), norm_rows(topic)
    cohorts = ("full", "warm", "cold", "holdout")
    totals = {name: np.zeros((2, len(METRICS))) for name in cohorts}
    counts = dict.fromkeys(cohorts, 0)
    started = perf_counter()
    with args.behaviors.open() as stream:
        while lines := list(islice(stream, 1024)):
            for _, user, history, candidates, labels in batch_records(lines, index):
                sem = np.zeros(len(candidates))
                top = np.zeros(len(candidates))
                if history:
                    sem = cosine_scores(semantic, sem_norm, history, candidates)
                    top = cosine_scores(topic, topic_norm, history, candidates)
                metric = ranking_metrics(np.stack((sem, args.alpha * sem + (1 - args.alpha) * top)), labels)
                names = ["full", "warm" if history else "cold"]
                if on_holdout(user):
                    names.append("holdout")
                for name in names:
                    totals[name] += metric
                    counts[name] += 1
    return {
        name: {"impressions": counts[name],
               "semantic": dict(zip(METRICS, row[0] / counts[name])),
               "fusion": dict(zip(METRICS, row[1] / counts[name]))}
        for name, row in totals.items() if counts[name]
    }, perf_counter() - started


def main():
    wall_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-news", "dev-news", "behaviors", "train-semantic", "dev-semantic", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu"))
    parser.add_argument("--abstracts", action="store_true")
    parser.add_argument("--export-vectors", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(seed=args.seed, neighbors=args.neighbors, alpha=args.alpha, abstracts=args.abstracts,
                  device=args.device, workers=args.workers)
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory already contains a different configuration")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    timing_path = args.output / "timings.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    fresh = not any(path.exists() for path in (
        args.train_semantic, args.dev_semantic, args.output / "hdbscan.joblib",
        args.output / "umap_train.npy", args.output / "umap_dev.npy"
    ))
    train_values = encode(args, args.train_news, args.train_semantic, timings)
    dev_values = encode(args, args.dev_news, args.dev_semantic, timings)
    topic, topics, outlier_fraction = train_transform(args, train_values, dev_values, timings)
    if args.export_vectors:
        news_ids = news_titles(args.dev_news)
        if len(news_ids) != len(dev_values) or len(dev_values) != len(topic):
            raise ValueError("The encoded and topic rows must align with Dev news IDs")
        args.export_vectors.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.export_vectors.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(dict(zip(news_ids, zip(dev_values, topic))), stream,
                        protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(args.export_vectors)
    result, elapsed = evaluate(args, dev_values, topic)
    timings["evaluation_including_ranking_and_metrics"] = elapsed
    if fresh:
        timings["end_to_end_wall_seconds"] = perf_counter() - wall_start
    timing_path.write_text(json.dumps(timings, indent=2) + "\n")
    summary = dict(config=config, topic_count=topics, train_outlier_fraction=outlier_fraction,
                   timings=timings, cohorts=result)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
