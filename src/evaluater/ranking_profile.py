"""Measure each ranking method in a separate process with matching impressions."""

import argparse
import json
import pickle
import resource
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluater.reviewer_protocol import batch_records, cosine_scores, norm_rows


def export_arrays(path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as stream:
        vectors = pickle.load(stream)
    (directory / "news_ids.json").write_text(json.dumps(list(vectors)))
    for i, channel in enumerate(("semantic", "topic")):
        np.save(directory / f"{channel}.npy", np.stack([value[i] for value in vectors.values()]))


def benchmark(args):
    index = {item: i for i, item in enumerate(json.loads((args.arrays / "news_ids.json").read_text()))}
    start = perf_counter()
    names = ("semantic", "topic") if args.method == "fusion" else ("semantic",)
    channels = tuple(np.load(args.arrays / f"{name}.npy") for name in names)
    normalized = tuple(norm_rows(channel) for channel in channels)
    load = perf_counter() - start
    with args.behaviors.open() as stream:
        records = list(batch_records(islice(stream, args.impressions), index))
    times = []
    for _ in range(3):
        started = perf_counter()
        for _, _, history, candidates, _ in records:
            if history:
                similarity = cosine_scores(channels[0], normalized[0], history, candidates)
                if args.method == "fusion":
                    similarity = 0.75 * similarity + 0.25 * cosine_scores(
                        channels[1], normalized[1], history, candidates
                    )
                np.argsort(-similarity, kind="stable")
        times.append(perf_counter() - started)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(method=args.method, impressions=len(records), cold=sum(not x[2] for x in records),
                load_and_normalize_seconds=load, ranking_seconds=times,
                median_ranking_seconds=float(np.median(times)),
                peak_process_rss_bytes=peak * (1 if sys.platform == "darwin" else 1024),
                cached_vector_bytes=sum(vector.nbytes for vector in channels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--export-vectors", type=Path)
    parser.add_argument("--behaviors", type=Path)
    parser.add_argument("--method", choices=("semantic", "fusion"))
    parser.add_argument("--impressions", type=int, default=5000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.export_vectors:
        export_arrays(args.export_vectors, args.arrays)
    else:
        if not (args.behaviors and args.method and args.output):
            parser.error("--behaviors, --method, and --output are required to profile")
        result = benchmark(args)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
