"""Score a final NRMS or TANR checkpoint and compare it with Fusion on Dev holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.evaluater.nrms_baseline import NRMS, evaluate, tokenize
from src.evaluater.reviewer2_experiments import bootstrap_user_clusters
from src.evaluater.reviewer_protocol import news_titles, on_holdout


class AdditivePool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(width, 200), nn.Tanh(), nn.Linear(200, 1))

    def forward(self, values, mask):
        logits = self.attention(values).squeeze(-1).masked_fill(~mask, -torch.inf)
        return (logits.softmax(dim=1).unsqueeze(-1) * values).sum(dim=1)


class TANRCheckpointModel(nn.Module):
    """Inference layers matching the TANR training notebook's checkpoint."""

    def __init__(self, vocabulary_size, category_count):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 300, padding_idx=0)
        self.cnn = nn.Conv1d(300, 400, kernel_size=3, padding=1)
        self.news = AdditivePool(400)
        self.user = AdditivePool(400)
        self.topic = nn.Linear(400, category_count)

    def encode_news(self, tokens):
        embeddings = self.embedding(tokens).transpose(1, 2)
        states = self.cnn(embeddings).relu().transpose(1, 2)
        return self.news(states, tokens != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=("nrms", "tanr"))
    for name in ("checkpoint", "dev-news", "dev-behaviors", "fusion-metrics", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    parameters = state["parameters"]
    vocabulary = state["vocabulary"]
    if state.get("selected_epoch") != len(state.get("refit", [])) or not state.get("refit"):
        parser.error("Provide the checkpoint from the completed full-Train refit")
    vocabulary_size = parameters["embedding.weight"].shape[0]
    if args.baseline == "nrms":
        model = NRMS(vocabulary_size)
    else:
        model = TANRCheckpointModel(vocabulary_size, parameters["topic.weight"].shape[0])
    model.load_state_dict(parameters)
    device = torch.device(args.device)
    model.to(device)

    titles = news_titles(args.dev_news)
    index = {item: i for i, item in enumerate(titles)}
    rows = []
    aggregate = evaluate(model, args, tokenize(titles.values(), vocabulary), index, device,
                         lambda impression, user, metrics: rows.append((impression, user, metrics)))
    impression_ids, user_ids, metrics = map(np.asarray, zip(*rows))
    with np.load(args.fusion_metrics) as fusion:
        if not (np.array_equal(impression_ids, fusion["impression_ids"]) and
                np.array_equal(user_ids, fusion["user_ids"])):
            raise ValueError("Baseline and Fusion Dev impressions or users do not match")
        alpha = np.flatnonzero(np.isclose(fusion["alphas"], 0.75)).item()
        holdout = np.array([on_holdout(user) for user in user_ids])
        values = np.stack((metrics[holdout], fusion["grid"][holdout, alpha]), axis=1)
    bootstrap = bootstrap_user_clusters(values, user_ids[holdout], repeats=2000, seed=42)
    bootstrap["fusion_minus_baseline"] = bootstrap.pop("fusion_minus_semantic")
    result = {
        "baseline": args.baseline,
        "inference_device": str(device),
        "selected_epoch": state["selected_epoch"],
        "selected_alpha": 0.75,
        "holdout_impressions": int(holdout.sum()),
        "baseline_dev": aggregate,
        "bootstrap": bootstrap,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "per_impression.npz", impression_ids=impression_ids,
                        user_ids=user_ids, metrics=metrics)
    (args.output / "holdout_bootstrap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
