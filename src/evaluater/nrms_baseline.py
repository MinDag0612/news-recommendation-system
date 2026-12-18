
import argparse
import json
import random
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn

from src.evaluater.reviewer2_experiments import METRICS, ranking_metrics
from src.evaluater.reviewer_protocol import batch_records, news_titles, on_holdout

TOKEN = re.compile(r"\b\w+\b")
TITLE_LENGTH = 24
HISTORY_LENGTH = 30
WIDTH = 96
NEGATIVES = 4


class AttentionPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.query = nn.Sequential(nn.Linear(WIDTH, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, features, valid):
        features, _ = self.attention(features, features, features, key_padding_mask=~valid,
                                     need_weights=False)
        logits = self.query(features).squeeze(-1).masked_fill(~valid, -torch.inf)
        return (torch.softmax(logits, dim=-1).unsqueeze(-1) * features).sum(dim=1)


class NRMS(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, WIDTH, padding_idx=0)
        self.news = AttentionPool()
        self.user = AttentionPool()
        self.dropout = nn.Dropout(0.2)

    def encode_news(self, titles):
        valid = titles != 0
        return self.news(self.dropout(self.embedding(titles)), valid)

    def forward(self, encoded_titles, histories, candidates):
        news = self.encode_news(encoded_titles)
        profiles = self.user(self.dropout(news[histories.clamp_min(0)]), histories >= 0)
        return (profiles[:, None, :] * news[candidates]).sum(dim=-1)


def tokenize(titles, vocabulary):
    matrix = np.zeros((len(titles), TITLE_LENGTH), dtype=np.int32)
    for i, title in enumerate(titles):
        ids = [vocabulary.get(word, 1) for word in TOKEN.findall(title.lower())[:TITLE_LENGTH]]
        matrix[i, :max(len(ids), 1)] = ids or [1]
    return matrix


def training_examples(path, index, cap, seed):
    rng = random.Random(seed)
    reservoir = []
    eligible = 0
    with path.open() as stream:
        for line in stream:
            _, _, _, history, candidates = line.rstrip("\r\n").split("\t")
            if not history:
                continue
            history_ids = [index[item] for item in history.split()[-HISTORY_LENGTH:] if item in index]
            if not history_ids:
                continue
            pairs = [token.rsplit("-", 1) for token in candidates.split()]
            positives = [index[item] for item, label in pairs if label == "1" and item in index]
            negatives = [index[item] for item, label in pairs if label == "0" and item in index]
            if not positives or not negatives:
                continue
            eligible += 1
            target = len(reservoir) if len(reservoir) < cap else rng.randrange(eligible)
            if target >= cap:
                continue
            chosen = rng.sample(negatives, NEGATIVES) if len(negatives) >= NEGATIVES else rng.choices(negatives,k=NEGATIVES)
            example = (history_ids, [rng.choice(positives), *chosen])
            if target == len(reservoir):
                reservoir.append(example)
            else:
                reservoir[target] = example
    if not reservoir:
        raise ValueError("No Train impression has usable history and positive and negative candidates")
    return reservoir, eligible


def pad_histories(histories):
    matrix = np.full((len(histories), HISTORY_LENGTH), -1, dtype=np.int32)
    for row, history in zip(matrix, histories):
        ids = history[-HISTORY_LENGTH:]
        row[:len(ids)] = ids
    return matrix


def train(model, examples, matrix, device, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = np.random.default_rng(args.seed)
    losses = []
    started = perf_counter()
    for epoch in range(args.epochs):
        indices = rng.permutation(len(examples))
        total = 0.0
        for start in range(0, len(indices), args.batch_size):
            records = [examples[i] for i in indices[start:start + args.batch_size]]
            histories = pad_histories([x[0] for x in records])
            candidates = np.asarray([x[1] for x in records], dtype=np.int32)
            ids = np.unique(np.concatenate((histories[histories >= 0], candidates.ravel())))
            mapped = np.searchsorted(ids, histories)
            mapped[histories < 0] = -1
            logits = model(torch.as_tensor(matrix[ids], device=device),
                           torch.as_tensor(mapped, device=device),
                           torch.as_tensor(np.searchsorted(ids, candidates), device=device))
            target = torch.zeros(len(records), device=device, dtype=torch.long)
            loss = nn.functional.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach().item()) * len(records)
            if start and start % (args.batch_size * 100) == 0:
                print(f"Epoch {epoch + 1}: {start:,}/{len(indices):,} training impressions", flush=True)
        losses.append(total / len(examples))
        print(f"Epoch {epoch + 1}: loss={losses[-1]:.6f}", flush=True)
    return losses, perf_counter() - started


@torch.inference_mode()
def evaluate(model, args, encoded_dev, index, device, on_impression=None):
    model.eval()
    vectors = torch.cat([model.encode_news(torch.as_tensor(batch, device=device)).cpu()
                         for batch in np.array_split(encoded_dev, (len(encoded_dev)+511)//512)]).numpy()
    totals = {name: np.zeros(len(METRICS)) for name in ("full","warm","cold","holdout")}
    counts = dict.fromkeys(totals, 0)
    with args.dev_behaviors.open() as stream:
        while lines := list(islice(stream, 1024)):
            records = list(batch_records(lines, index))
            warm = [record for record in records if record[2]]
            profiles = []
            for start in range(0, len(warm), args.batch_size * 2):
                histories = pad_histories([record[2] for record in warm[start:start + args.batch_size * 2]])
                features = torch.as_tensor(vectors[histories.clip(min=0)], device=device)
                valid = torch.as_tensor(histories >= 0, device=device)
                profiles.extend(model.user(features, valid).cpu().numpy())
            warm_profiles = iter(profiles)
            for impression, user, history, candidates, labels in records:
                scores = vectors[candidates] @ next(warm_profiles) if history else np.zeros(len(candidates))
                metric = ranking_metrics(scores[None, :], labels)[0]
                if on_impression is not None:
                    on_impression(impression, user, metric)
                cohorts = ["full", "warm" if history else "cold"]
                if on_holdout(user):
                    cohorts.append("holdout")
                for cohort in cohorts:
                    totals[cohort] += metric
                    counts[cohort] += 1
            if counts["full"] % 51200 == 0:
                print(f"Scored {counts['full']:,} Dev impressions", flush=True)
    return {name: {"impressions": counts[name], **dict(zip(METRICS, totals[name]/counts[name]))}
            for name in totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train-news", "train-behaviors", "dev-news", "dev-behaviors", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--train-cap", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu","mps","cuda"))
    args = parser.parse_args()
    if min(args.train_cap, args.epochs, args.batch_size) < 1:
        parser.error("Train cap, epochs, and batch size must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    train_titles = news_titles(args.train_news)
    dev_titles = news_titles(args.dev_news)
    word_counts = Counter(word for title in train_titles.values() for word in TOKEN.findall(title.lower()))
    vocabulary = {word: i for i, (word, _) in enumerate(word_counts.most_common(50000), 2)}
    train_index = {item: i for i, item in enumerate(train_titles)}
    dev_index = {item: i for i, item in enumerate(dev_titles)}
    examples, total_eligible = training_examples(args.train_behaviors, train_index, args.train_cap, args.seed)
    print(f"Training on {len(examples):,} sampled impressions from {total_eligible:,} eligible", flush=True)
    model = NRMS(len(vocabulary) + 2).to(device)
    losses, training_seconds = train(model, examples, tokenize(train_titles.values(), vocabulary), device, args)
    torch.save({"parameters": model.state_dict(), "vocabulary": vocabulary}, args.output / "nrms_checkpoint.pt")
    results = evaluate(model, args, tokenize(dev_titles.values(), vocabulary), dev_index, device)
    summary = {"method": "NRMS-style title and user self-attention", "training_impressions": len(examples),
               "eligible_training_impressions": total_eligible, "epochs": args.epochs, "seed": args.seed,
               "batch_size": args.batch_size, "device": args.device, "max_title_tokens": TITLE_LENGTH,
               "max_history_items": HISTORY_LENGTH, "sampled_negatives": NEGATIVES,
               "training_loss": losses, "training_seconds": training_seconds, "dev": results}
    (args.output / "nrms.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
