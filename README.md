# MIND News Recommendation

This research project ranks candidate news articles from the [Microsoft News Dataset (MIND)](https://msnews.github.io/). It combines Sentence-BERT semantic embeddings with BERTopic topic representations. The recommender pools each user's reading history into a user representation vector (URV) and ranks candidates by weighted semantic and topic similarity.

## Repository layout

```text
.
├── data/
│   ├── download.py      MIND archive downloader and extractor
│   └── primary/        Local Train, Dev and Test splits
├── demo/
│   ├── semantic/       Sentence-BERT encoding service
│   ├── topic/          BERTopic encoding service
│   ├── recommend/      Recommendation API
│   └── docker-compose.yml
├── models/             Saved models, including BERTopic checkpoints
├── notebooks/          Analysis, training, tuning, evaluation and prediction
├── reproducibility/    Published results and environment metadata
├── results/            Local predictions and evaluation outputs
├── src/
│   ├── core/           Shared data and vector structures
│   ├── semantic/       Semantic representation
│   ├── topic/          Topic representation
│   ├── represent/      Article vector construction
│   ├── urv/            User vectors from reading histories
│   ├── recommendation/ Candidate generation and ranking
│   ├── matrix/         Evaluation matrix utilities
│   └── evaluater/      Experiment and evaluation code
└── vectors/            Locally generated feature vectors
```

MIND data and large model and vector files are stored locally and excluded from Git. The first run may need to download the Sentence-BERT model and build HDBSCAN.

## Set up a local notebook environment

Use Python 3.12 for the revision experiments. From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements.txt matplotlib jupyterlab
python -m jupyter lab
```

The [environment lock](reproducibility/environment.lock.txt) and [environment metadata](reproducibility/environment.json) record the Apple M2 reference environment. Use the lock on a compatible platform when matching those package versions matters. In Jupyter or VS Code, select the kernel from `.venv` and open notebooks from the repository root or its `notebooks/` directory.

## 1. Reproduce Table 12 and Figures 7–8

To view the published tuning results without downloading data, open [04_matrix.ipynb](notebooks/04_matrix.ipynb), set `replay = False` and run all cells. The notebook reads the published aggregate and writes the figures to `results/notebooks/full_dev/published_figures/`.

To recompute the scores:

1. Obtain MIND Large Train and Dev from the [MIND download page](https://msnews.github.io/#download). Extract the files to the paths below. The Test split is used for the historical submission workflow.
2. Download the [retained 690-topic feature file](https://github.com/MinDag0612/news-recommendation-system/releases/tag/ieee-access-dev-replay) and save it as `vectors/primary/represent_vectors_original_config.pkl`. The file maps news IDs to semantic and topic vectors.
3. Open [04_matrix.ipynb](notebooks/04_matrix.ipynb), keep `replay = True`, and run all cells.

```text
data/primary/
├── train_set/
│   ├── news.tsv
│   └── behaviors.tsv
└── dev_set/
    ├── news.tsv
    └── behaviors.tsv
vectors/primary/represent_vectors_original_config.pkl
```

The [SHA-256 manifest](reproducibility/input-sha256.txt) is available for optional troubleshooting. For the report notebook, run the **Revised manuscript tuning results** section in [for_report.ipynb](notebooks/for_report.ipynb) to display the published table and figures.

Alternatively, `python data/download.py` downloads the Train, Dev and Test archives from `yjw1029/MIND` when access is available. It extracts only `news.tsv` and `behaviors.tsv` into `data/primary/train_set/`, `data/primary/dev_set/` and `data/primary/test_set/`.

### Expected replay results

The notebook evaluates 21 fusion weights from 0 to 1 in steps of 0.05 on **376,471 MIND Large Dev impressions**. It selects the weight with the highest arithmetic mean of AUC, benchmark MRR, nDCG@5 and nDCG@10.

**Best weight (α = 0.75)**

- AUC **0.634816** and MRR **0.306770**
- nDCG@5 **0.332706** and nDCG@10 **0.392736**
- Mean of the four metrics **0.416757**

Outputs are written under `results/notebooks/full_dev/`. This includes `summary.json`, `holdout_ci.json` and the following files:

- `figures/tuning_table.csv` for Table 12
- `figures/dev_metrics_by_alpha.png` for Figure 7
- `figures/dev_average_by_alpha.png` for Figure 8

The scoring protocol includes 11,270 empty-history impressions. The shared fallback assigns equal scores and preserves input candidate order for these impressions. AUC gives half credit to tied positive–negative pairs. Benchmark MRR averages the reciprocal ranks of all clicks within each impression, then averages across impressions. The internal Dev holdout selects the weight on separate tuning users and reports paired intervals using 2,000 user-cluster bootstrap resamples with seed 42.

## 2. Refit vectors or run sensitivity experiments

Open [10_fit_topic_vectors.ipynb](notebooks/10_fit_topic_vectors.ipynb) and run its setup and configuration cells before the fit. The notebook creates or reuses S-BERT embeddings, fits UMAP and HDBSCAN on Train, and exports Dev vectors and evaluation metrics to `results/notebooks/topic_refits/`.

- For seed sensitivity, run seeds 42, 123 and 2024.
- For the UMAP comparison, use seed 42 with 15 and 30 neighbors.
- For the two-channel text-input comparison, set `abstracts` to `False` and `True` in separate runs on the same device. The reference paired run used Apple MPS.

Each configuration writes its own `represent_vectors.pkl`. To tune a new fit, set `retained_vectors` in `04_matrix.ipynb` to that file and choose a separate `output` directory. A refit can change the number of topics and the resulting Dev scores.

## 3. Run ablations and measure ranking cost

Open [11_dev_ablation_and_profiling.ipynb](notebooks/11_dev_ablation_and_profiling.ipynb), run setup, and then run the experiment sections you need. Outputs go to `results/notebooks/dev_experiments/`.

- **Pooling and reciprocal-rank fusion** report Warm Dev metrics and paired bootstrap intervals.
- **Title and abstract inputs** compare semantic-only scores with and without abstracts.
- **HDBSCAN cluster size and topic quality** report the alternate clustering run, title-level NPMI and top-word diversity. Set the retained BERTopic checkpoint and Dev UMAP projection paths in the configuration cell.
- **Ranking cost** measures semantic-only and fusion ranking time and peak process memory in separate processes on the same 5,000 impressions.
- **Historical NRMS-style reference** replays the three-epoch run on 250,000 Train impressions. The notebook defaults to MPS and supports CPU.

## 4. Train NRMS and TANR on full Train in Colab

Open [NRMS](notebooks/08_nrms_full_train_colab.ipynb) or [TANR](notebooks/09_tanr_full_train_colab.ipynb) in Colab, select a GPU runtime, and place `MINDlarge_train.zip` and `MINDlarge_dev.zip` in `MyDrive/MIND`. Run the cells in order and grant access when the Drive mount prompts you.

Each notebook uses a user-disjoint split within Train to select the epoch with the highest validation MRR, with a cap of 10 epochs and early-stopping patience of two. It then refits on all eligible Train impressions for the selected number of epochs and evaluates on full Dev.

The result directories under `MyDrive/MIND/results/` contain `epoch_selection.json`, `nrms.json` or `tanr.json` after full Dev evaluation, checkpoints, logs, and GPU measurements. Keep the dataset and output paths consistent when resuming an interrupted run.

The [Kaggle TANR notebook](notebooks/09_tanr_full_train_kaggle.ipynb) runs both stages on a GPU. The reported TANR experiment completed validation and refitting in separate sessions. Validation selected epoch 9. The final session started a fresh nine-epoch refit. The published JSON includes the validation trace. For NRMS, validation selected epoch 10. Table 13 uses the GPU evaluations. Table 14 uses CPU replay of the final checkpoints on the same 75,107 holdout impressions (50,976 users), with 2,000 paired user bootstrap replicates and seed 42. The intervals are pointwise 95% percentile intervals.

### Compare the neural baselines with Fusion on the Dev holdout

Run notebook 04 in replay mode to generate `results/notebooks/full_dev/metrics.npz`. For each baseline, use the final checkpoint saved after the full-Train refit. The command scores Dev once from that checkpoint and calculates the paired Fusion-minus-baseline intervals on the same held-out users.

```bash
python -m src.evaluater.baseline_bootstrap nrms \
  --checkpoint results/colab_nrms_full/nrms_checkpoint.pt \
  --dev-news data/primary/dev_set/news.tsv \
  --dev-behaviors data/primary/dev_set/behaviors.tsv \
  --fusion-metrics results/notebooks/full_dev/metrics.npz \
  --output results/colab_nrms_full/bootstrap
```

For TANR, replace `nrms` with `tanr` as the first argument, point `--checkpoint` to the final `tanr_checkpoint.pt`, and choose a separate output directory. The command writes `holdout_bootstrap.json` and `per_impression.npz`. The [NRMS](reproducibility/metrics/nrms_holdout_ci.json) and [TANR](reproducibility/metrics/tanr_holdout_ci.json) bootstrap summaries contain the aggregate results.

## Published aggregate results

### Main MIND Large Dev results

- **Full Dev comparison, empty-history coverage and adaptive fusion.** [Summary](reproducibility/metrics/summary.json)

- **The 21-weight tuning grid used for Table 12 and Figures 7–8.** [Tuning CSV](reproducibility/metrics/tuning_table.csv)

- **Paired confidence intervals on the user-disjoint Dev holdout.** [Holdout results](reproducibility/metrics/holdout_ci.json)

- **Benchmark and legacy MRR calculated on the same rankings.** [MRR comparison](reproducibility/metrics/mrr_convention_comparison.json)

### Baselines and ablations

- **Full-Train neural baselines.** [NRMS GPU results](reproducibility/metrics/nrms_full_train.json) · [TANR GPU results](reproducibility/metrics/tanr_full_train.json). The [earlier 250,000-impression NRMS-style run](reproducibility/metrics/nrms_250k.json) is retained for reference.

- **Position-weighted pooling and reciprocal-rank fusion.** [Warm Dev ablation](reproducibility/metrics/warm_dev_ablation.json)

- **Title versus title-plus-abstract inputs.** [Semantic-only comparison](reproducibility/metrics/semantic_title_abstract.json) · [Two-channel comparison](reproducibility/metrics/comparison.json)

- **HDBSCAN cluster size and topic quality.** [376-topic experiment](reproducibility/metrics/hdbscan_40.json) · [Coherence and diversity](reproducibility/metrics/topic_quality.json)

### Sensitivity and runtime

- **UMAP seeds and neighborhood size.** [Seed summary](reproducibility/metrics/seed_summary.json) · [Configuration results and pipeline timings](reproducibility/metrics/comparison.json)

- **Ranking time and peak process memory on 5,000 Dev impressions.** [Semantic-only profile](reproducibility/metrics/profile_semantic.json) · [Fusion profile](reproducibility/metrics/profile_fusion.json)

### Historical MIND Test result

- **Official leaderboard submission 897329.** [Leaderboard evidence](evidence_leaderboard.png) · [Score export](scores.json)

## Research demo

With Docker and Docker Compose installed, place the BERTopic model at
`demo/model/bertopic` and start the services from the repository root:

```bash
docker compose -f demo/docker-compose.yml up --build
```

- **Semantic encoding** runs on port `8001` with health endpoint `/semantic-health`.
- **Topic encoding** runs on port `8002` with health endpoint `/health`.
- **Recommendation** runs on port `8003` with health endpoint `/recommender-health`.

Open the [recommendation API documentation](http://localhost:8003/docs).
Stop the demo with `docker compose -f demo/docker-compose.yml down`.

### Main API endpoints

- `POST /semantic-encode` encodes a list of texts as semantic vectors.
- `POST /topic-encode` produces topic vectors from text and semantic vectors.
- `POST /recommender-recommend` ranks candidate articles using a reading history.
