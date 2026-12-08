# MIND Research

Project nghiên cứu hệ thống gợi ý tin tức dựa trên bộ dữ liệu [Microsoft News Dataset (MIND)](https://msnews.github.io/). Project kết hợp:

- **Semantic representation** bằng Sentence-BERT để biểu diễn ngữ nghĩa của bài viết.
- **Topic representation** bằng BERTopic để biểu diễn chủ đề.
- **User Representation Vector (URV)** để tổng hợp lịch sử đọc của người dùng.
- **Recommendation engine** để xếp hạng các bài viết ứng viên theo độ phù hợp.
- **Demo web/API** được đóng gói thành các Docker service.

## Cấu trúc project

```text
data/          Script tải dữ liệu và các tập MIND đã tải về.
demo/          Demo chạy bằng FastAPI và Docker Compose.
models/        Model BERTopic đã train/lưu trữ.
notebooks/     Notebook dùng cho phân tích dữ liệu, train và đánh giá model.
results/       Kết quả dự đoán và đánh giá.
src/           Code chính của pipeline biểu diễn và gợi ý.
vectors/       Vector biểu diễn được sinh từ dữ liệu.
```

### Các thư mục chính

- `data/download.py`: tải và giải nén các file `behaviors.tsv` và `news.tsv` của MIND-large.
- `data/primary/`: dữ liệu MIND theo các split `train_set`, `dev_set`, `test_set`.
- `src/core/`: model dữ liệu và các cấu trúc vector dùng chung.
- `src/semantic/`: tạo và huấn luyện biểu diễn semantic.
- `src/topic/`: tạo và huấn luyện biểu diễn topic bằng BERTopic.
- `src/represent/`: kết hợp các biểu diễn thành vector bài viết.
- `src/urv/`: tạo vector đại diện cho sở thích người dùng từ lịch sử đọc.
- `src/recommendation/`: sinh ứng viên và xếp hạng tin tức.
- `src/matrix/`: tạo ma trận dữ liệu phục vụ phân tích/đánh giá.
- `src/evaluater/`: đánh giá kết quả recommendation.
- `demo/semantic/`: service mã hóa semantic, mặc định cổng `8001`.
- `demo/topic/`: service mã hóa topic, mặc định cổng `8002`.
- `demo/recommend/`: service recommendation và API phục vụ demo web, mặc định cổng `8003`.
- `demo/web/`: giao diện web của demo.
- `notebooks/`: các bước thực nghiệm từ phân tích dữ liệu đến tạo prediction.

## Cài đặt môi trường

Yêu cầu Python 3.11 trở lên. Tạo virtual environment và cài dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Tải dữ liệu MIND

Script tải dữ liệu từ Hugging Face repository `yjw1029/MIND`, sau đó chỉ giữ lại hai file cần thiết là `behaviors.tsv` và `news.tsv`.

Chạy từ thư mục gốc project:

```bash
python data/download.py
```

Sau khi chạy xong, dữ liệu nằm tại:

```text
data/primary/
├── train_set/behaviors.tsv
├── train_set/news.tsv
├── dev_set/behaviors.tsv
├── dev_set/news.tsv
├── test_set/behaviors.tsv
└── test_set/news.tsv
```

## Chạy demo bằng Docker

Yêu cầu Docker và Docker Compose. Demo gồm ba service:

| Service | Cổng | Chức năng |
| --- | ---: | --- |
| `semantic` | `8001` | Mã hóa semantic bằng Sentence-BERT |
| `topic` | `8002` | Mã hóa topic bằng BERTopic |
| `recommend` | `8003` | API recommendation và giao diện web |

Trước khi chạy service `recommend`, cần chuẩn bị các artifact mà `demo/docker-compose.yml` mount vào container:

```text
data/raw/
vectors/mind_small/
models/mind_small/bertopic.pkl
demo/mind_verification.json
```

Các artifact này là dữ liệu/vector/model đã được tạo từ pipeline trong `src/` và các notebook. Nếu artifact được lưu ở vị trí khác, cập nhật volume và biến môi trường tương ứng trong `demo/docker-compose.yml`.

Build và khởi động toàn bộ demo:

```bash
docker compose -f demo/docker-compose.yml up --build
```

Mở giao diện tại [http://localhost:8003](http://localhost:8003). API documentation của service recommendation có tại [http://localhost:8003/docs](http://localhost:8003/docs).

Kiểm tra health của từng service:

```text
http://localhost:8001/semantic-health
http://localhost:8002/topic-health
http://localhost:8003/recommender-health
```

Dừng demo:

```bash
docker compose -f demo/docker-compose.yml down
```

## API chính

- `POST /semantic-encode`: tạo semantic vector cho danh sách text.
- `POST /topic-encode`: tạo topic vector từ text và semantic vector.
- `POST /recommender-recommend`: xếp hạng danh sách tin dựa trên lịch sử đọc.
- `GET /mind/metadata`: thông tin dataset và artifact đang dùng.
- `GET /mind/impressions`: lấy danh sách lượt đọc MIND.
- `POST /mind/impressions/{impression_id}/recommend`: xếp hạng ứng viên của một lượt đọc.
- `GET /mind/news`: tìm kiếm kho tin MIND.

## Ghi chú

- Dữ liệu MIND và các file model/vector có thể lớn nên được loại khỏi Git theo `.gitignore`.
- Lần chạy đầu tiên có thể mất thời gian để tải model Sentence-BERT và build dependency `hdbscan`.
- Demo sử dụng vector đã lưu để xếp hạng dữ liệu MIND; đây là demo nghiên cứu, không phải hệ thống tin tức thời gian thực.

## Revision experiments and reproducibility

The revision evaluates all **376,471 MIND Large Dev impressions**, including
11,270 with empty histories. A shared fallback assigns equal scores and
preserves the input candidate order when the history is empty. AUC gives
half credit to tied positive–negative pairs, and a cosine comparison with
a zero-norm vector yields zero. Benchmark MRR averages reciprocal ranks
across all clicks in an impression and then averages across impressions.

### Environment and inputs

Use Python 3.12. The [environment lock](reproducibility/environment.lock.txt)
and [environment metadata](reproducibility/environment.json) record the
Apple M2 run, including the cached Sentence Transformer revision. Install
the locked packages with `python -m pip install -r reproducibility/environment.lock.txt`
on a compatible platform.

Place MIND Large Train and Dev `news.tsv` and `behaviors.tsv` under
`data/primary/train_set/` and `data/primary/dev_set/`, respectively.
Use the [input checksum manifest](reproducibility/input-sha256.txt) to
verify the required local files. The dataset, checkpoints and feature
arrays require separate access. Replaying the
retained 690-topic run requires the corresponding local feature artifact.
A seeded refit produces a separate experimental run.

### Replay the full Dev comparison

Place the retained Dev feature pickle under
`vectors/primary/represent_vectors_original_config.pkl`. Each entry maps
a news ID to its semantic and topic vectors. Load this pickle only from
a trusted source.

```bash
python -m src.evaluater.reviewer_protocol \
  --train-news data/primary/train_set/news.tsv \
  --dev-news data/primary/dev_set/news.tsv \
  --behaviors data/primary/dev_set/behaviors.tsv \
  --vectors vectors/primary/represent_vectors_original_config.pkl \
  --output results/reviewer_protocol
```

This produces metrics for all impressions and the nonempty-history and
empty-history cohorts. It also fits the TF-IDF vocabulary and inverse
document frequencies on Train titles, evaluates 21 fusion weights and
runs the internal Dev holdout. BLAKE2b assigns each user to one of five
buckets. Four buckets select the weight and the fifth estimates performance
on held-out users. The adaptive variant selects one weight per history-length
bin (at most 10 items or more than 10) using the tuning users.
The holdout bootstrap uses 2,000 user-cluster resamples and seed 42.

Regenerate the tuning table and figures from the published aggregate:

```bash
python -m src.evaluater.reviewer_figures \
  reproducibility/metrics/summary.json results/reviewer_protocol/figures
```

Use `--reuse-metrics` with the replay command's output directory to
recompute the holdout report from the locally saved per-impression metrics.

### Train the NRMS-style reference

```bash
python -m src.evaluater.nrms_baseline \
  --train-news data/primary/train_set/news.tsv \
  --train-behaviors data/primary/train_set/behaviors.tsv \
  --dev-news data/primary/dev_set/news.tsv \
  --dev-behaviors data/primary/dev_set/behaviors.tsv \
  --train-cap 250000 --epochs 3 --seed 42 --device mps \
  --output results/reviewer_protocol/nrms_250k
```

The reference uses title- and history-level self-attention with additive
pooling, Train-fitted vocabulary and learned word embeddings. It uses the
same Dev scorer and empty-history fallback. The reported configuration is
specific to its 250,000-impression training budget. Use `--device cpu`
when Apple MPS is unavailable.

### Run sensitivity and cost experiments

```bash
python -m src.evaluater.topic_sensitivity --seed 42 --neighbors 15 --workers 4 \
  --train-news data/primary/train_set/news.tsv \
  --dev-news data/primary/dev_set/news.tsv \
  --behaviors data/primary/dev_set/behaviors.tsv \
  --train-semantic vectors/primary/semantic_vectors_retune.npy \
  --dev-semantic vectors/primary/dev_semantic_retune.npy \
  --output results/reviewer_protocol/sensitivity/seed_42
```

Repeat with seeds 123 and 2024, and use `--neighbors 30` at seed 42 for
the UMAP sensitivity comparison. Use a separate output directory for each
configuration. For the paired input experiment, use `--device mps` for
both runs and add `--abstracts` to the title-plus-abstract run. Supply a
different embedding cache for each input and device. The script creates
missing caches in `news.tsv` row order, times a fresh end-to-end run, and
can export replayable vectors with `--export-vectors`.

- `python -m src.evaluater.reviewer2_experiments --help` describes the
  nonempty-history pooling, reciprocal-rank fusion and paired bootstrap.
- `python -m src.evaluater.reviewer2_features --help` describes the
  semantic input comparison and the 376-cluster HDBSCAN alternative.
- `python -m src.evaluater.topic_quality --help` describes title-level
  NPMI and top-word diversity on Train.
- `python -m src.evaluater.ranking_profile --help` describes exporting
  the stored channels and measuring each method's ranking time and peak
  process RSS in a separate process.

### Published aggregate results

| Result | Files |
| --- | --- |
| Full Dev, cold-start coverage, adaptive fusion and 21-weight tuning grid | [Summary](reproducibility/metrics/summary.json), [tuning CSV](reproducibility/metrics/tuning_table.csv) |
| User-disjoint internal Dev holdout | [Paired intervals](reproducibility/metrics/holdout_ci.json) |
| Benchmark and legacy MRR conventions | [Matched rankings scored both ways](reproducibility/metrics/mrr_convention_comparison.json) |
| NRMS-style baseline | [250,000-impression training run](reproducibility/metrics/nrms_250k.json) |
| Pooling, rank fusion, title inputs and HDBSCAN | [Warm Dev ablation](reproducibility/metrics/warm_dev_ablation.json), [semantic text inputs](reproducibility/metrics/semantic_title_abstract.json), [HDBSCAN 376 topics](reproducibility/metrics/hdbscan_40.json), [topic quality](reproducibility/metrics/topic_quality.json) |
| Seeds, UMAP, two-channel abstract fusion and pipeline timing | [Seed summary](reproducibility/metrics/seed_summary.json), [configuration results](reproducibility/metrics/comparison.json) |
| Ranking time and peak RSS | [Semantic](reproducibility/metrics/profile_semantic.json), [fusion](reproducibility/metrics/profile_fusion.json) |

The aggregate files describe MIND Large Dev experiments. Historical Test
submission 897329 is documented separately in
[`evidence_leaderboard.png`](evidence_leaderboard.png) and
[`scores.json`](scores.json).
