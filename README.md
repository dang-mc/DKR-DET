# DKR-Det

DKR-Det is a deployment-time object detection adaptation framework based on a dynamic Drift Knowledge Bank. The RT-DETRv2 source detector remains frozen. DKR-Det initializes low-rank drift knowledge and Knowledge Routers during warm-up; during online testing, only the Router MLPs receive gradient updates, while bank states are maintained by non-gradient rules.

Two variants are provided:

- **DKR-Det-U:** frozen-source pseudo-label warm-up.
- **DKR-Det-S:** ground-truth warm-up.

## Main Method

- Backbone: RT-DETRv2-R50VD
- Method entry: `tools/run_paper_protocol.py`
- U config: `configs/DKR-Det-U.yaml`
- S config: `configs/DKR-Det-S.yaml`
- Paper contract: `PAPER_IMPLEMENTATION_CONTRACT.yaml`

## Environment

```bash
pip install -r requirements.txt
```

Python 3.10+, PyTorch, and CUDA are recommended.

## Consistency Check

```bash
python tools/audit_paper_consistency.py --json
python -m unittest discover -s tests -v
sha256sum -c SHA256SUMS
```

## Dataset Bucket Entries

Generate candidate tags for one dataset:

```bash
python tools/make_candidate_tags.py --dataset ua_detrac \
  --ann /DATA/ua.json \
  --metadata /DATA/official_sequence_weather.csv \
  --out /WORK/ua_tags.csv
```

Supported dataset names:

- `coco_env`
- `bdd100k`
- `visdrone`
- `ua_detrac`

Build the evaluation and warm-up buckets:

```bash
python tools/build_paper_buckets.py --dataset ua_detrac \
  --eval-ann /DATA/ua_eval.json --eval-tags /WORK/ua_eval_tags.csv \
  --warmup-ann /DATA/ua_warmup.json --warmup-tags /WORK/ua_warmup_tags.csv \
  --out /WORK/ua_buckets
```

The builder creates 500 evaluation images and 180 disjoint warm-up images per bucket using bucket seed 2026.

## Formal Evaluation Entry

Print the DKR-Det-U command without running it:

```bash
python tools/run_paper_protocol.py --variant U --dataset ua_detrac \
  --bucket-dir /WORK/ua_buckets \
  --eval-image-root /DATA/ua_test_images \
  --warmup-image-root /DATA/ua_warmup_images \
  --model-id /MODELS/rtdetr_v2_r50vd \
  --output /WORK/runs --seed 42 --dry-run
```

Run DKR-Det-U:

```bash
python tools/run_paper_protocol.py --variant U --dataset ua_detrac \
  --bucket-dir /WORK/ua_buckets \
  --eval-image-root /DATA/ua_test_images \
  --warmup-image-root /DATA/ua_warmup_images \
  --model-id /MODELS/rtdetr_v2_r50vd \
  --output /WORK/runs --seed 42
```

Run DKR-Det-S by changing `--variant U` to `--variant S`.

Formal experiments use seeds `42`, `1024`, and `2026`. The same seed-2026 bucket manifests are used for all three runs. UA-DETRAC automatically runs seven continual rounds without resetting the adaptation state.

## Output

Each run saves:

- resolved configuration;
- commands and provenance;
- source checkpoint and configuration hashes;
- warm-up checkpoint and diagnostics;
- per-bucket and per-round evaluation summaries.

For exact numerical reproduction, publish the fixed bucket manifests, source checkpoint hash, and outputs from all three seeds with the code release.
