"""Run DKR-Det-U/S with disjoint manifests and a recorded backend configuration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("encoder", "decoder", "class", "box")


def entries(summary: Path, expected: int):
    with summary.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r["bucket"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate buckets in {summary}")
    images = set()
    for row in rows:
        path = Path(row["json_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text())
        ids = [int(im["id"]) for im in data["images"]]
        names = [im["file_name"] for im in data["images"]]
        if len(ids) != expected or len(set(ids)) != expected or len(set(names)) != expected:
            raise ValueError(f"{path}: expected {expected} unique images")
        if images.intersection(names):
            raise ValueError(f"{path}: duplicate image across buckets")
        images.update(names)
        if int(row["images"]) != expected:
            raise ValueError(f"{summary}: incorrect count for {row['bucket']}")
    return rows, images


def strip_gt(summary: Path, out: Path, expected: int = 180):
    out.mkdir(parents=True, exist_ok=True)
    rows, _ = entries(summary, expected)
    clean = []
    for row in rows:
        data = json.loads(Path(row["json_path"]).read_text())
        data["annotations"] = []
        path = (out / f"{row['bucket']}.json").resolve()
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        clean.append({**row, "json_path": str(path)})
    output = out / "warmup_unlabeled.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("bucket", "dimension", "json_path", "images"))
        writer.writeheader(); writer.writerows(clean)
    return output


def prepare_config(template: Path, variant: str, model: str, output: Path):
    cfg = yaml.safe_load(template.read_text())
    cfg.update({
        "method_name": f"DKR-Det-{variant}", "model_id": model,
        "image_size": 512, "threshold": 0.02,
        "warmup_use_gt": variant == "S",
        "stream_v6_supervised_warmup": variant == "S",
        "stream_v6_pseudo_warmup": variant == "U",
        "warmup_images_per_bucket": 180,
        "stream_v4_router_temperature": 0.28,
        "stream_v2_router_temperature": 0.28,
        "stream_v4_router_topk": 0,
        "stream_v254_quality_router_topk_enabled": False,
        "stream_v6_trainable_delta_rank": 20,
        "stream_v4_total_max_experts": 20,
        "stream_v15_stage_min_experts": 5,
        "stream_v6_warmup_lr": 5e-5,
        "warmup_cls_weight": 1.0,
        "warmup_box_weight": 5.0,
        "warmup_giou_weight": 2.0,
        "warmup_stability_weight": 0.20,
        "warmup_stability_source_weight": 1.0,
        "warmup_stability_router_entropy_weight": 0.02,
        "warmup_stability_parameter_shift_weight": 0.0025,
        "stream_v6_warmup_teacher_weight": 0.20,
        "eftp_teacher_kl_weight": 0.0,
        "stream_v8_unmatched_score_weight": 0.0,
        "stream_v8_count_loss_weight": 0.0,
        "stream_v19_source_domain_weight": 0.0,
        "stream_v13_router_feedback_weight": 0.0,
        "warmup_pseudo_label_smoothing": 0.0,
        "stream_v270_online_router_train_enabled": True,
        "stream_v270_online_router_lr": 5e-7,
        "stream_v270_online_router_update_every": 12,
        "stream_v270_online_router_grad_clip": 0.1,
        "stream_v270_online_router_min_quality": 0.32,
        "stream_v116_write_min_quality": 0.28,
        "stream_v440_router_confident_topk": 3,
        "stream_v440_router_uncertain_topk": 4,
        "weight_decay": 0.01, "grad_clip": 1.0,
    })
    for stage in STAGES:
        cfg[f"stream_v15_{stage}_max_experts"] = 5
        cfg[f"stream_v66_warmup_{stage}_experts"] = 5
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def _run(command: list[str], log: Path, dry_run: bool):
    with log.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND " + shlex.join(command) + "\n")
        handle.flush()
        print(shlex.join(command), flush=True)
        if not dry_run:
            subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def verify_warmup(job: Path, checkpoint: Path):
    import torch
    summary = json.loads((job / "warmup" / "summary.json").read_text())
    if int(summary["steps"]) != 1400 or float(summary["parameter_update_norm"]) <= 0:
        raise RuntimeError(f"Warm-up did not complete 1400 effective updates: {summary}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    banks = payload["stream_v6_state"].get("v15_stage_banks", {})
    counts = {stage: len(banks.get(stage, [])) for stage in STAGES}
    if counts != {stage: 5 for stage in STAGES}:
        raise RuntimeError(f"Warm-up bank does not have five units per position: {counts}")


def verify_protocol(directory: Path, dataset: str, seed: int):
    path = directory / "protocol.json"
    payload = json.loads(path.read_text())
    if (payload.get("dataset") != dataset or payload.get("seed") != seed or
            payload.get("evaluation_per_bucket") != 500 or
            payload.get("warmup_per_bucket") != 180 or payload.get("overlap") != 0):
        raise ValueError(f"{path}: incompatible protocol")


def model_fingerprint(model: str):
    path = Path(model)
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("U", "S"), required=True)
    parser.add_argument("--dataset", choices=("coco_env", "bdd100k", "visdrone", "ua_detrac"), required=True)
    parser.add_argument("--bucket-dir", required=True, type=Path)
    parser.add_argument("--warmup-bucket-dir", type=Path, help="Use COCO-Env only for zero-shot VisDrone")
    parser.add_argument("--eval-image-root", required=True, type=Path)
    parser.add_argument("--warmup-image-root", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 1024, 2026), default=2026,
                        help="Experiment seed. The bucket sampling seed remains fixed at 2026.")
    parser.add_argument("--bucket-seed", type=int, choices=(2026,), default=2026,
                        help="Appendix A fixes data-bucket sampling to seed 2026.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.warmup_bucket_dir and args.dataset != "visdrone":
        parser.error("Cross-dataset warm-up is reserved for zero-shot VisDrone")
    if not args.eval_image_root.is_dir() or not args.warmup_image_root.is_dir():
        parser.error("Evaluation and warm-up image roots must exist")
    eval_summary = (args.bucket_dir / "evaluation.csv").resolve()
    warm_dir = args.warmup_bucket_dir or args.bucket_dir
    warm_summary = (warm_dir / "warmup.csv").resolve()
    verify_protocol(args.bucket_dir, args.dataset, args.bucket_seed)
    verify_protocol(warm_dir, "coco_env" if args.warmup_bucket_dir else args.dataset, args.bucket_seed)
    erows, eval_images = entries(eval_summary, 500)
    wrows, warm_images = entries(warm_summary, 180)
    if not args.warmup_bucket_dir and {r["bucket"] for r in erows} != {r["bucket"] for r in wrows}:
        raise ValueError("Evaluation and warm-up buckets differ")
    if eval_images & warm_images:
        raise ValueError("Warm-up and evaluation overlap")
    for rows, root in ((erows, args.eval_image_root), (wrows, args.warmup_image_root)):
        for row in rows:
            for im in json.loads(Path(row["json_path"]).read_text())["images"]:
                if not (root / im["file_name"]).is_file():
                    raise FileNotFoundError(root / im["file_name"])
    job = args.output.resolve() / f"{args.dataset}_{args.variant}_seed{args.seed}"
    job.mkdir(parents=True, exist_ok=True)
    if args.variant == "U":
        warm_summary = strip_gt(warm_summary, job / "unlabeled_warmup")
    config_path = job / "config.yaml"
    cfg = prepare_config(ROOT / "configs" / f"DKR-Det-{args.variant}.yaml", args.variant, args.model_id, config_path)
    checkpoint = job / "warmup.pth"
    train = [sys.executable, "-u", "tools/train_stream_v6_warmup.py",
             "--config", str(config_path), "--bucket-summary", str(warm_summary),
             "--image-root", str(args.warmup_image_root.resolve()), "--output-dir", str(job / "warmup"),
             "--save-path", str(checkpoint), "--epochs", "10", "--max-steps", "1400",
             "--max-images-per-bucket", "180", "--rank", "20", "--lr", "5e-5",
             "--ffn-scope", "full", "--delta-scale", str(cfg["stream_v6_trainable_delta_scale"]),
             "--image-size", "512", "--threshold", "0.02", "--drift-types", "clean",
             "--seed", str(args.seed)]
    rounds = 7 if args.dataset == "ua_detrac" else 1
    evaluate = [sys.executable, "-u", "tools/eval_external_coco_detector.py",
                "--config", str(config_path), "--bucket-summary", str(eval_summary),
                "--image-root", str(args.eval_image_root.resolve()),
                "--output-dir", str(job / "evaluation"), "--detector", "rtdetrv2_stream_v15",
                "--method-name", f"DKR-Det-{args.variant}", "--stream-v6-warmup-checkpoint", str(checkpoint),
                "--paper-test-then-update",
                "--paper-final-threshold", "0.05",
                "--warmup-images-per-bucket", "0", "--repeat-rounds", str(rounds),
                "--record-rounds", "1,3,5,7" if rounds == 7 else "1",
                "--stream-order", "bucket", "--seed", str(args.seed)]
    provenance = {"variant": args.variant, "dataset": args.dataset,
                  "experiment_seed": args.seed, "bucket_seed": args.bucket_seed,
                  "evaluation_summary": str(eval_summary), "warmup_summary": str(warm_summary),
                  "evaluation_count": len(eval_images), "warmup_count": len(warm_images),
                  "rounds": rounds, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  "source_model": args.model_id, "source_model_sha256": model_fingerprint(args.model_id),
                  "zero_shot": bool(args.warmup_bucket_dir)}
    (job / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    log = job / "commands.log"
    _run(train, log, args.dry_run)
    if not args.dry_run:
        verify_warmup(job, checkpoint)
    _run(evaluate, log, args.dry_run)
    print(job)


if __name__ == "__main__":
    main()
