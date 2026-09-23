"""Build disjoint, fixed primary drift buckets from auditable candidate tags.

Candidate CSV columns: image_id,bucket,evidence. Multiple rows per image are
allowed. The first matching bucket in PAPER_BUCKETS wins. No backfilling from
unrelated images is permitted (except an explicit BDD fog/overcast tag).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

PAPER_BUCKETS = {
    "coco_env": ("rainy", "snowy", "fog_haze", "dusk", "night"),
    "bdd100k": ("rainy", "snowy", "fog", "night", "complex", "small"),
    "visdrone": ("high_altitude", "low_altitude", "blur", "shadow", "urban", "rural"),
    "ua_detrac": ("sunny", "cloudy", "rainy", "night"),
}
PRIORITY = {
    "coco_env": ("dusk", "fog_haze", "rainy", "snowy", "night"),
    "bdd100k": ("rainy", "snowy", "fog", "night", "complex", "small"),
    "visdrone": ("blur", "shadow", "high_altitude", "low_altitude", "rural", "urban"),
    "ua_detrac": ("sunny", "cloudy", "rainy", "night"),
}
COCO_TO_BDD10 = {1: 0, 2: 7, 3: 2, 4: 6, 6: 4, 7: 5, 8: 3, 10: 8, 13: 9}
BDD10_NAMES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle",
               "bicycle", "traffic_light", "traffic_sign")


def read_candidates(path: Path, valid_ids: set[int], buckets: tuple[str, ...]):
    tags: dict[int, set[str]] = defaultdict(set)
    evidence: dict[int, dict[str, str]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        if not {"image_id", "bucket", "evidence"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: expected image_id,bucket,evidence")
        for row in rows:
            image_id, bucket = int(row["image_id"]), row["bucket"].strip().lower()
            if image_id not in valid_ids:
                raise ValueError(f"{path}: unknown image_id {image_id}")
            if bucket not in buckets and not ("fog" in buckets and bucket == "overcast"):
                raise ValueError(f"{path}: unknown bucket {bucket}")
            if not row["evidence"].strip():
                raise ValueError(f"{path}: missing evidence for image {image_id}")
            tags[image_id].add(bucket)
            evidence[image_id][bucket] = row["evidence"]
    return tags, evidence


def primary(tags: dict[int, set[str]], order: tuple[str, ...]):
    groups: dict[str, list[int]] = {name: [] for name in order}
    for image_id, labels in tags.items():
        for bucket in order:
            if bucket in labels or (bucket == "fog" and "overcast" in labels):
                groups[bucket].append(image_id)
                break
    return groups


def take(pool: list[int], count: int, seed: int, dataset: str, split: str, bucket: str):
    if len(pool) < count:
        raise ValueError(f"{dataset}/{split}/{bucket}: {len(pool)} eligible images; {count} required. "
                         "Supply more source data or revise documented candidate rules; no unrelated backfill is allowed.")
    salt = int(hashlib.sha256(f"{seed}:{dataset}:{split}:{bucket}".encode()).hexdigest()[:16], 16)
    return sorted(random.Random(salt).sample(sorted(set(pool)), count))


def select_bucket(groups, tags, bucket, count, seed, dataset, split):
    if dataset != "bdd100k" or bucket != "fog":
        return take(groups[bucket], count, seed, dataset, split, bucket)
    exact = [image_id for image_id in groups[bucket] if "fog" in tags[image_id]]
    if len(exact) >= count:
        return take(exact, count, seed, dataset, split, bucket)
    fallback = [image_id for image_id in groups[bucket] if image_id not in exact]
    extra = take(fallback, count - len(exact), seed, dataset, split, "fog_overcast")
    return sorted(exact + extra)


def subset(source: dict, ids: list[int]):
    selected = set(ids)
    images = {int(item["id"]): item for item in source["images"]}
    return {
        "images": [images[image_id] for image_id in ids],
        "annotations": [item for item in source.get("annotations", []) if int(item["image_id"]) in selected],
        "categories": source["categories"],
    }


def evaluation_categories(dataset: str, payload: dict):
    if dataset != "coco_env":
        if len(payload["categories"]) != 10:
            raise ValueError(f"{dataset}: expected ten target categories in fixed BDD10 order")
        names = [str(c["name"]).lower().replace(" ", "_") for c in payload["categories"]]
        names = ["person" if name == "pedestrian" else name for name in names]
        if tuple(names) != BDD10_NAMES:
            raise ValueError(f"{dataset}: category order differs from the BDD10 evaluator: {names}")
        return payload
    # Derived annotation for the common ten-class evaluator; source JSON is
    # untouched. COCO category 13 is the paper codebase's traffic-sign proxy.
    anns = []
    for item in payload["annotations"]:
        target = COCO_TO_BDD10.get(int(item["category_id"]))
        if target is not None:
            anns.append({**item, "category_id": target})
    return {**payload, "annotations": anns,
            "categories": [{"id": i, "name": name} for i, name in enumerate(BDD10_NAMES)]}


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_summary(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("bucket", "dimension", "json_path", "images"))
        writer.writeheader()
        writer.writerows(rows)


def build(dataset: str, eval_ann: Path, eval_tags: Path, warmup_ann: Path,
          warmup_tags: Path, out: Path, eval_count: int = 500,
          warmup_count: int = 180, seed: int = 2026):
    order = PAPER_BUCKETS[dataset]
    eval_data, warm_data = json.loads(eval_ann.read_text()), json.loads(warmup_ann.read_text())
    eval_images = {int(im["id"]): im for im in eval_data["images"]}
    warm_images = {int(im["id"]): im for im in warm_data["images"]}
    if len(eval_images) != len(eval_data["images"]) or len(warm_images) != len(warm_data["images"]):
        raise ValueError("Duplicate image IDs in source annotations")
    if eval_data["categories"] != warm_data["categories"]:
        raise ValueError("Evaluation and warm-up category mappings differ")
    evaluation_categories(dataset, {"categories": eval_data["categories"], "annotations": []})
    etags, eevidence = read_candidates(eval_tags, set(eval_images), order)
    wtags, wevidence = read_candidates(warmup_tags, set(warm_images), order)
    egroups, wgroups = primary(etags, PRIORITY[dataset]), primary(wtags, PRIORITY[dataset])
    shared_pool = eval_ann.resolve() == warmup_ann.resolve() and eval_tags.resolve() == warmup_tags.resolve()
    eval_rows, warm_rows, audit = [], [], []
    plans = []
    selected_eval: set[str] = set()
    selected_warm: set[str] = set()
    for bucket in order:
        if shared_pool:
            both = select_bucket(egroups, etags, bucket, eval_count + warmup_count, seed, dataset, "joint")
            random.Random(f"{seed}:{dataset}:{bucket}:partition").shuffle(both)
            eid, wid = both[:eval_count], both[eval_count:]
        else:
            eid = select_bucket(egroups, etags, bucket, eval_count, seed, dataset, "evaluation")
            wid = select_bucket(wgroups, wtags, bucket, warmup_count, seed, dataset, "warmup")
        enames = {eval_images[i]["file_name"] for i in eid}
        wnames = {warm_images[i]["file_name"] for i in wid}
        if enames & wnames or enames & selected_eval or wnames & selected_warm:
            raise ValueError(f"{bucket}: image reused across buckets or splits")
        selected_eval |= enames
        selected_warm |= wnames
        plans.append((bucket, eid, wid))
    if selected_eval & selected_warm:
        raise ValueError("Evaluation and warm-up image names overlap")
    for bucket, eid, wid in plans:
        epath, wpath = (out / "evaluation" / f"{bucket}.json").resolve(), (out / "warmup" / f"{bucket}.json").resolve()
        _write_json(epath, evaluation_categories(dataset, subset(eval_data, eid)))
        _write_json(wpath, evaluation_categories(dataset, subset(warm_data, wid)))
        eval_rows.append({"bucket": bucket, "dimension": dataset, "json_path": str(epath), "images": len(eid)})
        warm_rows.append({"bucket": bucket, "dimension": dataset, "json_path": str(wpath), "images": len(wid)})
        for split, ids, evidence in (("evaluation", eid, eevidence), ("warmup", wid, wevidence)):
            audit.extend({"split": split, "bucket": bucket, "image_id": image_id,
                          "evidence": evidence[image_id].get(bucket, evidence[image_id].get("overcast", ""))}
                         for image_id in ids)
    out.mkdir(parents=True, exist_ok=True)
    _write_summary(out / "evaluation.csv", eval_rows)
    _write_summary(out / "warmup.csv", warm_rows)
    with (out / "selection_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("split", "bucket", "image_id", "evidence"))
        writer.writeheader(); writer.writerows(audit)
    _write_json(out / "protocol.json", {
        "dataset": dataset, "priority": PRIORITY[dataset], "bucket_order": order, "seed": seed,
        "evaluation_per_bucket": eval_count, "warmup_per_bucket": warmup_count,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (eval_ann, eval_tags, warmup_ann, warmup_tags)},
        "evaluation_image_count": len(selected_eval), "warmup_image_count": len(selected_warm),
        "overlap": 0, "fog_overcast_fallback": dataset == "bdd100k",
    })
    return out / "protocol.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PAPER_BUCKETS, required=True)
    for name in ("eval-ann", "eval-tags", "warmup-ann", "warmup-tags", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--eval-count", type=int, default=500)
    parser.add_argument("--warmup-count", type=int, default=180)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(build(args.dataset, args.eval_ann, args.eval_tags, args.warmup_ann,
                args.warmup_tags, args.out, args.eval_count, args.warmup_count, args.seed))


if __name__ == "__main__":
    main()
