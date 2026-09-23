"""Small I/O helpers shared by the DKR-Det paper protocol tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch


def labels_to_target(labels: dict) -> dict:
    """Convert normalized cxcywh loader labels to normalized xyxy targets."""
    boxes = labels["boxes"].cpu()
    cx, cy, width, height = boxes.unbind(-1)
    xyxy = torch.stack(
        (cx - 0.5 * width, cy - 0.5 * height, cx + 0.5 * width, cy + 0.5 * height),
        dim=-1,
    ).clamp(0.0, 1.0)
    return {"labels": labels["class_labels"].cpu(), "boxes": xyxy}


def _materialize_manifest_annotation(
    source_ann: Path, manifest_path: Path, output_path: Path
) -> Path:
    if output_path.exists():
        return output_path
    source = json.loads(source_ann.read_text(encoding="utf-8"))
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    image_ids = {int(row["image_id"]) for row in manifest_rows if row.get("image_id")}
    images = [image for image in source.get("images", []) if int(image["id"]) in image_ids]
    annotations = [
        annotation
        for annotation in source.get("annotations", [])
        if int(annotation["image_id"]) in image_ids
    ]
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": source.get("categories", []),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return output_path


def _csv_entries(
    summary_path: Path, materialize_root: Path, source_ann: str | None = None
) -> list[dict]:
    with summary_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    fields = set(rows[0])
    entries: list[dict] = []
    if {"bucket_name", "manifest_path"}.issubset(fields):
        for row in rows:
            bucket = row["bucket_name"]
            manifest_path = Path(row["manifest_path"])
            ann_text = row.get("source_ann") or source_ann
            if not ann_text:
                raise ValueError(
                    f"CSV summary {summary_path} requires source_ann column or --source-ann."
                )
            ann_file = _materialize_manifest_annotation(
                Path(ann_text), manifest_path, materialize_root / f"{bucket}.json"
            )
            entries.append(
                {
                    "dimension": row.get("dimension", "bucket500_manifest"),
                    "bucket": bucket,
                    "ann_file": str(ann_file),
                    "images": int(
                        row.get("actual_count")
                        or row.get("sampled_count")
                        or row.get("candidate_count")
                        or 0
                    ),
                    "manifest_path": str(manifest_path),
                }
            )
        return entries
    if {"bucket", "json_path"}.issubset(fields):
        for row in rows:
            entries.append(
                {
                    "dimension": row.get("dimension", "bucket"),
                    "bucket": row["bucket"],
                    "ann_file": row["json_path"],
                    "images": int(row.get("images") or 0),
                    "manifest_path": row.get("manifest_path", ""),
                }
            )
        return entries
    if "image_id" in fields:
        bucket = rows[0].get("primary_bucket") or summary_path.stem.replace("_500", "")
        if not source_ann:
            raise ValueError(f"Manifest {summary_path} requires --source-ann.")
        ann_file = _materialize_manifest_annotation(
            Path(source_ann), summary_path, materialize_root / f"{bucket}.json"
        )
        return [
            {
                "dimension": "bucket500_manifest",
                "bucket": bucket,
                "ann_file": str(ann_file),
                "images": len(rows),
                "manifest_path": str(summary_path),
            }
        ]
    raise ValueError(f"Unsupported CSV summary/manifest format: {summary_path}")


def entries(
    summary_path: Path, materialize_root: Path | None = None, source_ann: str | None = None
) -> list[dict]:
    """Load CSV/JSON bucket summaries into the evaluator's canonical row shape."""
    if summary_path.suffix.lower() == ".csv":
        root = materialize_root or summary_path.parent / "_manifest_annotations"
        return _csv_entries(summary_path, root, source_ann)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        root = materialize_root or summary_path.parent / "_manifest_annotations"
        rows: list[dict] = []
        for row in data:
            if not isinstance(row, dict) or "bucket_name" not in row or "manifest_path" not in row:
                raise ValueError(f"Unsupported JSON summary list format: {summary_path}")
            bucket = row["bucket_name"]
            ann_text = row.get("source_ann") or source_ann
            if not ann_text:
                raise ValueError(
                    f"JSON summary {summary_path} requires source_ann or --source-ann."
                )
            manifest_path = Path(row["manifest_path"])
            ann_file = _materialize_manifest_annotation(
                Path(ann_text), manifest_path, root / f"{bucket}.json"
            )
            rows.append(
                {
                    "dimension": row.get("dimension", "bucket500_manifest"),
                    "bucket": bucket,
                    "ann_file": str(ann_file),
                    "images": int(
                        row.get("actual_count")
                        or row.get("sampled_count")
                        or row.get("candidate_count")
                        or 0
                    ),
                    "manifest_path": str(manifest_path),
                }
            )
        return rows
    rows = []
    for dimension, buckets in data["dimensions"].items():
        for bucket, stats in buckets.items():
            rows.append(
                {
                    "dimension": dimension,
                    "bucket": bucket,
                    "ann_file": stats["path"],
                    "images": stats["images"],
                    "manifest_path": stats.get("manifest_path", ""),
                }
            )
    return rows
