"""Detection metrics and CSV writers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torchvision.ops import box_iou


def save_csv(rows: list[dict], path: str | Path) -> None:
    """Write a list of flat dictionaries to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values: Iterable[float]) -> dict[str, float]:
    """Return mean and std for repeated measurements."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0}
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def evaluate_map(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    iou_thresholds: list[float] | None = None,
) -> dict[str, float]:
    """Compute a lightweight mAP approximation from prediction/target lists."""
    iou_thresholds = iou_thresholds or [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    aps: dict[float, list[float]] = {threshold: [] for threshold in iou_thresholds}
    for class_id in range(num_classes):
        class_preds = []
        class_targets = {}
        for image_idx, (pred, target) in enumerate(zip(predictions, targets)):
            pred_mask = pred["labels"] == class_id
            target_mask = target["labels"] == class_id
            if target_mask.sum() > 0:
                class_targets[image_idx] = {
                    "boxes": target["boxes"][target_mask],
                    "matched": {threshold: torch.zeros(target_mask.sum(), dtype=torch.bool) for threshold in iou_thresholds},
                }
            for score, box in zip(pred["scores"][pred_mask], pred["boxes"][pred_mask]):
                class_preds.append({"image_idx": image_idx, "score": float(score), "box": box})
        class_preds.sort(key=lambda item: item["score"], reverse=True)
        num_gt = sum(item["boxes"].shape[0] for item in class_targets.values())
        if num_gt == 0:
            continue
        for threshold in iou_thresholds:
            tp = torch.zeros(len(class_preds))
            fp = torch.zeros(len(class_preds))
            for idx, pred in enumerate(class_preds):
                image_targets = class_targets.get(pred["image_idx"])
                if image_targets is None or image_targets["boxes"].numel() == 0:
                    fp[idx] = 1
                    continue
                ious = box_iou(pred["box"].unsqueeze(0), image_targets["boxes"]).squeeze(0)
                best_iou, best_idx = ious.max(dim=0)
                if best_iou >= threshold and not image_targets["matched"][threshold][best_idx]:
                    tp[idx] = 1
                    image_targets["matched"][threshold][best_idx] = True
                else:
                    fp[idx] = 1
            if len(class_preds) == 0:
                aps[threshold].append(0.0)
                continue
            tp_cum = torch.cumsum(tp, dim=0)
            fp_cum = torch.cumsum(fp, dim=0)
            recall = tp_cum / max(num_gt, 1)
            precision = tp_cum / torch.clamp(tp_cum + fp_cum, min=1e-6)
            recall = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
            precision = torch.cat([torch.tensor([1.0]), precision, torch.tensor([0.0])])
            for index in range(precision.numel() - 2, -1, -1):
                precision[index] = torch.maximum(precision[index], precision[index + 1])
            points = torch.linspace(0, 1, 101)
            interpolated = []
            for point in points:
                mask = recall >= point
                interpolated.append(float(precision[mask].max()) if mask.any() else 0.0)
            aps[threshold].append(float(np.mean(interpolated)))
    metrics = {f"AP@{int(round(threshold * 100))}": float(np.mean(values)) if values else 0.0 for threshold, values in aps.items()}
    metrics["AP"] = float(np.mean(list(metrics.values()))) if metrics else 0.0
    metrics["AP50"] = metrics.get("AP@50", 0.0)
    metrics["AP75"] = metrics.get("AP@75", 0.0)
    return metrics


def evaluate_detection_ece(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    iou_threshold: float = 0.50,
    num_bins: int = 15,
) -> dict[str, float]:
    """Compute detection ECE from score correctness under class-aware IoU matching.

    Each detection is treated as a confidence event. A detection is correct when
    it is the highest-scoring unmatched prediction for a GT box of the same class
    with IoU >= ``iou_threshold``. This mirrors the usual detection TP matching
    while making calibration comparable across methods.
    """
    bin_rows = detection_calibration_bins(
        predictions,
        targets,
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        num_bins=num_bins,
    )
    total = sum(float(row["count"]) for row in bin_rows)
    if total <= 0:
        return {"ECE": 0.0, "MCE": 0.0, "calibration_count": 0.0}
    ece = sum(float(row["ece_contrib"]) for row in bin_rows)
    mce = max((float(row["gap"]) for row in bin_rows), default=0.0)
    return {"ECE": float(ece), "MCE": float(mce), "calibration_count": float(total)}


def detection_calibration_bins(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    iou_threshold: float = 0.50,
    num_bins: int = 15,
) -> list[dict[str, float]]:
    """Return confidence-bin statistics used by detection ECE.

    The matching rule is identical to :func:`evaluate_detection_ece`.  This
    keeps historical ECE values unchanged while enabling reliability diagrams.
    """
    confidences: list[float] = []
    correctness: list[float] = []
    for pred, target in zip(predictions, targets):
        pred_scores = pred.get("scores", torch.zeros(0)).detach().float().cpu()
        pred_labels = pred.get("labels", torch.zeros(0, dtype=torch.long)).detach().long().cpu()
        pred_boxes = pred.get("boxes", torch.zeros((0, 4))).detach().float().cpu()
        target_labels = target.get("labels", torch.zeros(0, dtype=torch.long)).detach().long().cpu()
        target_boxes = target.get("boxes", torch.zeros((0, 4))).detach().float().cpu()
        matched = torch.zeros(target_boxes.shape[0], dtype=torch.bool)
        order = pred_scores.argsort(descending=True)
        for pred_idx in order.tolist():
            score = float(pred_scores[pred_idx].clamp(0.0, 1.0).item())
            label = int(pred_labels[pred_idx].item())
            is_correct = 0.0
            if 0 <= label < num_classes and target_boxes.numel() > 0:
                candidates = (target_labels == label) & (~matched)
                if bool(candidates.any()):
                    candidate_indices = candidates.nonzero(as_tuple=False).flatten()
                    ious = box_iou(pred_boxes[pred_idx].reshape(1, 4), target_boxes[candidate_indices]).flatten()
                    best_iou, best_local = ious.max(dim=0)
                    if float(best_iou.item()) >= float(iou_threshold):
                        matched[int(candidate_indices[int(best_local)].item())] = True
                        is_correct = 1.0
            confidences.append(score)
            correctness.append(is_correct)
    if not confidences:
        return [
            {
                "bin": float(bin_idx),
                "left": float(bin_idx / int(num_bins)),
                "right": float((bin_idx + 1) / int(num_bins)),
                "count": 0.0,
                "total": 0.0,
                "weight": 0.0,
                "confidence": 0.0,
                "accuracy": 0.0,
                "gap": 0.0,
                "ece_contrib": 0.0,
            }
            for bin_idx in range(int(num_bins))
        ]
    conf = torch.tensor(confidences, dtype=torch.float32)
    corr = torch.tensor(correctness, dtype=torch.float32)
    bins = torch.linspace(0.0, 1.0, int(num_bins) + 1)
    rows: list[dict[str, float]] = []
    total = float(conf.numel())
    for bin_idx in range(int(num_bins)):
        left = bins[bin_idx]
        right = bins[bin_idx + 1]
        if bin_idx == int(num_bins) - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)
        if not bool(mask.any()):
            rows.append(
                {
                    "bin": float(bin_idx),
                    "left": float(left.item()),
                    "right": float(right.item()),
                    "count": 0.0,
                    "total": total,
                    "weight": 0.0,
                    "confidence": 0.0,
                    "accuracy": 0.0,
                    "gap": 0.0,
                    "ece_contrib": 0.0,
                }
            )
            continue
        bin_conf = conf[mask].mean()
        bin_acc = corr[mask].mean()
        gap = torch.abs(bin_acc - bin_conf)
        weight = float(mask.float().mean().item())
        rows.append(
            {
                "bin": float(bin_idx),
                "left": float(left.item()),
                "right": float(right.item()),
                "count": float(mask.sum().item()),
                "total": total,
                "weight": weight,
                "confidence": float(bin_conf.item()),
                "accuracy": float(bin_acc.item()),
                "gap": float(gap.item()),
                "ece_contrib": float(gap.item()) * weight,
            }
        )
    return rows


def _scale_filter_items(
    items: list[dict],
    *,
    low: float,
    high: float,
    image_size: tuple[int, int],
    keep_scores: bool,
) -> list[dict]:
    """Filter normalized xyxy detection items by COCO-style pixel area."""
    height, width = image_size
    filtered = []
    for item in items:
        boxes = item["boxes"]
        if boxes.numel() == 0:
            payload = {"boxes": boxes, "labels": item["labels"]}
            if keep_scores and "scores" in item:
                payload["scores"] = item["scores"]
            filtered.append(payload)
            continue
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
        areas = wh[:, 0] * float(width) * wh[:, 1] * float(height)
        mask = areas >= low if high >= 1.0e9 else (areas >= low) & (areas < high)
        payload = {"boxes": boxes[mask], "labels": item["labels"][mask]}
        if keep_scores and "scores" in item:
            payload["scores"] = item["scores"][mask]
        filtered.append(payload)
    return filtered


def evaluate_map_with_scale(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    image_size: tuple[int, int] = (800, 800),
    scale_bins: list[tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Compute AP plus COCO-style APs/APm/APl using target/pred box areas.

    The project stores boxes in normalized xyxy format. The supplied
    ``image_size`` converts those boxes to pixel areas for COCO thresholds.
    """
    try:
        return _evaluate_map_with_scale_coco(
            predictions,
            targets,
            num_classes=num_classes,
            image_size=image_size,
            scale_bins=scale_bins,
        )
    except Exception:
        pass
    scale_bins = scale_bins or [(0.0, 32.0 * 32.0), (32.0 * 32.0, 96.0 * 96.0), (96.0 * 96.0, 1.0e10)]
    metrics = evaluate_map(predictions, targets, num_classes=num_classes)
    for key, (low, high) in zip(("APS", "APM", "APL"), scale_bins):
        target_subset = _scale_filter_items(targets, low=float(low), high=float(high), image_size=image_size, keep_scores=False)
        gt_count = int(sum(int(item["boxes"].shape[0]) for item in target_subset))
        metrics[f"{key}_gt_count"] = float(gt_count)
        if gt_count == 0:
            metrics[key] = 0.0
            metrics[f"{key}50"] = 0.0
            metrics[f"{key}75"] = 0.0
            continue
        pred_subset = _scale_filter_items(predictions, low=float(low), high=float(high), image_size=image_size, keep_scores=True)
        scale_metrics = evaluate_map(pred_subset, target_subset, num_classes=num_classes)
        metrics[key] = scale_metrics["AP"]
        metrics[f"{key}50"] = scale_metrics["AP50"]
        metrics[f"{key}75"] = scale_metrics["AP75"]
    return metrics


def _coco_mean_precision(coco_eval, *, iou: float | None = None, area_label: str = "all") -> float:
    precision = coco_eval.eval.get("precision")
    if precision is None:
        return 0.0
    area_labels = list(coco_eval.params.areaRngLbl)
    area_index = area_labels.index(area_label) if area_label in area_labels else 0
    max_det_index = len(coco_eval.params.maxDets) - 1
    values = precision[:, :, :, area_index, max_det_index]
    if iou is not None:
        iou_index = int(np.argmin(np.abs(np.asarray(coco_eval.params.iouThrs) - float(iou))))
        values = values[iou_index : iou_index + 1]
    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else 0.0


def _coco_category_precision(coco_eval, category_index: int, *, iou: float | None = None, area_label: str = "all") -> float:
    precision = coco_eval.eval.get("precision")
    if precision is None:
        return 0.0
    area_labels = list(coco_eval.params.areaRngLbl)
    area_index = area_labels.index(area_label) if area_label in area_labels else 0
    max_det_index = len(coco_eval.params.maxDets) - 1
    values = precision[:, :, int(category_index), area_index, max_det_index]
    if iou is not None:
        iou_index = int(np.argmin(np.abs(np.asarray(coco_eval.params.iouThrs) - float(iou))))
        values = values[iou_index : iou_index + 1]
    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else 0.0


def evaluate_map_by_class(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    image_size: tuple[int, int] = (800, 800),
    class_names: list[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Compute COCO-style AP/AP50/AP75 for each contiguous class id."""
    from contextlib import redirect_stdout
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    height, width = image_size
    names = class_names or [str(idx) for idx in range(num_classes)]
    images = [{"id": idx + 1, "width": width, "height": height} for idx in range(len(targets))]
    categories = [{"id": idx, "name": names[idx] if idx < len(names) else str(idx)} for idx in range(num_classes)]
    annotations = []
    detections = []
    gt_counts = [0 for _ in range(num_classes)]
    dt_counts = [0 for _ in range(num_classes)]
    ann_id = 1
    for image_idx, target in enumerate(targets, start=1):
        for box, label in zip(target["boxes"], target["labels"]):
            label_id = int(label)
            if label_id < 0 or label_id >= num_classes:
                continue
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            x = max(0.0, min(x0 * width, float(width)))
            y = max(0.0, min(y0 * height, float(height)))
            w = max(0.0, min(x1 * width, float(width)) - x)
            h = max(0.0, min(y1 * height, float(height)) - y)
            if w <= 0.0 or h <= 0.0:
                continue
            gt_counts[label_id] += 1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": label_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    for image_idx, pred in enumerate(predictions, start=1):
        for score, label, box in zip(pred["scores"], pred["labels"], pred["boxes"]):
            label_id = int(label)
            if label_id < 0 or label_id >= num_classes:
                continue
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            x = max(0.0, min(x0 * width, float(width)))
            y = max(0.0, min(y0 * height, float(height)))
            w = max(0.0, min(x1 * width, float(width)) - x)
            h = max(0.0, min(y1 * height, float(height)) - y)
            if w <= 0.0 or h <= 0.0:
                continue
            dt_counts[label_id] += 1
            detections.append({"image_id": image_idx, "category_id": label_id, "bbox": [x, y, w, h], "score": float(score)})
    empty_rows = [
        {
            "class_id": idx,
            "class_name": names[idx] if idx < len(names) else str(idx),
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "gt_count": int(gt_counts[idx]),
            "dt_count": int(dt_counts[idx]),
        }
        for idx in range(num_classes)
    ]
    if not annotations:
        return empty_rows
    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations, "categories": categories, "info": {}, "licenses": []}
    coco_gt.createIndex()
    if detections:
        with redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": images, "annotations": [], "categories": categories, "info": {}, "licenses": []}
        coco_dt.createIndex()
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = [item["id"] for item in images]
    coco_eval.params.catIds = list(range(num_classes))
    with redirect_stdout(io.StringIO()):
        coco_eval.evaluate()
        coco_eval.accumulate()
    rows = []
    for idx in range(num_classes):
        rows.append(
            {
                "class_id": idx,
                "class_name": names[idx] if idx < len(names) else str(idx),
                "AP": _coco_category_precision(coco_eval, idx, area_label="all"),
                "AP50": _coco_category_precision(coco_eval, idx, iou=0.50, area_label="all"),
                "AP75": _coco_category_precision(coco_eval, idx, iou=0.75, area_label="all"),
                "gt_count": int(gt_counts[idx]),
                "dt_count": int(dt_counts[idx]),
            }
        )
    return rows


def _evaluate_map_with_scale_coco(
    predictions: list[dict],
    targets: list[dict],
    num_classes: int,
    image_size: tuple[int, int] = (800, 800),
    scale_bins: list[tuple[float, float]] | None = None,
) -> dict[str, float]:
    from contextlib import redirect_stdout
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    height, width = image_size
    images = [{"id": idx + 1, "width": width, "height": height} for idx in range(len(targets))]
    categories = [{"id": idx, "name": str(idx)} for idx in range(num_classes)]
    annotations = []
    ann_id = 1
    gt_counts = {"APS": 0, "APM": 0, "APL": 0}
    for image_idx, target in enumerate(targets, start=1):
        boxes = target["boxes"]
        labels = target["labels"]
        for box, label in zip(boxes, labels):
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            x = max(0.0, min(x0 * width, float(width)))
            y = max(0.0, min(y0 * height, float(height)))
            w = max(0.0, min(x1 * width, float(width)) - x)
            h = max(0.0, min(y1 * height, float(height)) - y)
            area = w * h
            if area < 32.0 * 32.0:
                gt_counts["APS"] += 1
            elif area < 96.0 * 96.0:
                gt_counts["APM"] += 1
            else:
                gt_counts["APL"] += 1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": int(label),
                    "bbox": [x, y, w, h],
                    "area": area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    detections = []
    for image_idx, pred in enumerate(predictions, start=1):
        for score, label, box in zip(pred["scores"], pred["labels"], pred["boxes"]):
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            x = max(0.0, min(x0 * width, float(width)))
            y = max(0.0, min(y0 * height, float(height)))
            w = max(0.0, min(x1 * width, float(width)) - x)
            h = max(0.0, min(y1 * height, float(height)) - y)
            if w <= 0.0 or h <= 0.0:
                continue
            detections.append(
                {
                    "image_id": image_idx,
                    "category_id": int(label),
                    "bbox": [x, y, w, h],
                    "score": float(score),
                }
            )
    if not annotations:
        return {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "APS": 0.0,
            "APM": 0.0,
            "APL": 0.0,
            "APS50": 0.0,
            "APM50": 0.0,
            "APL50": 0.0,
            "APS75": 0.0,
            "APM75": 0.0,
            "APL75": 0.0,
            "APS_gt_count": 0.0,
            "APM_gt_count": 0.0,
            "APL_gt_count": 0.0,
        }
    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations, "categories": categories, "info": {}, "licenses": []}
    coco_gt.createIndex()
    if detections:
        with redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": images, "annotations": [], "categories": categories, "info": {}, "licenses": []}
        coco_dt.createIndex()
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = [item["id"] for item in images]
    coco_eval.params.catIds = list(range(num_classes))
    with redirect_stdout(io.StringIO()):
        coco_eval.evaluate()
        coco_eval.accumulate()
    metrics = {
        "AP": _coco_mean_precision(coco_eval, area_label="all"),
        "AP50": _coco_mean_precision(coco_eval, iou=0.50, area_label="all"),
        "AP75": _coco_mean_precision(coco_eval, iou=0.75, area_label="all"),
        "APS": _coco_mean_precision(coco_eval, area_label="small"),
        "APM": _coco_mean_precision(coco_eval, area_label="medium"),
        "APL": _coco_mean_precision(coco_eval, area_label="large"),
        "APS50": _coco_mean_precision(coco_eval, iou=0.50, area_label="small"),
        "APM50": _coco_mean_precision(coco_eval, iou=0.50, area_label="medium"),
        "APL50": _coco_mean_precision(coco_eval, iou=0.50, area_label="large"),
        "APS75": _coco_mean_precision(coco_eval, iou=0.75, area_label="small"),
        "APM75": _coco_mean_precision(coco_eval, iou=0.75, area_label="medium"),
        "APL75": _coco_mean_precision(coco_eval, iou=0.75, area_label="large"),
        "APS_gt_count": float(gt_counts["APS"]),
        "APM_gt_count": float(gt_counts["APM"]),
        "APL_gt_count": float(gt_counts["APL"]),
    }
    for threshold in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        metrics[f"AP@{int(round(threshold * 100))}"] = _coco_mean_precision(coco_eval, iou=threshold, area_label="all")
    return metrics
