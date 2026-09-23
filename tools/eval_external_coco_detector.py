"""Evaluate external COCO-pretrained detectors on project bucket manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    import resource
except ImportError:
    resource = None

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageOps
from PIL import ImageEnhance, ImageFilter, ImageStat
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import generalized_box_iou
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.bdd100k import CocoStyleDetectionDataset, collate_detection_batch
from src.utils.metrics import detection_calibration_bins, evaluate_detection_ece, evaluate_map_by_class, evaluate_map_with_scale
from tools.dkr_det_main_config import apply_config_overrides, expand_dkr_det_main_config, load_dkr_det_config
from tools.paper_protocol_io import entries as _entries
from tools.paper_protocol_io import labels_to_target as _labels_to_target


COCO80_TO_BDD = {
    0: 0,   # person
    1: 7,   # bicycle
    2: 2,   # car
    3: 6,   # motorcycle
    5: 4,   # bus
    6: 5,   # train
    7: 3,   # truck
    9: 8,   # traffic light
    11: 9,  # stop sign proxy
}

MAPPED_COCO_CLASSES = sorted(COCO80_TO_BDD)
BDD_TO_COCO80 = {bdd: coco for coco, bdd in COCO80_TO_BDD.items()}
COCO_ID_TO_BDD = {
    1: 0,   # person
    2: 7,   # bicycle
    3: 2,   # car
    4: 6,   # motorcycle
    6: 4,   # bus
    7: 5,   # train
    8: 3,   # truck
    10: 8,  # traffic light
    13: 9,  # stop sign proxy
}
BDD_CLASS_NAMES = [
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic_light",
    "traffic_sign",
]


def _map_coco_label_to_bdd(label: int) -> int | None:
    """Map either COCO-80 contiguous ids or COCO category ids to the target label space."""
    if label in COCO_ID_TO_BDD:
        return COCO_ID_TO_BDD[label]
    if label in COCO80_TO_BDD:
        return COCO80_TO_BDD[label]
    return None


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(float(row.get(key, 0.0)) for row in rows) / len(rows)


def _peak_rss_mb() -> float:
    if resource is not None:
        peak_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else peak_rss / 1024.0
    try:
        import psutil

        memory = psutil.Process().memory_info()
        return float(getattr(memory, "peak_wset", memory.rss)) / (1024.0 * 1024.0)
    except (ImportError, OSError):
        return 0.0


def _empty_prediction() -> dict[str, torch.Tensor]:
    return {"scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros((0, 4))}


def _normalize_xyxy(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    scale = boxes.new_tensor([max(width, 1), max(height, 1), max(width, 1), max(height, 1)])
    return (boxes / scale).clamp(0.0, 1.0)


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)


def _expand_xyxy(boxes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    center = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    half = 0.5 * (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
    expanded = torch.cat((center - half * scale[:, None], center + half * scale[:, None]), dim=-1)
    return expanded.clamp(0.0, 1.0)


def _nms_xyxy(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long)
    try:
        from torchvision.ops import nms

        return nms(boxes, scores, iou_threshold).cpu()
    except Exception:
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            idx = order[0]
            keep.append(idx)
            if order.numel() == 1:
                break
            rest = order[1:]
            lt = torch.maximum(boxes[idx, :2], boxes[rest, :2])
            rb = torch.minimum(boxes[idx, 2:], boxes[rest, 2:])
            wh = (rb - lt).clamp_min(0.0)
            inter = wh[:, 0] * wh[:, 1]
            area_i = (boxes[idx, 2] - boxes[idx, 0]).clamp_min(0.0) * (boxes[idx, 3] - boxes[idx, 1]).clamp_min(0.0)
            area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp_min(0.0) * (boxes[rest, 3] - boxes[rest, 1]).clamp_min(0.0)
            iou = inter / (area_i + area_r - inter).clamp_min(1e-6)
            order = rest[iou <= iou_threshold]
        return torch.stack(keep).cpu()


def _soft_nms_xyxy(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
    sigma: float,
    min_score: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long), scores
    adjusted = scores.clone()
    order = adjusted.argsort(descending=True)
    keep = []
    sigma = max(float(sigma), 1e-6)
    while order.numel() > 0:
        idx = order[0]
        if float(adjusted[idx]) < min_score:
            break
        keep.append(idx)
        if order.numel() == 1:
            break
        rest = order[1:]
        lt = torch.maximum(boxes[idx, :2], boxes[rest, :2])
        rb = torch.minimum(boxes[idx, 2:], boxes[rest, 2:])
        wh = (rb - lt).clamp_min(0.0)
        inter = wh[:, 0] * wh[:, 1]
        area_i = (boxes[idx, 2] - boxes[idx, 0]).clamp_min(0.0) * (boxes[idx, 3] - boxes[idx, 1]).clamp_min(0.0)
        area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp_min(0.0) * (boxes[rest, 3] - boxes[rest, 1]).clamp_min(0.0)
        iou = inter / (area_i + area_r - inter).clamp_min(1e-6)
        decay = torch.where(iou > iou_threshold, torch.exp(-(iou * iou) / sigma), torch.ones_like(iou))
        adjusted[rest] = adjusted[rest] * decay
        rest = rest[adjusted[rest] >= min_score]
        order = rest[adjusted[rest].argsort(descending=True)]
    if not keep:
        return torch.zeros(0, dtype=torch.long), adjusted
    return torch.stack(keep).cpu(), adjusted


class HFRTDetrV2:
    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

        try:
            self.processor = RTDetrImageProcessor.from_pretrained(model_id)
        except Exception as exc:
            print(f"[warn] failed to load image processor online, retrying local cache: {exc}", flush=True)
            self.processor = RTDetrImageProcessor.from_pretrained(model_id, local_files_only=True)
        try:
            self.model = RTDetrV2ForObjectDetection.from_pretrained(model_id).to(device).eval()
        except Exception as exc:
            print(f"[warn] failed to load model online, retrying local cache: {exc}", flush=True)
            self.model = RTDetrV2ForObjectDetection.from_pretrained(model_id, local_files_only=True).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = device

    def _postprocess_and_map(self, outputs: Any, width: int, height: int, threshold: float) -> dict[str, torch.Tensor]:
        result = self.processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(height, width)], device=self.device),
            threshold=threshold,
        )[0]
        scores, labels, boxes = [], [], []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            mapped = COCO80_TO_BDD.get(int(label.item()))
            if mapped is None:
                continue
            scores.append(score.detach().cpu())
            labels.append(mapped)
            boxes.append(box.detach().cpu())
        if not scores:
            return _empty_prediction()
        mapped_scores = torch.stack(scores)
        mapped_labels = torch.tensor(labels, dtype=torch.long)
        mapped_boxes = _normalize_xyxy(torch.stack(boxes), width, height)
        topk = int(getattr(self, "topk", 0))
        if topk > 0 and mapped_scores.numel() > topk:
            top = mapped_scores.topk(topk).indices
            mapped_scores = mapped_scores[top]
            mapped_labels = mapped_labels[top]
            mapped_boxes = mapped_boxes[top]
        nms_iou = float(getattr(self, "nms_iou", 1.0))
        if bool(getattr(self, "scene_aware_nms_enabled", False)):
            bucket_text = f"{getattr(self, 'v4_current_bucket', '')} {getattr(self, 'v4_current_scene', '')}".lower()
            skip_keywords = str(getattr(self, "scene_aware_nms_skip_keywords", "fog,visibility,overcast")).split(",")
            if not any(keyword.strip() and keyword.strip().lower() in bucket_text for keyword in skip_keywords):
                nms_iou = float(getattr(self, "scene_aware_nms_iou", nms_iou))
        soft_nms_enabled = bool(getattr(self, "stream_v426_soft_nms_enabled", False))
        if soft_nms_enabled and mapped_scores.numel() > 1:
            keep_chunks = []
            updated_scores = mapped_scores.clone()
            sigma = float(getattr(self, "stream_v426_soft_nms_sigma", 0.5))
            min_score = float(getattr(self, "stream_v426_soft_nms_min_score", 0.0))
            for label in mapped_labels.unique():
                label_mask = mapped_labels == label
                local_indices = label_mask.nonzero(as_tuple=False).flatten()
                keep_idx, adjusted = _soft_nms_xyxy(
                    mapped_boxes[label_mask],
                    mapped_scores[label_mask],
                    nms_iou,
                    sigma,
                    min_score,
                )
                updated_scores[local_indices] = adjusted.cpu()
                keep_chunks.append(local_indices[keep_idx])
            if keep_chunks:
                keep = torch.cat(keep_chunks)
                keep = keep[updated_scores[keep].argsort(descending=True)]
                mapped_scores = updated_scores[keep]
                mapped_labels = mapped_labels[keep]
                mapped_boxes = mapped_boxes[keep]
        elif nms_iou < 1.0 and mapped_scores.numel() > 1:
            keep_chunks = []
            for label in mapped_labels.unique():
                label_mask = mapped_labels == label
                keep_idx = _nms_xyxy(mapped_boxes[label_mask], mapped_scores[label_mask], nms_iou)
                keep_chunks.append(label_mask.nonzero(as_tuple=False).flatten()[keep_idx])
            if keep_chunks:
                keep = torch.cat(keep_chunks)
                keep = keep[mapped_scores[keep].argsort(descending=True)]
                mapped_scores = mapped_scores[keep]
                mapped_labels = mapped_labels[keep]
                mapped_boxes = mapped_boxes[keep]
        return {
            "scores": mapped_scores,
            "labels": mapped_labels,
            "boxes": mapped_boxes,
        }

    @torch.no_grad()
    def predict_image(self, image: Image.Image, threshold: float) -> dict[str, torch.Tensor]:
        width, height = image.size
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        return self._postprocess_and_map(outputs, width, height, threshold)

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        return self.predict_image(image, threshold)


class HFDetr(HFRTDetrV2):
    """Frozen Hugging Face DETR source detector with the same target label mapping."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import DetrForObjectDetection, DetrImageProcessor
        from src.models.detector_wrapper import _patch_timm_feature_info_index

        _patch_timm_feature_info_index()
        try:
            self.processor = DetrImageProcessor.from_pretrained(model_id)
        except Exception as exc:
            print(f"[warn] failed to load DETR image processor online, retrying local cache: {exc}", flush=True)
            self.processor = DetrImageProcessor.from_pretrained(model_id, local_files_only=True)
        try:
            self.model = DetrForObjectDetection.from_pretrained(model_id).to(device).eval()
        except Exception as exc:
            print(f"[warn] failed to load DETR model online, retrying local cache: {exc}", flush=True)
            self.model = DetrForObjectDetection.from_pretrained(model_id, local_files_only=True).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = device

    def _postprocess_and_map(self, outputs: Any, width: int, height: int, threshold: float) -> dict[str, torch.Tensor]:
        result = self.processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(height, width)], device=self.device),
            threshold=threshold,
        )[0]
        scores, labels, boxes = [], [], []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            mapped = _map_coco_label_to_bdd(int(label.item()))
            if mapped is None:
                continue
            scores.append(score.detach().cpu())
            labels.append(mapped)
            boxes.append(box.detach().cpu())
        if not scores:
            return _empty_prediction()
        mapped_scores = torch.stack(scores)
        mapped_labels = torch.tensor(labels, dtype=torch.long)
        mapped_boxes = _normalize_xyxy(torch.stack(boxes), width, height)
        return {"scores": mapped_scores, "labels": mapped_labels, "boxes": mapped_boxes}


class HFRTDetr(HFRTDetrV2):
    """Frozen Hugging Face RT-DETR source detector using the same evaluator path as RT-DETRv2."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        try:
            self.processor = RTDetrImageProcessor.from_pretrained(model_id)
        except Exception as exc:
            print(f"[warn] failed to load image processor online, retrying local cache: {exc}", flush=True)
            self.processor = RTDetrImageProcessor.from_pretrained(model_id, local_files_only=True)
        try:
            self.model = RTDetrForObjectDetection.from_pretrained(model_id).to(device).eval()
        except Exception as exc:
            print(f"[warn] failed to load model online, retrying local cache: {exc}", flush=True)
            self.model = RTDetrForObjectDetection.from_pretrained(model_id, local_files_only=True).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = device


class GenericOutputDKR:
    """Backbone-agnostic output-side DKR for cross-backbone ablations.

    This wrapper keeps the source detector frozen and applies the same black-box
    local knowledge bank and soft Knowledge Router to any detector that returns
    normalized ``scores/labels/boxes`` predictions. It is scoped to the shared
    final prediction path so DETR, RT-DETR, RT-DETRv2, and DINO
    can be compared under one evaluator without reusing the legacy query-delta
    code.
    """

    def __init__(self, base_detector: Any, args: argparse.Namespace, name: str) -> None:
        self.base = base_detector
        self.device = getattr(base_detector, "device", torch.device("cpu"))
        self.name = name
        self.max_experts = int(getattr(args, "backbone_dkr_max_experts", 8))
        self.temperature = float(getattr(args, "backbone_dkr_router_temperature", 0.35))
        self.tau_new = float(getattr(args, "backbone_dkr_tau_new_expert", 0.72))
        self.min_quality = float(getattr(args, "backbone_dkr_min_quality", 0.18))
        self.score_strength = float(getattr(args, "backbone_dkr_score_strength", 0.035))
        self.box_strength = float(getattr(args, "backbone_dkr_box_strength", 0.010))
        self.threshold_scale = float(getattr(args, "backbone_dkr_threshold_scale", 0.98))
        self.candidate_threshold_scale = float(getattr(args, "backbone_dkr_candidate_threshold_scale", 0.75))
        self.image_cue_enabled = bool(getattr(args, "backbone_dkr_image_cue_enabled", False))
        self.image_cue_weight = float(getattr(args, "backbone_dkr_image_cue_weight", 0.35))
        self._active_image_cue: torch.Tensor | None = None
        self.replace_policy = str(getattr(args, "backbone_dkr_replace_policy", "fifo"))
        self.source_guard_enabled = bool(getattr(args, "backbone_dkr_source_guard_enabled", False))
        self.source_guard_min_quality_ratio = float(getattr(args, "backbone_dkr_source_guard_min_quality_ratio", 0.96))
        self.source_guard_min_count_ratio = float(getattr(args, "backbone_dkr_source_guard_min_count_ratio", 0.70))
        self.source_guard_max_count_ratio = float(getattr(args, "backbone_dkr_source_guard_max_count_ratio", 0.0))
        self.source_guard_overflow_mode = str(getattr(args, "backbone_dkr_source_guard_overflow_mode", "fallback")).lower()
        self.source_merge_enabled = bool(getattr(args, "backbone_dkr_source_merge_enabled", False))
        self.source_merge_iou = float(getattr(args, "backbone_dkr_source_merge_iou", 0.62))
        self.source_merge_topk = int(getattr(args, "backbone_dkr_source_merge_topk", 300))
        self.source_merge_base_score_scale = float(getattr(args, "backbone_dkr_source_merge_base_score_scale", 1.0))
        self.source_merge_adapt_score_scale = float(getattr(args, "backbone_dkr_source_merge_adapt_score_scale", 1.0))
        self.source_merge_adapt_score_boost = float(getattr(args, "backbone_dkr_source_merge_adapt_score_boost", 0.0))
        self.source_merge_adapt_score_floor = float(getattr(args, "backbone_dkr_source_merge_adapt_score_floor", 0.0))
        self.source_merge_max_adapt_add = int(getattr(args, "backbone_dkr_source_merge_max_adapt_add", 0))
        self.source_merge_adapt_min_score = float(getattr(args, "backbone_dkr_source_merge_adapt_min_score", 0.0))
        self.source_merge_refine_iou = float(getattr(args, "backbone_dkr_source_merge_refine_iou", 1.1))
        self.source_merge_refine_box_weight = float(getattr(args, "backbone_dkr_source_merge_refine_box_weight", 0.0))
        self.source_merge_refine_score_scale = float(getattr(args, "backbone_dkr_source_merge_refine_score_scale", 0.0))
        views = str(getattr(args, "backbone_dkr_multiview_views", "") or "")
        self.multiview_views = [item.strip().lower() for item in views.split(",") if item.strip()]
        self.multiview_threshold_scale = float(getattr(args, "backbone_dkr_multiview_threshold_scale", 0.75))
        self.multiview_score_scale = float(getattr(args, "backbone_dkr_multiview_score_scale", 1.0))
        self.multiview_score_boost = float(getattr(args, "backbone_dkr_multiview_score_boost", 0.0))
        self.multiview_min_score = float(getattr(args, "backbone_dkr_multiview_min_score", 0.0))
        self.multiview_max_per_view = int(getattr(args, "backbone_dkr_multiview_max_per_view", 0))
        self.multiview_trigger_max_quality = float(getattr(args, "backbone_dkr_multiview_trigger_max_quality", -1.0))
        self.multiview_trigger_max_count = int(getattr(args, "backbone_dkr_multiview_trigger_max_count", 0))
        self.step = 0
        self.prototypes: list[torch.Tensor] = []
        self.calls: list[int] = []
        self.reliability: list[float] = []
        self.created_total = 0
        self.replaced_total = 0

    def __getattr__(self, name: str) -> Any:
        if name != "base" and hasattr(self.base, name):
            return getattr(self.base, name)
        raise AttributeError(name)

    def set_scene_context(self, bucket: str, dimension: str) -> None:
        if hasattr(self.base, "set_scene_context"):
            self.base.set_scene_context(bucket, dimension)
        self.current_bucket = bucket
        self.current_dimension = dimension

    def _quality(self, scores: torch.Tensor, boxes: torch.Tensor) -> float:
        if scores.numel() == 0:
            return 0.0
        topk = float(scores.topk(min(20, int(scores.numel()))).values.mean().item())
        count_score = min(float(scores.numel()) / 80.0, 1.0)
        if boxes.numel():
            wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
            area = wh[:, 0] * wh[:, 1]
            valid_area = ((area > 0.0004) & (area < 0.70)).float().mean().item()
        else:
            valid_area = 0.0
        return float(0.62 * topk + 0.18 * count_score + 0.20 * valid_area)

    def _drift_embedding(self, scores: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if scores.numel() == 0:
            return torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        areas = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
        small = (areas < (32.0 * 32.0) / (512.0 * 512.0)).float().mean()
        medium = ((areas >= (32.0 * 32.0) / (512.0 * 512.0)) & (areas < (96.0 * 96.0) / (512.0 * 512.0))).float().mean()
        large = (areas >= (96.0 * 96.0) / (512.0 * 512.0)).float().mean()
        vehicle = torch.isin(labels, torch.tensor([2, 3, 4, 5], dtype=labels.dtype)).float().mean()
        person_like = torch.isin(labels, torch.tensor([0, 1, 6, 7], dtype=labels.dtype)).float().mean()
        count = torch.tensor(min(float(scores.numel()) / 100.0, 1.0))
        z = torch.stack(
            (
                scores.mean(),
                scores.std(unbiased=False),
                scores.max(),
                count,
                small,
                medium,
                large,
                0.5 * vehicle + 0.5 * person_like,
            )
        )
        return torch.nn.functional.normalize(z.float(), dim=0)

    def _image_cue_embedding(self, image: Image.Image) -> torch.Tensor:
        gray = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
        mean = float(gray.mean())
        std = float(gray.std())
        dark = float((gray < 0.22).mean())
        bright = float((gray > 0.78).mean())
        q10 = float(np.quantile(gray, 0.10))
        q90 = float(np.quantile(gray, 0.90))
        contrast = q90 - q10
        dx = np.abs(np.diff(gray, axis=1)).mean()
        dy = np.abs(np.diff(gray, axis=0)).mean()
        high_freq = float(0.5 * (dx + dy))
        center = gray[32:96, 32:96]
        center_mean = float(center.mean()) if center.size else mean
        cue = torch.tensor(
            [mean, std, dark, bright, contrast, high_freq, center_mean, abs(center_mean - mean)],
            dtype=torch.float32,
        )
        return torch.nn.functional.normalize(cue, dim=0)

    def _combine_image_cue(self, z: torch.Tensor, image: Image.Image | None = None) -> torch.Tensor:
        if not self.image_cue_enabled:
            return z
        cue = self._image_cue_embedding(image) if image is not None else self._active_image_cue
        if cue is None:
            return z
        cue = cue.to(dtype=z.dtype, device=z.device)
        mixed = torch.cat((z, self.image_cue_weight * cue), dim=0)
        return torch.nn.functional.normalize(mixed.float(), dim=0)

    def _insert_or_replace(self, z: torch.Tensor, quality: float) -> tuple[int, int]:
        if quality < self.min_quality:
            return 0, 0
        if not self.prototypes:
            self.prototypes.append(z.clone())
            self.calls.append(0)
            self.reliability.append(float(quality))
            self.created_total += 1
            return 1, 0
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        if float(sims.max()) >= self.tau_new:
            return 0, 0
        if len(self.prototypes) < self.max_experts:
            self.prototypes.append(z.clone())
            self.calls.append(0)
            self.reliability.append(float(quality))
            self.created_total += 1
            return 1, 0
        if self.replace_policy == "least_used":
            idx = min(range(len(self.calls)), key=lambda i: (self.calls[i], self.reliability[i]))
        else:
            idx = self.step % max(len(self.prototypes), 1)
        self.prototypes[idx] = z.clone()
        self.calls[idx] = 0
        self.reliability[idx] = float(quality)
        self.replaced_total += 1
        return 0, 1

    def _route(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int]:
        created, replaced = self._insert_or_replace(z, quality)
        if not self.prototypes:
            return torch.zeros(0), created, replaced
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        alpha = torch.softmax(sims / max(self.temperature, 1e-4), dim=0)
        winner = int(alpha.argmax().item())
        self.calls[winner] += 1
        momentum = 0.96
        self.prototypes[winner] = torch.nn.functional.normalize(momentum * self.prototypes[winner] + (1.0 - momentum) * z, dim=0)
        self.reliability[winner] = 0.95 * self.reliability[winner] + 0.05 * float(quality)
        return alpha, created, replaced

    def _augment_image(self, image: Image.Image, view: str) -> Image.Image:
        view = view.lower()
        if view in {"identity", "none", "rgb"}:
            return image.copy()
        if view == "autocontrast":
            return ImageOps.autocontrast(image)
        if view == "contrast":
            return ImageEnhance.Contrast(image).enhance(1.22)
        if view == "sharp":
            return image.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
        if view == "bright":
            return ImageEnhance.Brightness(image).enhance(1.12)
        if view == "dark":
            return ImageEnhance.Brightness(image).enhance(0.88)
        if view == "dehaze":
            enhanced = ImageOps.autocontrast(image)
            enhanced = ImageEnhance.Contrast(enhanced).enhance(1.18)
            return enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=70, threshold=4))
        if view == "frequency":
            blurred = image.filter(ImageFilter.GaussianBlur(radius=1.2))
            high = ImageChops.subtract(image, blurred, scale=2.0, offset=128)
            high = ImageEnhance.Contrast(high).enhance(1.12)
            return Image.blend(image, high, 0.16)
        return image.copy()

    @torch.no_grad()
    def _predict_augmented_view(self, image_path: Path, threshold: float, view: str) -> dict[str, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        aug = self._augment_image(image, view)
        if hasattr(self.base, "predict_image"):
            pred = self.base.predict_image(aug, threshold)
        else:
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(prefix="dkr_view_", suffix=".jpg", delete=False) as handle:
                    tmp_path = Path(handle.name)
                aug.save(tmp_path, format="JPEG", quality=95)
                pred = self.base.predict(tmp_path, threshold)
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
        if scores.numel():
            keep = scores >= self.multiview_min_score
            if self.multiview_max_per_view > 0 and keep.sum() > self.multiview_max_per_view:
                kept_idx = torch.nonzero(keep, as_tuple=False).flatten()
                top = scores[kept_idx].topk(self.multiview_max_per_view).indices
                new_keep = torch.zeros_like(keep, dtype=torch.bool)
                new_keep[kept_idx[top]] = True
                keep = new_keep
            calibrated = (scores * self.multiview_score_scale + self.multiview_score_boost).clamp(0.0, 1.0)
            pred = {
                "scores": calibrated[keep],
                "labels": pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()[keep],
                "boxes": pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()[keep],
                "diagnostics": dict(pred.get("diagnostics", {})),
            }
        return pred

    def _concat_predictions(self, preds: list[dict[str, torch.Tensor]], diagnostics: dict[str, float]) -> dict[str, torch.Tensor]:
        scores, labels, boxes = [], [], []
        for pred in preds:
            pred_scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
            if pred_scores.numel() == 0:
                continue
            scores.append(pred_scores)
            labels.append(pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu())
            boxes.append(pred.get("boxes", torch.empty(0, 4)).detach().float().cpu())
        if not scores:
            out = _empty_prediction()
        else:
            out = {
                "scores": torch.cat(scores).clamp(0.0, 1.0),
                "labels": torch.cat(labels),
                "boxes": torch.cat(boxes, dim=0).clamp(0.0, 1.0),
            }
        out["diagnostics"] = diagnostics
        return out

    def _should_run_multiview(self, source_pred: dict[str, torch.Tensor]) -> tuple[bool, dict[str, float]]:
        if not self.multiview_views:
            return False, {"multiview_trigger_enabled": 0.0, "multiview_triggered": 0.0}
        trigger_quality_enabled = self.multiview_trigger_max_quality >= 0.0
        trigger_count_enabled = self.multiview_trigger_max_count > 0
        if not trigger_quality_enabled and not trigger_count_enabled:
            return True, {"multiview_trigger_enabled": 0.0, "multiview_triggered": 1.0}
        scores = source_pred.get("scores", torch.empty(0)).detach().float().cpu()
        boxes = source_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        quality = self._quality(scores, boxes)
        count = int(scores.numel())
        quality_triggered = trigger_quality_enabled and quality <= self.multiview_trigger_max_quality
        count_triggered = trigger_count_enabled and count <= self.multiview_trigger_max_count
        triggered = bool(quality_triggered or count_triggered)
        return triggered, {
            "multiview_trigger_enabled": 1.0,
            "multiview_triggered": float(triggered),
            "multiview_trigger_source_quality": float(quality),
            "multiview_trigger_source_count": float(count),
            "multiview_trigger_quality_hit": float(bool(quality_triggered)),
            "multiview_trigger_count_hit": float(bool(count_triggered)),
        }

    def _source_adapted_fusion(
        self,
        base_pred: dict[str, torch.Tensor],
        adapted_pred: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        base_scores = base_pred.get("scores", torch.empty(0)).detach().float().cpu()
        base_labels = base_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        base_boxes = base_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        adapted_scores = adapted_pred.get("scores", torch.empty(0)).detach().float().cpu()
        adapted_labels = adapted_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        adapted_boxes = adapted_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        if base_scores.numel() == 0:
            return adapted_pred, {"source_merge_used": 0.0, "source_merge_count": float(adapted_scores.numel())}
        if adapted_scores.numel() == 0:
            fused = {
                "scores": base_scores,
                "labels": base_labels,
                "boxes": base_boxes,
                "diagnostics": dict(adapted_pred.get("diagnostics", {})),
            }
            return fused, {"source_merge_used": 1.0, "source_merge_count": float(base_scores.numel())}
        if self.source_merge_max_adapt_add > 0:
            base_scores_out = (base_scores * self.source_merge_base_score_scale).clone()
            base_labels_out = base_labels.clone()
            base_boxes_out = base_boxes.clone()
            added_scores: list[torch.Tensor] = []
            added_labels: list[torch.Tensor] = []
            added_boxes: list[torch.Tensor] = []
            refined_count = 0
            order = adapted_scores.argsort(descending=True)
            for idx in order:
                if len(added_scores) >= self.source_merge_max_adapt_add:
                    break
                score = adapted_scores[idx]
                if float(score) < self.source_merge_adapt_min_score:
                    continue
                label = adapted_labels[idx]
                box = adapted_boxes[idx]
                same_base = base_labels == label
                calibrated_score = score * self.source_merge_adapt_score_scale + self.source_merge_adapt_score_boost
                if self.source_merge_adapt_score_floor > 0.0:
                    calibrated_score = torch.maximum(
                        calibrated_score,
                        torch.as_tensor(self.source_merge_adapt_score_floor, dtype=calibrated_score.dtype),
                    )
                if same_base.any() and self.source_merge_refine_box_weight > 0.0:
                    base_indices = torch.nonzero(same_base, as_tuple=False).flatten()
                    same_boxes = base_boxes_out[base_indices]
                    lt = torch.maximum(box[:2], same_boxes[:, :2])
                    rb = torch.minimum(box[2:], same_boxes[:, 2:])
                    wh = (rb - lt).clamp_min(0.0)
                    inter = wh[:, 0] * wh[:, 1]
                    area_box = (box[2] - box[0]).clamp_min(0.0) * (box[3] - box[1]).clamp_min(0.0)
                    area_ref = (same_boxes[:, 2] - same_boxes[:, 0]).clamp_min(0.0) * (same_boxes[:, 3] - same_boxes[:, 1]).clamp_min(0.0)
                    ious = inter / (area_box + area_ref - inter).clamp_min(1e-6)
                    local_max, local_arg = ious.max(dim=0)
                    if float(local_max.item()) >= self.source_merge_refine_iou:
                        base_idx = base_indices[int(local_arg.item())]
                        weight = max(0.0, min(1.0, self.source_merge_refine_box_weight))
                        base_boxes_out[base_idx] = ((1.0 - weight) * base_boxes_out[base_idx] + weight * box).clamp(0.0, 1.0)
                        if self.source_merge_refine_score_scale > 0.0:
                            base_scores_out[base_idx] = torch.maximum(
                                base_scores_out[base_idx],
                                (calibrated_score * self.source_merge_refine_score_scale).clamp(0.0, 1.0),
                            )
                        refined_count += 1
                        continue
                ref_boxes = [base_boxes_out[same_base]]
                if added_boxes:
                    added_same = [b.reshape(1, 4) for b, l in zip(added_boxes, added_labels) if int(l.item()) == int(label.item())]
                    if added_same:
                        ref_boxes.append(torch.cat(added_same, dim=0))
                refs = torch.cat([item for item in ref_boxes if item.numel()], dim=0) if any(item.numel() for item in ref_boxes) else torch.zeros((0, 4))
                if refs.numel():
                    lt = torch.maximum(box[:2], refs[:, :2])
                    rb = torch.minimum(box[2:], refs[:, 2:])
                    wh = (rb - lt).clamp_min(0.0)
                    inter = wh[:, 0] * wh[:, 1]
                    area_box = (box[2] - box[0]).clamp_min(0.0) * (box[3] - box[1]).clamp_min(0.0)
                    area_ref = (refs[:, 2] - refs[:, 0]).clamp_min(0.0) * (refs[:, 3] - refs[:, 1]).clamp_min(0.0)
                    max_iou = float((inter / (area_box + area_ref - inter).clamp_min(1e-6)).max().item())
                    if max_iou > self.source_merge_iou:
                        continue
                added_scores.append(calibrated_score.clamp(0.0, 1.0).reshape(1))
                added_labels.append(label.reshape(1))
                added_boxes.append(box.reshape(1, 4))
            out_scores = [base_scores_out]
            out_labels = [base_labels_out]
            out_boxes = [base_boxes_out]
            if added_scores:
                out_scores.append(torch.cat(added_scores))
                out_labels.append(torch.cat(added_labels))
                out_boxes.append(torch.cat(added_boxes, dim=0))
            scores = torch.cat(out_scores).clamp(0.0, 1.0)
            labels = torch.cat(out_labels)
            boxes = torch.cat(out_boxes, dim=0).clamp(0.0, 1.0)
            order = scores.argsort(descending=True)
            if self.source_merge_topk > 0:
                order = order[: self.source_merge_topk]
            fused = {
                "scores": scores[order],
                "labels": labels[order],
                "boxes": boxes[order],
                "diagnostics": dict(adapted_pred.get("diagnostics", {})),
            }
            return fused, {
                "source_merge_used": 1.0,
                "source_merge_count": float(order.numel()),
                "source_merge_base_count": float(base_scores.numel()),
                "source_merge_adapt_count": float(adapted_scores.numel()),
                "source_merge_adapt_added": float(len(added_scores)),
                "source_merge_refined": float(refined_count),
            }
        scores = torch.cat(
            (
                base_scores * self.source_merge_base_score_scale,
                adapted_scores * self.source_merge_adapt_score_scale,
            )
        ).clamp(0.0, 1.0)
        labels = torch.cat((base_labels, adapted_labels))
        boxes = torch.cat((base_boxes, adapted_boxes)).clamp(0.0, 1.0)
        keep_parts = []
        for label in labels.unique(sorted=True):
            mask = labels == label
            idx = torch.nonzero(mask, as_tuple=False).flatten()
            kept_local = _nms_xyxy(boxes[idx], scores[idx], self.source_merge_iou)
            if kept_local.numel():
                keep_parts.append(idx[kept_local])
        if not keep_parts:
            fused = _empty_prediction()
            fused["diagnostics"] = dict(adapted_pred.get("diagnostics", {}))
            return fused, {"source_merge_used": 1.0, "source_merge_count": 0.0}
        keep = torch.cat(keep_parts)
        order = scores[keep].argsort(descending=True)
        if self.source_merge_topk > 0:
            order = order[: self.source_merge_topk]
        keep = keep[order]
        fused = {
            "scores": scores[keep],
            "labels": labels[keep],
            "boxes": boxes[keep],
            "diagnostics": dict(adapted_pred.get("diagnostics", {})),
        }
        return fused, {
            "source_merge_used": 1.0,
            "source_merge_count": float(keep.numel()),
            "source_merge_base_count": float(base_scores.numel()),
            "source_merge_adapt_count": float(adapted_scores.numel()),
        }

    def _source_guard_or_merge(
        self,
        base_pred: dict[str, torch.Tensor],
        adapted_pred: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        base_scores = base_pred.get("scores", torch.empty(0)).detach().float().cpu()
        base_boxes = base_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        adapted_scores = adapted_pred.get("scores", torch.empty(0)).detach().float().cpu()
        adapted_boxes = adapted_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        base_quality = self._quality(base_scores, base_boxes)
        adapted_quality = self._quality(adapted_scores, adapted_boxes)
        base_count = float(base_scores.numel())
        adapted_count = float(adapted_scores.numel())
        guard_triggered = False
        count_overflow = False
        if self.source_guard_enabled and base_count > 0:
            quality_ok = adapted_quality >= base_quality * self.source_guard_min_quality_ratio
            count_ok = adapted_count >= base_count * self.source_guard_min_count_ratio
            count_overflow = (
                self.source_guard_max_count_ratio > 0.0
                and adapted_count > base_count * self.source_guard_max_count_ratio
            )
            guard_triggered = count_overflow or not (quality_ok and count_ok)
            if count_overflow and self.source_guard_overflow_mode == "merge":
                out, merge_diag = self._source_adapted_fusion(base_pred, adapted_pred)
                out["diagnostics"] = dict(out.get("diagnostics", {}))
                out["diagnostics"].update(
                    {
                        "source_guard_triggered": 1.0,
                        "source_guard_overflow_mode_merge": 1.0,
                        "source_quality": float(base_quality),
                        "adapted_quality": float(adapted_quality),
                        "source_guard_base_count": base_count,
                        "source_guard_adapt_count": adapted_count,
                        "source_guard_count_overflow": 1.0,
                        **merge_diag,
                    }
                )
                return out
        if guard_triggered:
            out = {
                "scores": base_scores,
                "labels": base_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu(),
                "boxes": base_boxes,
                "diagnostics": dict(adapted_pred.get("diagnostics", {})),
            }
            out["diagnostics"].update(
                {
                    "source_guard_triggered": 1.0,
                    "source_quality": float(base_quality),
                    "adapted_quality": float(adapted_quality),
                    "source_guard_base_count": base_count,
                    "source_guard_adapt_count": adapted_count,
                    "source_guard_count_overflow": 1.0 if count_overflow else 0.0,
                }
            )
            return out
        out = adapted_pred
        merge_diag: dict[str, float] = {"source_merge_used": 0.0}
        if self.source_merge_enabled:
            out, merge_diag = self._source_adapted_fusion(base_pred, adapted_pred)
        out["diagnostics"] = dict(out.get("diagnostics", {}))
        out["diagnostics"].update(
            {
                "source_guard_triggered": 0.0,
                "source_quality": float(base_quality),
                "adapted_quality": float(adapted_quality),
                "source_guard_count_overflow": 0.0,
                **merge_diag,
            }
        )
        return out

    def _adapt_prediction(self, pred: dict[str, torch.Tensor], threshold: float) -> dict[str, torch.Tensor]:
        scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
        labels = pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        boxes = pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        if scores.numel() == 0:
            z = self._combine_image_cue(self._drift_embedding(scores, boxes, labels))
            alpha, created, replaced = self._route(z, 0.0)
            return _empty_prediction() | {
                "diagnostics": {
                    "active_experts": float(len(self.prototypes)),
                    "created_experts": float(created),
                    "replaced_experts": float(replaced),
                    "cumulative_created_experts": float(self.created_total),
                    "cumulative_replaced_experts": float(self.replaced_total),
                }
            }
        quality = self._quality(scores, boxes)
        z = self._combine_image_cue(self._drift_embedding(scores, boxes, labels))
        alpha, created, replaced = self._route(z, quality)
        router_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        center = scores.mean()
        low_quality = max(0.0, 1.0 - quality)
        score_delta = self.score_strength * router_conf * (0.35 + low_quality) * (scores - center)
        adapted_scores = (scores + score_delta).clamp(0.0, 1.0)
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
        area = wh[:, 0] * wh[:, 1]
        small = (area < (32.0 * 32.0) / (512.0 * 512.0)).float()
        sparse = torch.full_like(scores, max(0.0, 1.0 - float(scores.numel()) / 35.0))
        box_scale = (1.0 + self.box_strength * router_conf * (0.70 * small + 0.30 * sparse)).clamp(1.0, 1.035)
        adapted_boxes = _expand_xyxy(boxes, box_scale)
        keep = adapted_scores >= float(threshold) * self.threshold_scale
        if keep.sum() == 0:
            return _empty_prediction() | {
                "diagnostics": {
                    "active_experts": float(len(self.prototypes)),
                    "created_experts": float(created),
                    "replaced_experts": float(replaced),
                    "cumulative_created_experts": float(self.created_total),
                    "cumulative_replaced_experts": float(self.replaced_total),
                    "router_max_weight": router_conf,
                    "backbone_dkr_quality": quality,
                    "base_count": float(scores.numel()),
                    "adapted_count": 0.0,
                }
            }
        order = adapted_scores[keep].argsort(descending=True)
        out_scores = adapted_scores[keep][order]
        out_labels = labels[keep][order]
        out_boxes = adapted_boxes[keep][order]
        return {
            "scores": out_scores,
            "labels": out_labels,
            "boxes": out_boxes,
            "diagnostics": {
                "active_experts": float(len(self.prototypes)),
                "created_experts": float(created),
                "replaced_experts": float(replaced),
                "cumulative_created_experts": float(self.created_total),
                "cumulative_replaced_experts": float(self.replaced_total),
                "router_max_weight": router_conf,
                "router_entropy": float(-(alpha * alpha.clamp_min(1e-8).log()).sum().item()) if alpha.numel() else 0.0,
                "backbone_dkr_quality": quality,
                "base_count": float(scores.numel()),
                "adapted_count": float(out_scores.numel()),
                "mean_score_diff": float((adapted_scores - scores).abs().mean().item()),
                "max_box_diff": float((adapted_boxes - boxes).abs().max().item()) if boxes.numel() else 0.0,
            },
        }

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        base_threshold = max(1e-5, float(threshold) * self.candidate_threshold_scale)
        if self.image_cue_enabled:
            self._active_image_cue = self._image_cue_embedding(Image.open(image_path).convert("RGB"))
        else:
            self._active_image_cue = None
        base_pred = self.base.predict(image_path, base_threshold)
        adapted = self._adapt_prediction(base_pred, threshold)
        multiview_count = 0
        multiview_candidates = 0
        trigger_diag: dict[str, float] = {"multiview_trigger_enabled": 0.0, "multiview_triggered": float(bool(self.multiview_views))}
        threshold_source_pred: dict[str, torch.Tensor] | None = None
        needs_threshold_source = (
            bool(self.multiview_views)
            and (self.multiview_trigger_max_quality >= 0.0 or self.multiview_trigger_max_count > 0)
        ) or self.source_guard_enabled or self.source_merge_enabled
        if needs_threshold_source:
            threshold_source_pred = base_pred if abs(base_threshold - float(threshold)) < 1e-8 else self.base.predict(image_path, threshold)
        should_multiview = False
        if self.multiview_views:
            should_multiview, trigger_diag = self._should_run_multiview(threshold_source_pred or base_pred)
        if should_multiview:
            view_threshold = max(1e-5, float(threshold) * self.multiview_threshold_scale)
            view_preds = []
            for view in self.multiview_views:
                view_pred = self._predict_augmented_view(image_path, view_threshold, view)
                if view_pred.get("scores", torch.empty(0)).numel():
                    view_preds.append(view_pred)
                    multiview_count += 1
                    multiview_candidates += int(view_pred["scores"].numel())
            if view_preds:
                diag = dict(adapted.get("diagnostics", {}))
                diag.update(
                    {
                        "multiview_enabled": 1.0,
                        "multiview_views_used": float(multiview_count),
                        "multiview_candidates": float(multiview_candidates),
                        **trigger_diag,
                    }
                )
                adapted = self._concat_predictions([adapted, *view_preds], diag)
        if self.source_guard_enabled or self.source_merge_enabled:
            source_pred = threshold_source_pred or base_pred
            out = self._source_guard_or_merge(source_pred, adapted)
            out["diagnostics"] = dict(out.get("diagnostics", {}))
            out["diagnostics"].update(
                {
                    "multiview_enabled": float(bool(self.multiview_views)),
                    "multiview_views_used": float(multiview_count),
                    "multiview_candidates": float(multiview_candidates),
                    **trigger_diag,
                }
            )
            return out
        adapted["diagnostics"] = dict(adapted.get("diagnostics", {}))
        adapted["diagnostics"].update(
            {
                "multiview_enabled": float(bool(self.multiview_views)),
                "multiview_views_used": float(multiview_count),
                "multiview_candidates": float(multiview_candidates),
                **trigger_diag,
            }
        )
        return adapted

    def warmup_batch(self, batch: dict[str, Any], image_root: str, threshold: float) -> dict[str, float]:
        file_name = batch["meta"][0]["file_name"]
        return self.predict(Path(image_root) / file_name, threshold).get("diagnostics", {})


class GenericRawDKR(GenericOutputDKR):
    """DKR before official post-processing for Hugging Face query detectors."""

    def _raw_embedding(self, logits: torch.Tensor, pred_boxes: torch.Tensor) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
        logits_2d = logits.detach()[0]
        boxes_2d = pred_boxes.detach()[0]
        if logits_2d.shape[-1] > 80:
            probs_all = torch.softmax(logits_2d, dim=-1)
            probs = probs_all[:, :-1]
            no_object = probs_all[:, -1]
            no_object_ratio = (no_object > 0.5).float().mean()
        else:
            probs = torch.sigmoid(logits_2d)
            no_object_ratio = torch.tensor(0.0, device=logits.device)
        conf, labels = probs.max(dim=-1)
        areas = (boxes_2d[:, 2].clamp_min(0.0) * boxes_2d[:, 3].clamp_min(0.0)).clamp(0.0, 1.0)
        entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1)
        entropy = entropy / math.log(max(probs.shape[-1], 2))
        high = (conf > 0.35).float().mean()
        small = (areas < (32.0 * 32.0) / (512.0 * 512.0)).float().mean()
        medium = ((areas >= (32.0 * 32.0) / (512.0 * 512.0)) & (areas < (96.0 * 96.0) / (512.0 * 512.0))).float().mean()
        large = (areas >= (96.0 * 96.0) / (512.0 * 512.0)).float().mean()
        z = torch.stack(
            (
                conf.mean(),
                conf.std(unbiased=False),
                conf.max(),
                high,
                entropy.mean(),
                small,
                medium,
                large,
            )
        )
        quality = float((0.56 * conf.topk(min(40, conf.numel())).values.mean() + 0.20 * high + 0.16 * (1.0 - entropy.mean()) + 0.08 * (1.0 - no_object_ratio)).item())
        return torch.nn.functional.normalize(z.float().cpu(), dim=0), quality, conf, labels

    def _adapt_raw_outputs(self, outputs: Any) -> tuple[Any, dict[str, float]]:
        logits = outputs.logits
        pred_boxes = outputs.pred_boxes
        z, quality, conf, labels = self._raw_embedding(logits, pred_boxes)
        alpha, created, replaced = self._route(z, quality)
        router_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        adapted_logits = logits.clone()
        adapted_boxes = pred_boxes.clone()
        if self.score_strength > 0:
            logits_2d = adapted_logits[0]
            fg_dim = logits_2d.shape[-1] - 1 if logits_2d.shape[-1] > 80 else logits_2d.shape[-1]
            low_quality = max(0.0, 1.0 - quality)
            recall_gate = (0.25 + 0.75 * (1.0 - conf).clamp(0.0, 1.0)).to(logits_2d.device)
            boost = self.score_strength * router_conf * (0.30 + low_quality) * recall_gate
            top_labels = labels.clamp(0, fg_dim - 1)
            logits_2d[:, :fg_dim].scatter_add_(1, top_labels[:, None].to(logits_2d.device), boost[:, None].to(logits_2d.device))
            if logits_2d.shape[-1] > fg_dim:
                logits_2d[:, -1] = logits_2d[:, -1] - 0.25 * boost.to(logits_2d.device)
        if self.box_strength > 0:
            boxes_2d = adapted_boxes[0]
            areas = (boxes_2d[:, 2].clamp_min(0.0) * boxes_2d[:, 3].clamp_min(0.0)).clamp(0.0, 1.0)
            small = (areas < (32.0 * 32.0) / (512.0 * 512.0)).float()
            scale = (1.0 + self.box_strength * router_conf * (0.65 * small + 0.15)).clamp(1.0, 1.03).to(boxes_2d.device)
            boxes_2d[:, 2:] = (boxes_2d[:, 2:] * scale[:, None]).clamp(1e-4, 1.0)
        adapted = SimpleNamespace(logits=adapted_logits, pred_boxes=adapted_boxes)
        diag = {
            "active_experts": float(len(self.prototypes)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "cumulative_created_experts": float(self.created_total),
            "cumulative_replaced_experts": float(self.replaced_total),
            "router_max_weight": router_conf,
            "router_entropy": float(-(alpha * alpha.clamp_min(1e-8).log()).sum().item()) if alpha.numel() else 0.0,
            "backbone_dkr_quality": quality,
            "mean_logit_diff": float((adapted_logits - logits).abs().mean().detach().cpu().item()),
            "max_box_raw_diff": float((adapted_boxes - pred_boxes).abs().max().detach().cpu().item()),
        }
        return adapted, diag

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = self.base.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.base.model(**inputs)
        adapted_outputs, diag = self._adapt_raw_outputs(outputs)
        pred = self.base._postprocess_and_map(adapted_outputs, width, height, threshold)
        pred["diagnostics"] = diag | {"adapted_count": float(pred["scores"].numel())}
        return pred


class V439FFNHookDKR(GenericOutputDKR):
    """Backbone-specific v439-style FFN/head knowledge fusion.

    This is deeper than the portable output/raw calibration wrappers: it hooks
    encoder FFNs, decoder FFNs, classification heads, and box heads before
    post-processing. The source detector stays frozen; only low-rank local
    delta parameters are updated during warm-up.
    """

    def __init__(self, base_detector: Any, args: argparse.Namespace, name: str, profile: str) -> None:
        super().__init__(base_detector, args, name)
        self.profile = profile
        self.v439_weight_delta_scale = float(getattr(args, "stream_v6_weight_delta_scale", 0.00031))
        self.v439_encoder_scale = float(getattr(args, "stream_v6_encoder_weight_scale", 0.75))
        self.v439_decoder_scale = float(getattr(args, "stream_v6_decoder_weight_scale", 1.05))
        self.v439_class_scale = float(getattr(args, "stream_v6_class_weight_scale", 1.02))
        self.v439_box_scale = float(getattr(args, "stream_v6_box_weight_scale", 0.82))
        self.v439_bias_scale = float(getattr(args, "stream_v6_bias_scale", 0.15))
        self.v439_delta_clamp = float(getattr(args, "stream_v6_delta_clamp", 0.0017))
        self.v439_rank = int(getattr(args, "stream_v6_trainable_delta_rank", 20))
        self.v439_trainable_delta_scale = float(getattr(args, "stream_v6_trainable_delta_scale", 3.0))
        self.v439_warmup_lr = float(getattr(args, "stream_v6_warmup_lr", 5e-5))
        self.v439_warmup_weight_decay = float(getattr(args, "stream_v6_warmup_weight_decay", 0.01))
        self.v439_warmup_grad_clip = float(getattr(args, "stream_v6_warmup_grad_clip", 1.0))
        self.v439_warmup_box_weight = float(getattr(args, "stream_v6_warmup_box_weight", 4.0))
        self.v439_anchor_weight = float(getattr(args, "stream_v376_warmup_anchor_weight", 0.005))
        self.v439_pseudo_warmup = bool(getattr(args, "stream_v6_pseudo_warmup", False))
        self.v439_pseudo_conf_thr = float(getattr(args, "warmup_pseudo_conf_thr", 0.50))
        self.v439_pseudo_topk = int(getattr(args, "warmup_pseudo_topk", 20))
        self.v439_pseudo_nms_iou = float(getattr(args, "warmup_pseudo_nms_iou", 0.50))
        self.v439_hook_scope = str(getattr(args, "stream_v6_hook_scope", "all") or "all").lower()
        self.v439_hooks_enabled = False
        self.v439_route_conf = 0.0
        self.v439_router_alpha = torch.zeros(0)
        self.v439_delta_params = nn.ParameterDict()
        self.v439_hook_specs: dict[str, tuple[str, nn.Linear]] = {}
        self.v439_handles = []
        self.v439_diag: dict[str, float] = {}
        self._register_v439_hooks()
        self.v439_delta_params.to(self.device)
        params = [p for p in self.v439_delta_params.parameters() if p.requires_grad]
        self.v439_optimizer = (
            torch.optim.AdamW(params, lr=self.v439_warmup_lr, weight_decay=self.v439_warmup_weight_decay)
            if params
            else None
        )

    @staticmethod
    def _safe_key(name: str) -> str:
        return name.replace(".", "__").replace("-", "_")

    def _module_kind(self, name: str, module: nn.Module) -> str:
        if not isinstance(module, nn.Linear):
            return ""
        if self.profile == "detr":
            if name.startswith("model.encoder.layers.") and ".mlp.fc" in name:
                return "encoder"
            if name.startswith("model.decoder.layers.") and ".mlp.fc" in name:
                return "decoder"
            if name == "class_labels_classifier":
                return "class"
            if name.startswith("bbox_predictor.layers."):
                return "box"
            return ""
        if self.profile in {"rtdetr", "rtdetrv2"}:
            if name.startswith("model.encoder.") and ".mlp.fc" in name:
                return "encoder"
            if name.startswith("model.decoder.layers.") and ".mlp.fc" in name:
                return "decoder"
            if name.startswith("model.decoder.class_embed."):
                return "class"
            if name.startswith("model.decoder.bbox_embed.") and ".layers." in name:
                return "box"
            return ""
        if self.profile == "dino":
            if name.startswith("model.transformer.encoder.layers.") and (name.endswith(".linear1") or name.endswith(".linear2")):
                return "encoder"
            if name.startswith("model.transformer.decoder.layers.") and (name.endswith(".linear1") or name.endswith(".linear2")):
                return "decoder"
            if ".class_embed." in name or name.endswith("enc_out_class_embed"):
                return "class"
            if ".bbox_embed." in name or ".enc_out_bbox_embed." in name:
                return "box"
            return ""
        return ""

    def _register_delta(self, key: str, module: nn.Linear) -> None:
        if self.v439_rank <= 0:
            return
        rank = max(1, min(self.v439_rank, int(module.in_features), int(module.out_features)))
        u = torch.empty(int(module.out_features), rank, device=self.device)
        v = torch.zeros(rank, int(module.in_features), device=self.device)
        nn.init.normal_(u, mean=0.0, std=1e-4)
        self.v439_delta_params[f"{key}__u"] = nn.Parameter(u)
        self.v439_delta_params[f"{key}__v"] = nn.Parameter(v)
        if module.bias is not None:
            self.v439_delta_params[f"{key}__b"] = nn.Parameter(torch.zeros(int(module.out_features), device=self.device))

    def _register_v439_hooks(self) -> None:
        model = self.base.wrapper if self.profile == "dino" else self.base.model
        for name, module in model.named_modules():
            kind = self._module_kind(name, module)
            if not kind:
                continue
            if not self._use_v439_hook(name, kind):
                continue
            key = self._safe_key(name)
            module._v439_delta_key = key
            self.v439_hook_specs[key] = (kind, module)
            self._register_delta(key, module)
            self.v439_handles.append(
                module.register_forward_hook(
                    lambda m, inp, out, hook_kind=kind: self._v439_linear_hook(m, inp, out, hook_kind)
                )
            )

    @staticmethod
    def _last_index_from_matches(name: str, pattern: str) -> int | None:
        matches = re.findall(pattern, name)
        if not matches:
            return None
        return int(matches[-1])

    def _is_last_v439_layer(self, name: str, kind: str) -> bool:
        if kind == "encoder":
            idx = self._last_index_from_matches(name, r"(?:encoder\.layers|aifi\.\d+\.layers)\.(\d+)")
            if idx is not None:
                return idx >= 5 if self.profile in {"detr", "dino"} else idx >= 0
            return True
        if kind == "decoder":
            idx = self._last_index_from_matches(name, r"decoder\.layers\.(\d+)")
            if idx is None:
                return True
            return idx >= 5
        if kind == "class":
            idx = self._last_index_from_matches(name, r"class_embed\.(\d+)")
            return idx is None or idx >= 5
        if kind == "box":
            idx = self._last_index_from_matches(name, r"bbox_embed\.(\d+)")
            return idx is None or idx >= 5
        return True

    def _use_v439_hook(self, name: str, kind: str) -> bool:
        scope = self.v439_hook_scope
        if scope in {"all", "full"}:
            return True
        if scope in {"head", "head_only"}:
            return kind in {"class", "box"} and self._is_last_v439_layer(name, kind)
        if scope in {"decoder_head", "last_decoder_head"}:
            return kind in {"decoder", "class", "box"} and self._is_last_v439_layer(name, kind)
        if scope in {"late", "last", "last_only"}:
            return self._is_last_v439_layer(name, kind)
        return True

    def _reset_v439_diag(self) -> None:
        self.v439_diag = {
            "v439_encoder_delta_norm": 0.0,
            "v439_decoder_delta_norm": 0.0,
            "v439_class_delta_norm": 0.0,
            "v439_box_delta_norm": 0.0,
            "v439_linear_hooks": float(len(self.v439_hook_specs)),
            "v439_trainable_params": float(sum(p.numel() for p in self.v439_delta_params.parameters())),
            "v439_hook_scope": 0.0,
        }

    def _trainable_delta(self, key: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        u = self.v439_delta_params.get(f"{key}__u")
        v = self.v439_delta_params.get(f"{key}__v")
        if u is None or v is None:
            return None, None
        return torch.matmul(u, v), self.v439_delta_params.get(f"{key}__b")

    def _stage_coeff(self, kind: str) -> float:
        if self.v439_router_alpha.numel() == 0:
            return 0.0
        base = self.v439_route_conf
        scale = {"encoder": 0.95, "decoder": 1.05, "class": 1.00, "box": 1.08}.get(kind, 1.0)
        return float(max(0.0, min(1.35, base * scale)))

    def _v439_linear_hook(self, module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor, kind: str) -> torch.Tensor:
        if not self.v439_hooks_enabled or not torch.is_tensor(output) or not inputs or not torch.is_tensor(inputs[0]):
            return output
        coeff = self._stage_coeff(kind)
        if coeff <= 0:
            return output
        scale_map = {
            "encoder": self.v439_encoder_scale,
            "decoder": self.v439_decoder_scale,
            "class": self.v439_class_scale,
            "box": self.v439_box_scale,
        }
        scale = self.v439_weight_delta_scale * scale_map[kind] * coeff
        weight = module.weight.detach()
        flat_std = weight.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-4)
        view_shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
        weight_norm = weight / flat_std.view(view_shape)
        delta_weight = (scale * weight_norm).clamp(-self.v439_delta_clamp, self.v439_delta_clamp)
        delta_bias = None
        if module.bias is not None:
            delta_bias = (self.v439_bias_scale * scale * module.bias.detach()).clamp(-self.v439_delta_clamp, self.v439_delta_clamp)
        delta = torch.nn.functional.linear(inputs[0], delta_weight, delta_bias)
        key = getattr(module, "_v439_delta_key", "")
        train_weight, train_bias = self._trainable_delta(key) if key else (None, None)
        if train_weight is not None:
            train_scale = self.v439_trainable_delta_scale * scale_map[kind] * coeff
            train_delta = torch.nn.functional.linear(
                inputs[0],
                (train_scale * train_weight).clamp(-self.v439_delta_clamp, self.v439_delta_clamp),
                (train_scale * train_bias).clamp(-self.v439_delta_clamp, self.v439_delta_clamp) if train_bias is not None else None,
            )
            delta = delta + train_delta
        self.v439_diag[f"v439_{kind}_delta_norm"] += float(delta.norm().detach().cpu())
        return output + delta

    def _map_warmup_labels(self, labels: dict[str, torch.Tensor], dino: bool = False) -> dict[str, torch.Tensor] | None:
        src_labels = labels["class_labels"].detach().cpu()
        boxes = labels["boxes"].detach().cpu()
        coco_cat_by_bdd = {bdd: coco for coco, bdd in COCO_ID_TO_BDD.items()}
        mapped_labels, mapped_boxes = [], []
        for label, box in zip(src_labels, boxes):
            mapped = coco_cat_by_bdd.get(int(label.item())) if dino else BDD_TO_COCO80.get(int(label.item()))
            if mapped is None:
                continue
            mapped_labels.append(mapped)
            mapped_boxes.append(box)
        if not mapped_labels:
            return None
        return {
            "class_labels": torch.tensor(mapped_labels, dtype=torch.long, device=self.device),
            "boxes": torch.stack(mapped_boxes).to(self.device),
        }

    def _pseudo_warmup_labels(self, outputs: Any, dino: bool) -> tuple[dict[str, torch.Tensor] | None, dict[str, float]]:
        logits = outputs.logits.detach()[0]
        boxes = outputs.pred_boxes.detach()[0].clamp(0.0, 1.0)
        probabilities = logits.sigmoid()
        allowed = sorted(COCO_ID_TO_BDD) if dino else MAPPED_COCO_CLASSES
        if not allowed:
            return None, {"v439_pseudo_label_count": 0.0}
        allowed_index = torch.tensor(allowed, dtype=torch.long, device=logits.device)
        allowed_probs = probabilities[:, allowed_index]
        scores, local_labels = allowed_probs.max(dim=-1)
        labels = allowed_index[local_labels]
        keep = scores >= self.v439_pseudo_conf_thr
        if not bool(keep.any()):
            return None, {"v439_pseudo_label_count": 0.0}
        scores = scores[keep]
        labels = labels[keep]
        boxes = boxes[keep]
        keep_indices: list[torch.Tensor] = []
        for label in labels.unique(sorted=True):
            class_indices = torch.nonzero(labels == label, as_tuple=False).flatten()
            xyxy = _cxcywh_to_xyxy(boxes[class_indices]).clamp(0.0, 1.0)
            selected = _nms_xyxy(xyxy, scores[class_indices], self.v439_pseudo_nms_iou).to(self.device)
            keep_indices.append(class_indices[selected])
        if not keep_indices:
            return None, {"v439_pseudo_label_count": 0.0}
        selected = torch.cat(keep_indices)
        selected = selected[scores[selected].argsort(descending=True)]
        if self.v439_pseudo_topk > 0:
            selected = selected[: self.v439_pseudo_topk]
        if selected.numel() == 0:
            return None, {"v439_pseudo_label_count": 0.0}
        selected_scores = scores[selected]
        return {
            "class_labels": labels[selected].long(),
            "boxes": boxes[selected],
        }, {
            "v439_pseudo_label_count": float(selected.numel()),
            "v439_pseudo_conf_mean": float(selected_scores.mean().cpu()),
            "v439_pseudo_conf_min": float(selected_scores.min().cpu()),
        }

    def _prepare_route_hf(self, image: Image.Image, threshold: float, update_bank: bool = True):
        width, height = image.size
        inputs = self.base.processor(images=image, return_tensors="pt").to(self.device)
        self.v439_hooks_enabled = False
        with torch.no_grad():
            outputs = self.base.model(**inputs)
            base_pred = self.base._postprocess_and_map(outputs, width, height, threshold)
            z = self._combine_image_cue(self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"]), image)
            quality = self._quality(base_pred["scores"], base_pred["boxes"])
            alpha, created, replaced = self._route(z, quality) if update_bank else (self.v439_router_alpha, 0, 0)
        self.v439_router_alpha = alpha.detach()
        self.v439_route_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        return inputs, outputs, base_pred, {"width": width, "height": height}, {
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "backbone_dkr_quality": float(quality),
            "router_max_weight": self.v439_route_conf,
            "router_entropy": float(-(alpha * alpha.clamp_min(1e-8).log()).sum().item()) if alpha.numel() else 0.0,
        }

    def _dino_tensor(self, image: Image.Image) -> torch.Tensor:
        from torchvision.transforms import functional as TF

        resized = TF.resize(image, (self.base.image_size, self.base.image_size))
        tensor = TF.to_tensor(resized)
        tensor = TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return tensor.unsqueeze(0).to(self.device)

    def _dino_postprocess(self, outputs: Any, threshold: float) -> dict[str, torch.Tensor]:
        from src.models.detector_wrapper import _clamp_boxes, _cxcywh_to_xyxy

        probs = outputs.logits.sigmoid()
        flat = probs.view(1, -1)
        k = min(300, flat.shape[-1])
        values, indices = flat.topk(k, dim=-1)
        query_indices = torch.div(indices, probs.shape[-1], rounding_mode="floor")
        labels = (indices % probs.shape[-1]).squeeze(0).detach().cpu()
        boxes_xyxy = _clamp_boxes(_cxcywh_to_xyxy(outputs.pred_boxes))
        gathered = torch.gather(boxes_xyxy, 1, query_indices.unsqueeze(-1).repeat(1, 1, 4)).squeeze(0).detach().cpu()
        scores = values.squeeze(0).detach().cpu()
        out_scores, out_labels, out_boxes = [], [], []
        for score, label, box in zip(scores, labels, gathered):
            if float(score) < threshold:
                continue
            mapped = _map_coco_label_to_bdd(int(label.item()))
            if mapped is None:
                continue
            out_scores.append(score)
            out_labels.append(mapped)
            out_boxes.append(box)
        if not out_scores:
            return _empty_prediction()
        return {
            "scores": torch.stack(out_scores),
            "labels": torch.tensor(out_labels, dtype=torch.long),
            "boxes": torch.stack(out_boxes).clamp(0.0, 1.0),
        }

    def _prepare_route_dino(self, image: Image.Image, threshold: float, update_bank: bool = True):
        tensor = self._dino_tensor(image)
        self.v439_hooks_enabled = False
        with torch.no_grad():
            outputs = self.base.wrapper.forward(tensor, targets=None, query_delta=None)
            base_pred = self._dino_postprocess(outputs, threshold)
            z = self._combine_image_cue(self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"]), image)
            quality = self._quality(base_pred["scores"], base_pred["boxes"])
            alpha, created, replaced = self._route(z, quality) if update_bank else (self.v439_router_alpha, 0, 0)
        self.v439_router_alpha = alpha.detach()
        self.v439_route_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        return tensor, outputs, base_pred, {}, {
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "backbone_dkr_quality": float(quality),
            "router_max_weight": self.v439_route_conf,
            "router_entropy": float(-(alpha * alpha.clamp_min(1e-8).log()).sum().item()) if alpha.numel() else 0.0,
        }

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        self._reset_v439_diag()
        image = Image.open(image_path).convert("RGB")
        if self.profile == "dino":
            tensor, _base_outputs, base_pred, _meta, route_diag = self._prepare_route_dino(image, threshold, update_bank=True)
            self.v439_hooks_enabled = True
            outputs = self.base.wrapper.forward(tensor, targets=None, query_delta=None)
            self.v439_hooks_enabled = False
            pred = self._dino_postprocess(outputs, threshold)
        else:
            inputs, _base_outputs, base_pred, meta, route_diag = self._prepare_route_hf(image, threshold, update_bank=True)
            self.v439_hooks_enabled = True
            outputs = self.base.model(**inputs)
            self.v439_hooks_enabled = False
            pred = self.base._postprocess_and_map(outputs, int(meta["width"]), int(meta["height"]), threshold)
        pred["diagnostics"] = {
            **route_diag,
            **self.v439_diag,
            "active_experts": float(len(self.prototypes)),
            "cumulative_created_experts": float(self.created_total),
            "cumulative_replaced_experts": float(self.replaced_total),
            "base_count": float(base_pred["scores"].numel()),
            "adapted_count": float(pred["scores"].numel()),
            "v439_backbone_specific_ffn": 1.0,
        }
        return self._source_guard_or_merge(base_pred, pred)

    def warmup_batch(self, batch: dict[str, Any], image_root: str, threshold: float) -> dict[str, float]:
        if self.v439_optimizer is None:
            file_name = batch["meta"][0]["file_name"]
            return self.predict(Path(image_root) / file_name, threshold).get("diagnostics", {})
        self._reset_v439_diag()
        file_name = batch["meta"][0]["file_name"]
        image = Image.open(Path(image_root) / file_name).convert("RGB")
        if self.profile == "dino":
            tensor, base_outputs, _base_pred, _meta, route_diag = self._prepare_route_dino(image, threshold, update_bank=True)
            pseudo_diag: dict[str, float] = {}
            if self.v439_pseudo_warmup:
                mapped, pseudo_diag = self._pseudo_warmup_labels(base_outputs, dino=True)
            else:
                mapped = self._map_warmup_labels(batch["labels"][0], dino=True)
            if mapped is None:
                return {"v439_warmup_skipped": 1.0, **route_diag, **pseudo_diag}
            self.v439_hooks_enabled = True
            outputs = self.base.wrapper.forward(tensor, targets=[mapped], query_delta=None)
            self.v439_hooks_enabled = False
        else:
            inputs, base_outputs, _base_pred, _meta, route_diag = self._prepare_route_hf(image, threshold, update_bank=True)
            pseudo_diag = {}
            if self.v439_pseudo_warmup:
                mapped, pseudo_diag = self._pseudo_warmup_labels(base_outputs, dino=False)
            else:
                mapped = self._map_warmup_labels(batch["labels"][0], dino=False)
            if mapped is None:
                return {"v439_warmup_skipped": 1.0, **route_diag, **pseudo_diag}
            self.v439_hooks_enabled = True
            outputs = self.base.model(**inputs, labels=[mapped])
            self.v439_hooks_enabled = False
        loss = getattr(outputs, "loss", None)
        if loss is None:
            loss_dict = getattr(outputs, "loss_dict", {})
            if isinstance(loss_dict, dict) and loss_dict:
                loss = sum(value for value in loss_dict.values() if torch.is_tensor(value))
        if loss is None or not torch.is_tensor(loss) or not torch.isfinite(loss):
            return {"v439_warmup_skipped": 1.0, **route_diag, **pseudo_diag}
        if self.v439_anchor_weight > 0 and hasattr(outputs, "pred_boxes") and hasattr(base_outputs, "pred_boxes"):
            loss = loss + self.v439_anchor_weight * torch.nn.functional.l1_loss(outputs.pred_boxes, base_outputs.pred_boxes.detach())
        self.v439_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.v439_warmup_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.v439_delta_params.parameters(), self.v439_warmup_grad_clip)
        self.v439_optimizer.step()
        return {
            "v439_warmup_skipped": 0.0,
            "v439_warmup_loss": float(loss.detach().cpu()),
            **route_diag,
            **pseudo_diag,
            **self.v439_diag,
        }


class LegacyDINO:
    """Official DINO wrapper backed by src.models.detector_wrapper.QueryDetectorWrapper."""

    def __init__(self, checkpoint_path: str, config_file: str, device: torch.device, image_size: int = 800) -> None:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"DINO checkpoint is required for dino_official: {checkpoint}")
        from src.models.detector_wrapper import QueryDetectorWrapper

        cfg = {
            "experiment": {"device": str(device), "seed": 2026},
            "detector": {
                "backbone": "dino",
                "repo_root": "external/DINO",
                "config_file": config_file,
                "checkpoint_path": str(checkpoint),
                "num_queries": 900,
                "num_classes": 91,
                "query_dim": 256,
                "decode_score_threshold": 0.001,
            },
        }
        self.wrapper = QueryDetectorWrapper(cfg).to(device).eval()
        self.wrapper.freeze_backbone_and_transformer()
        self.device = device
        self.image_size = int(image_size)

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        from torchvision.transforms import functional as TF
        from src.models.detector_wrapper import _clamp_boxes, _cxcywh_to_xyxy

        image = Image.open(image_path).convert("RGB")
        resized = TF.resize(image, (self.image_size, self.image_size))
        tensor = TF.to_tensor(resized)
        tensor = TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        tensor = tensor.unsqueeze(0).to(self.device)
        outputs = self.wrapper.forward(tensor, targets=None, query_delta=None)
        probs = outputs.logits.sigmoid()
        flat = probs.view(1, -1)
        k = min(300, flat.shape[-1])
        values, indices = flat.topk(k, dim=-1)
        query_indices = torch.div(indices, probs.shape[-1], rounding_mode="floor")
        labels = (indices % probs.shape[-1]).squeeze(0).detach().cpu()
        boxes_xyxy = _clamp_boxes(_cxcywh_to_xyxy(outputs.pred_boxes))
        gathered = torch.gather(boxes_xyxy, 1, query_indices.unsqueeze(-1).repeat(1, 1, 4)).squeeze(0).detach().cpu()
        scores = values.squeeze(0).detach().cpu()
        out_scores, out_labels, out_boxes = [], [], []
        for score, label, box in zip(scores, labels, gathered):
            if float(score) < threshold:
                continue
            mapped = _map_coco_label_to_bdd(int(label.item()))
            if mapped is None:
                continue
            out_scores.append(score)
            out_labels.append(mapped)
            out_boxes.append(box)
        if not out_scores:
            return _empty_prediction()
        return {
            "scores": torch.stack(out_scores),
            "labels": torch.tensor(out_labels, dtype=torch.long),
            "boxes": torch.stack(out_boxes).clamp(0.0, 1.0),
        }



class HFRTDetrV2EFTPLocal(HFRTDetrV2):
    """EFTP-style RT-DETRv2 adaptation with local-global MLP delta experts.

    This branch keeps the source detector frozen, copies it into a local model,
    updates only a small set of local FFN/head parameters, stores
    local-source parameter differences as black-box experts, and dynamically
    merges these experts before the local prediction branch.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device)
        from transformers import RTDetrV2ForObjectDetection

        self.source_model = self.model
        try:
            self.local_model = RTDetrV2ForObjectDetection.from_pretrained(model_id).to(device).eval()
        except Exception:
            self.local_model = RTDetrV2ForObjectDetection.from_pretrained(model_id, local_files_only=True).to(device).eval()
        for param in self.source_model.parameters():
            param.requires_grad_(False)
        for param in self.local_model.parameters():
            param.requires_grad_(False)
        self.eftp_target = str(getattr(args, "eftp_target", "last_decoder_head"))
        self.eftp_lr = float(getattr(args, "eftp_lr", 2e-5))
        self.eftp_weight_decay = float(getattr(args, "eftp_weight_decay", 0.01))
        self.eftp_tau_conf = float(getattr(args, "eftp_tau_conf", 0.45))
        self.eftp_pseudo_mode = str(getattr(args, "eftp_pseudo_mode", "soft"))
        self.eftp_lambda_box = float(getattr(args, "eftp_lambda_box", 1.0))
        self.eftp_lambda_ent = float(getattr(args, "eftp_lambda_ent", 0.01))
        self.eftp_output_blend = float(getattr(args, "eftp_output_blend", 0.65))
        self.eftp_delta_scale = float(getattr(args, "eftp_delta_scale", 0.75))
        self.eftp_delta_clip = float(getattr(args, "eftp_delta_clip", 0.02))
        self.eftp_max_experts = max(1, int(getattr(args, "eftp_max_experts", 8)))
        self.eftp_router_temperature = float(getattr(args, "eftp_router_temperature", 0.35))
        self.eftp_tau_new = float(getattr(args, "eftp_tau_new_expert", 0.78))
        self.eftp_min_quality = float(getattr(args, "eftp_min_quality", 0.28))
        self.eftp_min_delta_norm = float(getattr(args, "eftp_min_delta_norm", 1e-6))
        self.eftp_supervised_warmup = bool(getattr(args, "eftp_supervised_warmup", False))
        self.eftp_online_update = bool(getattr(args, "eftp_online_update", True))
        self.eftp_update_every = max(1, int(getattr(args, "eftp_update_every", 1)))
        self.eftp_replacement = str(getattr(args, "eftp_replacement", "fifo"))
        self.step = 0
        self.created_total = 0
        self.replaced_total = 0
        self.update_steps = 0
        self.skipped_updates = 0
        self.expert_bank: list[dict[str, Any]] = []
        self.last_route_alpha = torch.zeros(0, device=device)
        self.last_diag: dict[str, float] = {}

        selected = self._select_trainable_names()
        self.selected_names = selected
        for name, param in self.local_model.named_parameters():
            if name in selected:
                param.requires_grad_(True)
        trainable = [p for p in self.local_model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=self.eftp_lr, weight_decay=self.eftp_weight_decay) if trainable else None
        self.source_params = dict(self.source_model.named_parameters())
        self.local_params = dict(self.local_model.named_parameters())
        self.trainable_params = sum(p.numel() for p in trainable)
        self.total_params = sum(p.numel() for p in self.source_model.parameters())

    def _reset_local_selected_to_source(self) -> None:
        with torch.no_grad():
            for name in self.selected_names:
                self.local_params[name].copy_(self.source_params[name].detach())

    def _clip_local_delta(self) -> None:
        if self.eftp_delta_clip <= 0:
            return
        with torch.no_grad():
            for name in self.selected_names:
                src = self.source_params[name].detach()
                loc = self.local_params[name]
                delta = torch.nan_to_num(loc - src, nan=0.0, posinf=self.eftp_delta_clip, neginf=-self.eftp_delta_clip)
                loc.copy_(src + delta.clamp(-self.eftp_delta_clip, self.eftp_delta_clip))

    def _select_trainable_names(self) -> set[str]:
        names = []
        for name, _ in self.local_model.named_parameters():
            if self.eftp_target == "head_only":
                ok = name.startswith("model.decoder.class_embed.5.") or name.startswith("model.decoder.bbox_embed.5.")
            elif self.eftp_target == "decoder_only":
                ok = name.startswith("model.decoder.layers.5.mlp.")
            else:
                ok = (
                    name.startswith("model.decoder.layers.5.mlp.")
                    or name.startswith("model.decoder.class_embed.5.")
                    or name.startswith("model.decoder.bbox_embed.5.")
                )
            if ok:
                names.append(name)
        return set(names)

    @staticmethod
    def _photometric_strong(image: Image.Image) -> Image.Image:
        image = ImageEnhance.Brightness(image).enhance(0.82)
        image = ImageEnhance.Contrast(image).enhance(1.18)
        if min(image.size) >= 32:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        return image

    def _prepare(self, image: Image.Image):
        return self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)

    def _embedding(self, image: Image.Image, outputs: Any) -> torch.Tensor:
        image_feat = _image_retrieval_feature(image, bins=6, size=64).to(self.device)
        logits = outputs.logits.detach()
        boxes = outputs.pred_boxes.detach()
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=logits.device)
        probs = torch.sigmoid(logits[:, :, mapped_idx])
        conf, cls = probs.max(dim=-1)
        areas = (boxes[:, :, 2].clamp_min(0.0) * boxes[:, :, 3].clamp_min(0.0)) * (512.0 * 512.0)
        hist = torch.bincount(cls.flatten().to(torch.long).clamp(0, len(MAPPED_COCO_CLASSES) - 1), minlength=len(MAPPED_COCO_CLASSES)).float()
        hist = hist / hist.sum().clamp_min(1.0)
        det = torch.tensor(
            [
                float(conf.mean()),
                float(conf.std(unbiased=False)),
                float(conf.max()),
                float((conf > self.eftp_tau_conf).float().mean()),
                float((areas < 32.0 * 32.0).float().mean()),
                float(((areas >= 32.0 * 32.0) & (areas < 96.0 * 96.0)).float().mean()),
                float((areas >= 96.0 * 96.0).float().mean()),
                min(float(conf.numel()) / 300.0, 1.0),
            ],
            dtype=torch.float32,
            device=self.device,
        )
        return torch.nn.functional.normalize(torch.cat([image_feat, hist.to(self.device), det]), dim=0)

    def _quality_from_outputs(self, outputs: Any) -> float:
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=outputs.logits.device)
        conf = torch.sigmoid(outputs.logits.detach()[:, :, mapped_idx]).max(dim=-1).values
        high = (conf > self.eftp_tau_conf).float().mean()
        return float((0.65 * conf.mean() + 0.35 * high).clamp(0.0, 1.0))

    def _current_delta(self) -> tuple[dict[str, torch.Tensor], float]:
        deltas: dict[str, torch.Tensor] = {}
        sq = 0.0
        count = 0
        for name in self.selected_names:
            src = self.source_params[name].detach()
            loc = self.local_params[name].detach()
            if not torch.isfinite(loc).all():
                return {}, float("nan")
            delta = torch.nan_to_num((loc - src).float(), nan=0.0, posinf=self.eftp_delta_clip, neginf=-self.eftp_delta_clip).cpu()
            if self.eftp_delta_clip > 0:
                delta = delta.clamp(-self.eftp_delta_clip, self.eftp_delta_clip)
            deltas[name] = delta
            sq += float(delta.pow(2).sum())
            count += delta.numel()
        norm = math.sqrt(sq / max(count, 1))
        return deltas, norm

    def _snapshot_expert(self, z: torch.Tensor, quality: float) -> tuple[int, int, float]:
        deltas, delta_norm = self._current_delta()
        if not deltas or not math.isfinite(delta_norm):
            self._reset_local_selected_to_source()
            return 0, 0, float("nan")
        if delta_norm < self.eftp_min_delta_norm or quality < self.eftp_min_quality:
            return 0, 0, delta_norm
        created = 0
        replaced = 0
        proto = z.detach().float().cpu()
        if not self.expert_bank:
            self.expert_bank.append({"prototype": proto, "deltas": deltas, "quality": quality, "calls": 0.0, "age": self.step})
            self.created_total += 1
            return 1, 0, delta_norm
        sims = torch.stack([torch.dot(proto, item["prototype"].float()) for item in self.expert_bank])
        if float(sims.max()) < self.eftp_tau_new:
            item = {"prototype": proto, "deltas": deltas, "quality": quality, "calls": 0.0, "age": self.step}
            if len(self.expert_bank) < self.eftp_max_experts:
                self.expert_bank.append(item)
                created = 1
                self.created_total += 1
            else:
                if self.eftp_replacement == "least_used":
                    idx = min(range(len(self.expert_bank)), key=lambda i: float(self.expert_bank[i].get("calls", 0.0)))
                else:
                    idx = min(range(len(self.expert_bank)), key=lambda i: int(self.expert_bank[i].get("age", 0)))
                self.expert_bank[idx] = item
                replaced = 1
                self.replaced_total += 1
        else:
            idx = int(sims.argmax().item())
            item = self.expert_bank[idx]
            item["prototype"] = torch.nn.functional.normalize(0.95 * item["prototype"].float() + 0.05 * proto, dim=0)
            item["quality"] = 0.9 * float(item.get("quality", quality)) + 0.1 * quality
            item["deltas"] = deltas
        return created, replaced, delta_norm

    def _route(self, z: torch.Tensor) -> torch.Tensor:
        if not self.expert_bank:
            return torch.zeros(0, device=self.device)
        proto = z.detach().float().cpu()
        sims = torch.stack([torch.dot(proto, item["prototype"].float()) for item in self.expert_bank]).to(self.device)
        reliability = torch.tensor([float(item.get("quality", 0.5)) for item in self.expert_bank], dtype=torch.float32, device=self.device)
        logits = sims / max(self.eftp_router_temperature, 1e-4) + 0.35 * (reliability - 0.5)
        alpha = torch.softmax(logits, dim=0)
        for item, weight in zip(self.expert_bank, alpha.detach().cpu()):
            item["calls"] = float(item.get("calls", 0.0)) + float(weight)
        self.last_route_alpha = alpha.detach()
        return alpha

    def _apply_expert_merge(self, alpha: torch.Tensor) -> None:
        if alpha.numel() == 0:
            return
        with torch.no_grad():
            for name in self.selected_names:
                merged = torch.zeros_like(self.local_params[name], dtype=torch.float32)
                for weight, item in zip(alpha.detach().cpu(), self.expert_bank):
                    merged += float(weight) * item["deltas"][name].to(self.device, dtype=torch.float32)
                if self.eftp_delta_clip > 0:
                    merged = merged.clamp(-self.eftp_delta_clip, self.eftp_delta_clip)
                self.local_params[name].copy_(self.source_params[name].detach() + self.eftp_delta_scale * merged.to(self.local_params[name].dtype))

    def _map_warmup_labels(self, labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        src_labels = labels["class_labels"].detach().cpu()
        boxes = labels["boxes"].detach().cpu()
        mapped_labels, mapped_boxes = [], []
        for label, box in zip(src_labels, boxes):
            mapped = BDD_TO_COCO80.get(int(label.item()))
            if mapped is None:
                continue
            mapped_labels.append(mapped)
            mapped_boxes.append(box)
        if not mapped_labels:
            return None
        return {
            "class_labels": torch.tensor(mapped_labels, dtype=torch.long, device=self.device),
            "boxes": torch.stack(mapped_boxes).to(self.device),
        }

    def _consistency_update(self, image: Image.Image, source_outputs: Any, labels: dict[str, torch.Tensor] | None = None) -> dict[str, float]:
        if self.optimizer is None:
            return {"eftp_update_skipped": 1.0}
        strong = self._photometric_strong(image)
        inputs = self._prepare(strong)
        self.local_model.eval()
        if labels is not None and self.eftp_supervised_warmup:
            mapped = self._map_warmup_labels(labels)
            if mapped is not None:
                outputs = self.local_model(**inputs, labels=[mapped])
                loss = outputs.loss
            else:
                loss = None
        else:
            loss = None
        if loss is None:
            local_outputs = self.local_model(**inputs)
            mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=self.device)
            teacher_probs = torch.sigmoid(source_outputs.logits.detach()[:, :, mapped_idx])
            student_logits = local_outputs.logits[:, :, mapped_idx]
            conf = teacher_probs.max(dim=-1).values
            mask = conf > self.eftp_tau_conf
            if int(mask.sum().item()) == 0:
                self.skipped_updates += 1
                return {"eftp_update_skipped": 1.0, "eftp_pseudo_count": 0.0}
            if self.eftp_pseudo_mode == "hard":
                target_probs = torch.zeros_like(teacher_probs)
                top_cls = teacher_probs.argmax(dim=-1, keepdim=True)
                target_probs.scatter_(-1, top_cls, 1.0)
            else:
                target_probs = teacher_probs
            cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(student_logits[mask], target_probs[mask])
            box_loss = torch.nn.functional.l1_loss(local_outputs.pred_boxes[mask], source_outputs.pred_boxes.detach()[mask])
            probs = torch.sigmoid(student_logits[mask])
            ent = -(probs * probs.clamp_min(1e-6).log() + (1.0 - probs) * (1.0 - probs).clamp_min(1e-6).log()).mean()
            loss = cls_loss + self.eftp_lambda_box * box_loss + self.eftp_lambda_ent * ent
        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            self._reset_local_selected_to_source()
            self.skipped_updates += 1
            return {"eftp_update_skipped": 1.0, "eftp_loss": float("nan")}
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.local_model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        self._clip_local_delta()
        self.update_steps += 1
        return {"eftp_update_skipped": 0.0, "eftp_loss": float(loss.detach().cpu())}

    def warmup_batch(self, batch: dict[str, Any], image_root: str, threshold: float) -> dict[str, float]:
        file_name = batch["meta"][0]["file_name"]
        image = Image.open(Path(image_root) / file_name).convert("RGB")
        inputs = self._prepare(image)
        with torch.no_grad():
            source_outputs = self.source_model(**inputs)
        z = self._embedding(image, source_outputs)
        quality = self._quality_from_outputs(source_outputs)
        update_diag = self._consistency_update(image, source_outputs, labels=batch["labels"][0])
        created, replaced, delta_norm = self._snapshot_expert(z, quality)
        return {**update_diag, "eftp_warmup_created": float(created), "eftp_warmup_replaced": float(replaced), "eftp_delta_norm": float(delta_norm)}

    @torch.no_grad()
    def _merged_outputs(self, source_outputs: Any, local_outputs: Any) -> Any:
        blend = max(0.0, min(1.0, self.eftp_output_blend))
        logits = source_outputs.logits + blend * (local_outputs.logits - source_outputs.logits)
        pred_boxes = (source_outputs.pred_boxes + blend * (local_outputs.pred_boxes - source_outputs.pred_boxes)).clamp(0.0, 1.0)
        return SimpleNamespace(logits=logits, pred_boxes=pred_boxes)

    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = self._prepare(image)
        with torch.no_grad():
            source_outputs = self.source_model(**inputs)
            z = self._embedding(image, source_outputs)
            alpha = self._route(z)
            self._apply_expert_merge(alpha)
            local_outputs = self.local_model(**inputs)
            merged_outputs = self._merged_outputs(source_outputs, local_outputs)
            pred = self._postprocess_and_map(merged_outputs, width, height, threshold)
            base_pred = self._postprocess_and_map(source_outputs, width, height, threshold)
        update_diag: dict[str, float] = {}
        created = replaced = 0
        delta_norm = 0.0
        quality = self._quality_from_outputs(source_outputs)
        if self.eftp_online_update and self.step % self.eftp_update_every == 0:
            update_diag = self._consistency_update(image, source_outputs)
            created, replaced, delta_norm = self._snapshot_expert(z, quality)
        router_entropy = float(-(alpha * alpha.clamp_min(1e-8).log()).sum().detach().cpu()) if alpha.numel() else 0.0
        pred["diagnostics"] = {
            "active_experts": float(len(self.expert_bank)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "cumulative_created_experts": float(self.created_total),
            "cumulative_replaced_experts": float(self.replaced_total),
            "router_max_weight": float(alpha.max().detach().cpu()) if alpha.numel() else 0.0,
            "router_entropy": router_entropy,
            "router_effective_experts": float(1.0 / alpha.square().sum().clamp_min(1e-6).detach().cpu()) if alpha.numel() else 0.0,
            "base_count": float(base_pred["scores"].numel()),
            "adapted_count": float(pred["scores"].numel()),
            "mean_score_diff": float((pred["scores"].mean() - base_pred["scores"].mean()).abs()) if pred["scores"].numel() and base_pred["scores"].numel() else 0.0,
            "max_box_diff": float((merged_outputs.pred_boxes - source_outputs.pred_boxes).abs().max().detach().cpu()),
            "scene_quality": quality,
            "v6_trainable_params": float(self.trainable_params),
            "v6_trainable_delta_norm": float(delta_norm),
            "eftp_update_steps": float(self.update_steps),
            "eftp_skipped_updates": float(self.skipped_updates),
            **update_diag,
        }
        return pred


class Detectron2ViTDet:
    """Official Detectron2 ViTDet-B COCO detector on the shared bucket evaluator."""

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        d2_root = ROOT / "external/detectron2"
        config_link = d2_root / "detectron2/model_zoo/configs"
        config_src = d2_root / "configs"
        if not config_link.exists() and config_src.exists():
            try:
                config_link.symlink_to(Path("../../configs"))
            except FileExistsError:
                pass
        if str(d2_root) not in sys.path:
            sys.path.insert(0, str(d2_root))

        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import LazyConfig, instantiate
        from detectron2.data import transforms as T

        self.device = device
        self.config_path = Path(getattr(args, "vitdet_config", ""))
        self.weight_path = Path(getattr(args, "vitdet_weights", ""))
        self.min_size = int(getattr(args, "vitdet_min_size", 1024))
        self.max_size = int(getattr(args, "vitdet_max_size", 1024))
        if not self.config_path.exists():
            raise FileNotFoundError(f"ViTDet config not found: {self.config_path}")
        if not self.weight_path.exists():
            raise FileNotFoundError(f"ViTDet weights not found: {self.weight_path}")

        cfg = LazyConfig.load(str(self.config_path))
        self.model = instantiate(cfg.model).to(device).eval()
        DetectionCheckpointer(self.model).load(str(self.weight_path))
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._resize = T.ResizeShortestEdge(short_edge_length=self.min_size, max_size=self.max_size)

    def _run_model(self, image: Image.Image) -> dict[str, torch.Tensor]:
        rgb = image.convert("RGB")
        width, height = rgb.size
        array = np.asarray(rgb)[:, :, ::-1]
        resized = self._resize.get_transform(array).apply_image(array)
        tensor = torch.as_tensor(resized.astype("float32").transpose(2, 0, 1), device=self.device)
        with torch.no_grad():
            output = self.model([{"image": tensor, "height": height, "width": width}])[0]
        instances = output["instances"].to("cpu")
        if len(instances) == 0:
            return _empty_prediction()

        scores, labels, boxes = [], [], []
        for score, label, box in zip(instances.scores, instances.pred_classes, instances.pred_boxes.tensor):
            mapped = COCO80_TO_BDD.get(int(label.item()))
            if mapped is None:
                continue
            scores.append(score.detach().cpu())
            labels.append(mapped)
            boxes.append(box.detach().cpu())
        if not scores:
            return _empty_prediction()
        return {
            "scores": torch.stack(scores),
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": _normalize_xyxy(torch.stack(boxes), width, height),
        }

    def _post_filter(self, pred: dict[str, torch.Tensor], threshold: float) -> dict[str, torch.Tensor]:
        if pred["scores"].numel() == 0:
            return pred
        keep = pred["scores"] >= float(threshold)
        if keep.sum().item() == 0:
            return _empty_prediction()
        return {
            "scores": pred["scores"][keep],
            "labels": pred["labels"][keep],
            "boxes": pred["boxes"][keep],
        }

    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        return self._post_filter(self._run_model(image), threshold)


class Detectron2ViTDetDKR(Detectron2ViTDet):
    """Black-box DKR-style output adaptation for ViTDet.

    ViTDet's official ROI/head internals are Detectron2-specific, so this branch
    keeps the source detector frozen and routes image/prediction drift statistics
    through a dynamic expert bank that applies small class-score and pre-normalized
    box corrections after ViTDet inference.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.max_experts = int(getattr(args, "vitdet_dkr_max_experts", 8))
        self.temperature = float(getattr(args, "vitdet_dkr_router_temperature", 0.25))
        self.tau_new = float(getattr(args, "vitdet_dkr_tau_new_expert", 0.72))
        self.score_strength = float(getattr(args, "vitdet_dkr_score_strength", 0.018))
        self.box_strength = float(getattr(args, "vitdet_dkr_box_strength", 0.006))
        self.min_quality = float(getattr(args, "vitdet_dkr_min_quality", 0.28))
        self.prototypes: list[torch.Tensor] = []
        self.score_deltas: list[torch.Tensor] = []
        self.box_scales: list[torch.Tensor] = []
        self.calls: list[int] = []
        self.created_total = 0
        self.replaced_total = 0

    def _embedding(self, image: Image.Image, pred: dict[str, torch.Tensor]) -> torch.Tensor:
        image_feat = _image_retrieval_feature(image, bins=6, size=64)
        scores, labels, boxes = pred["scores"], pred["labels"], pred["boxes"]
        if scores.numel() == 0:
            det_feat = torch.zeros(20, dtype=torch.float32)
            det_feat[-1] = 1.0
        else:
            areas = ((boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)) * (512.0 * 512.0)
            hist = torch.bincount(labels.clamp(0, 9), minlength=10).float()
            hist = hist / hist.sum().clamp_min(1.0)
            det_feat = torch.cat(
                [
                    torch.tensor(
                        [
                            float(scores.mean()),
                            float(scores.std(unbiased=False)),
                            float(scores.max()),
                            min(float(scores.numel()) / 150.0, 1.0),
                            float((areas < 32.0 * 32.0).float().mean()),
                            float(((areas >= 32.0 * 32.0) & (areas < 96.0 * 96.0)).float().mean()),
                            float((areas >= 96.0 * 96.0).float().mean()),
                            float(areas.mean() / (512.0 * 512.0)),
                            float(areas.std(unbiased=False) / (512.0 * 512.0)),
                            1.0,
                        ],
                        dtype=torch.float32,
                    ),
                    hist,
                ]
            )
        return torch.nn.functional.normalize(torch.cat([image_feat, det_feat]).float(), dim=0)

    def _make_expert(self, z: torch.Tensor, pred: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        score_delta = torch.zeros(10, dtype=torch.float32)
        box_scale = torch.ones(4, dtype=torch.float32)
        if pred["scores"].numel() > 0:
            labels = pred["labels"].clamp(0, 9)
            scores = pred["scores"].float()
            for cls in labels.unique():
                mask = labels == cls
                cls_score = float(scores[mask].mean())
                score_delta[int(cls.item())] = max(0.0, 0.55 - cls_score)
            boxes = pred["boxes"]
            wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
            small_ratio = float(((wh[:, 0] * wh[:, 1]) * (512.0 * 512.0) < 32.0 * 32.0).float().mean())
            box_scale = torch.tensor([1.0 + 0.4 * small_ratio, 1.0 + 0.4 * small_ratio, 1.0 + 0.4 * small_ratio, 1.0 + 0.4 * small_ratio])
        return z.clone(), score_delta.clamp(0.0, 0.25), box_scale.clamp(1.0, 1.18)

    def _route(self, z: torch.Tensor, quality: float, pred: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int, int]:
        created = 0
        replaced = 0
        if not self.prototypes:
            proto, score_delta, box_scale = self._make_expert(z, pred)
            self.prototypes.append(proto)
            self.score_deltas.append(score_delta)
            self.box_scales.append(box_scale)
            self.calls.append(0)
            self.created_total += 1
            created = 1
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        if quality >= self.min_quality and float(sims.max()) < self.tau_new:
            proto, score_delta, box_scale = self._make_expert(z, pred)
            if len(self.prototypes) < self.max_experts:
                self.prototypes.append(proto)
                self.score_deltas.append(score_delta)
                self.box_scales.append(box_scale)
                self.calls.append(0)
                created = 1
                self.created_total += 1
            else:
                idx = min(range(len(self.calls)), key=lambda i: self.calls[i])
                self.prototypes[idx] = proto
                self.score_deltas[idx] = score_delta
                self.box_scales[idx] = box_scale
                self.calls[idx] = 0
                replaced = 1
                self.replaced_total += 1
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        alpha = torch.softmax(sims / max(self.temperature, 1e-4), dim=0)
        winner = int(alpha.argmax().item())
        self.calls[winner] += 1
        self.prototypes[winner] = torch.nn.functional.normalize(0.97 * self.prototypes[winner] + 0.03 * z, dim=0)
        return alpha, created, replaced

    def _apply_adaptation(self, pred: dict[str, torch.Tensor], alpha: torch.Tensor) -> dict[str, torch.Tensor]:
        if pred["scores"].numel() == 0:
            return pred
        score_delta = torch.stack(self.score_deltas[: alpha.numel()]).mul(alpha[:, None]).sum(dim=0)
        box_scale = torch.stack(self.box_scales[: alpha.numel()]).mul(alpha[:, None]).sum(dim=0)
        scores = pred["scores"].clone()
        labels = pred["labels"].clamp(0, 9)
        scores = (scores + self.score_strength * score_delta[labels]).clamp(0.0, 1.0)
        boxes = _expand_xyxy(pred["boxes"], torch.full((pred["boxes"].shape[0],), 1.0 + self.box_strength * float(box_scale.mean() - 1.0)))
        return {"scores": scores, "labels": pred["labels"], "boxes": boxes}

    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        base = self._run_model(image)
        z = self._embedding(image, base)
        quality = float(base["scores"].mean()) if base["scores"].numel() else 0.0
        alpha, created, replaced = self._route(z, quality, base)
        adapted = self._post_filter(self._apply_adaptation(base, alpha), threshold)
        adapted["diagnostics"] = {
            "active_experts": float(len(self.prototypes)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "cumulative_created_experts": float(self.created_total),
            "cumulative_replaced_experts": float(self.replaced_total),
            "router_max_weight": float(alpha.max()) if alpha.numel() else 0.0,
            "router_entropy": float(-(alpha * (alpha + 1e-8).log()).sum()) if alpha.numel() else 0.0,
            "router_effective_experts": float(torch.exp(-(alpha * (alpha + 1e-8).log()).sum())) if alpha.numel() else 0.0,
            "base_count": float(base["scores"].numel()),
            "adapted_count": float(adapted["scores"].numel()),
            "mean_score_diff": float((adapted["scores"].mean() - base["scores"].mean()).abs()) if adapted["scores"].numel() and base["scores"].numel() else 0.0,
            "max_box_diff": float((adapted["boxes"][: min(len(adapted["boxes"]), len(base["boxes"]))] - base["boxes"][: min(len(adapted["boxes"]), len(base["boxes"]))]).abs().max()) if adapted["boxes"].numel() and base["boxes"].numel() else 0.0,
        }
        return adapted


class ViTDetInternalDKRPredictor(nn.Module):
    """Internal ROI-head fusion wrapper for Detectron2 ViTDet.

    The frozen FastRCNNOutputLayers still produces the source logits and bbox
    deltas. This wrapper builds a black-box dynamic expert bank from ROI
    features and fuses expert residuals into the final classification logits and
    bbox regression deltas before Detectron2 postprocessing.
    """

    def __init__(
        self,
        base_predictor: nn.Module,
        max_experts: int = 8,
        temperature: float = 0.35,
        tau_new: float = 0.68,
        cls_strength: float = 0.045,
        box_strength: float = 0.012,
        min_quality: float = 0.18,
    ) -> None:
        super().__init__()
        self.base_predictor = base_predictor
        for param in self.base_predictor.parameters():
            param.requires_grad_(False)
        self.max_experts = max(1, int(max_experts))
        self.temperature = float(temperature)
        self.tau_new = float(tau_new)
        self.cls_strength = float(cls_strength)
        self.box_strength = float(box_strength)
        self.min_quality = float(min_quality)
        self.prototypes: list[torch.Tensor] = []
        self.cls_deltas: list[torch.Tensor] = []
        self.box_deltas: list[torch.Tensor] = []
        self.calls: list[int] = []
        self.created_total = 0
        self.replaced_total = 0
        self.last_diag: dict[str, float] = {}

    def _feature_embedding(self, x: torch.Tensor, scores: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        flat = x.detach()
        if flat.dim() > 2:
            flat = torch.flatten(flat, start_dim=1)
        if flat.numel() == 0:
            return torch.zeros(1, device=x.device)
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False)
        take = min(64, mean.numel())
        probs = torch.softmax(scores.detach(), dim=-1)
        fg = probs[:, :-1] if probs.shape[-1] > 1 else probs
        fg_conf, fg_cls = fg.max(dim=-1)
        hist_bins = min(16, max(1, fg.shape[-1]))
        hist = torch.bincount((fg_cls % hist_bins).to(torch.long), minlength=hist_bins).float()
        hist = hist / hist.sum().clamp_min(1.0)
        scalars = torch.tensor(
            [
                float(fg_conf.mean()) if fg_conf.numel() else 0.0,
                float(fg_conf.std(unbiased=False)) if fg_conf.numel() else 0.0,
                float(fg_conf.max()) if fg_conf.numel() else 0.0,
                min(float(fg_conf.numel()) / 1000.0, 1.0),
                float(deltas.detach().abs().mean()) if deltas.numel() else 0.0,
                float(deltas.detach().abs().max().clamp(max=10.0) / 10.0) if deltas.numel() else 0.0,
            ],
            device=x.device,
            dtype=torch.float32,
        )
        z = torch.cat([mean[:take], std[:take], hist.to(x.device), scalars]).float()
        return torch.nn.functional.normalize(z, dim=0)

    def _make_expert(
        self,
        z: torch.Tensor,
        scores: torch.Tensor,
        deltas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = torch.softmax(scores.detach(), dim=-1)
        cls_delta = torch.zeros(scores.shape[-1], device=scores.device, dtype=scores.dtype)
        if probs.shape[-1] > 1:
            fg = probs[:, :-1]
            fg_conf, fg_cls = fg.max(dim=-1)
            for cls in fg_cls.unique():
                cls_int = int(cls.item())
                mask = fg_cls == cls
                if cls_int < cls_delta.numel():
                    deficit = max(0.0, 0.62 - float(fg_conf[mask].mean()))
                    cls_delta[cls_int] = min(0.45, deficit)
            for coco_cls in MAPPED_COCO_CLASSES:
                if coco_cls < cls_delta.numel() - 1:
                    cls_delta[coco_cls] = max(cls_delta[coco_cls], torch.tensor(0.04, device=scores.device))
            cls_delta[-1] = -0.10 * float(cls_delta[:-1].mean()) if cls_delta.numel() > 1 else 0.0
        box_delta = torch.zeros(deltas.shape[-1], device=deltas.device, dtype=deltas.dtype)
        if box_delta.numel() >= 4:
            # Add a tiny class-agnostic width/height expansion in Fast R-CNN
            # delta space. This remains before box decoding/postprocess.
            if box_delta.numel() == 4:
                box_delta[2:4] = 1.0
            else:
                view = box_delta.view(-1, 4)
                view[:, 2:4] = 1.0
        return z.detach().clone(), cls_delta.detach().clone(), box_delta.detach().clone()

    def _route(
        self,
        z: torch.Tensor,
        quality: float,
        scores: torch.Tensor,
        deltas: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int]:
        created = 0
        replaced = 0
        if not self.prototypes:
            proto, cls_delta, box_delta = self._make_expert(z, scores, deltas)
            self.prototypes.append(proto)
            self.cls_deltas.append(cls_delta)
            self.box_deltas.append(box_delta)
            self.calls.append(0)
            self.created_total += 1
            created = 1
        sims = torch.stack([torch.dot(z, proto.to(z.device)) for proto in self.prototypes])
        if quality >= self.min_quality and float(sims.max()) < self.tau_new:
            proto, cls_delta, box_delta = self._make_expert(z, scores, deltas)
            if len(self.prototypes) < self.max_experts:
                self.prototypes.append(proto)
                self.cls_deltas.append(cls_delta)
                self.box_deltas.append(box_delta)
                self.calls.append(0)
                created = 1
                self.created_total += 1
            else:
                idx = min(range(len(self.calls)), key=lambda i: self.calls[i])
                self.prototypes[idx] = proto
                self.cls_deltas[idx] = cls_delta
                self.box_deltas[idx] = box_delta
                self.calls[idx] = 0
                replaced = 1
                self.replaced_total += 1
        sims = torch.stack([torch.dot(z, proto.to(z.device)) for proto in self.prototypes])
        alpha = torch.softmax(sims / max(self.temperature, 1e-4), dim=0)
        winner = int(alpha.argmax().item())
        self.calls[winner] += 1
        self.prototypes[winner] = torch.nn.functional.normalize(
            0.98 * self.prototypes[winner].to(z.device) + 0.02 * z,
            dim=0,
        ).detach()
        return alpha, created, replaced

    def forward(self, x: torch.Tensor):
        scores_base, deltas_base = self.base_predictor(x)
        z = self._feature_embedding(x, scores_base, deltas_base)
        probs = torch.softmax(scores_base.detach(), dim=-1)
        quality = float(probs[:, :-1].max(dim=-1).values.mean()) if probs.shape[-1] > 1 and probs.numel() else 0.0
        alpha, created, replaced = self._route(z, quality, scores_base, deltas_base)
        cls_delta = torch.stack([delta.to(scores_base.device) for delta in self.cls_deltas[: alpha.numel()]]).mul(alpha[:, None]).sum(dim=0)
        box_delta = torch.stack([delta.to(deltas_base.device) for delta in self.box_deltas[: alpha.numel()]]).mul(alpha[:, None]).sum(dim=0)
        scores = scores_base + self.cls_strength * cls_delta[None, :]
        deltas = deltas_base + self.box_strength * box_delta[None, :]
        entropy = float(-(alpha * (alpha + 1e-8).log()).sum()) if alpha.numel() else 0.0
        self.last_diag = {
            "active_experts": float(len(self.prototypes)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "cumulative_created_experts": float(self.created_total),
            "cumulative_replaced_experts": float(self.replaced_total),
            "router_max_weight": float(alpha.max()) if alpha.numel() else 0.0,
            "router_entropy": entropy,
            "router_effective_experts": float(torch.exp(torch.tensor(entropy))),
            "mean_score_diff": float((scores - scores_base).abs().mean()),
            "max_box_diff": float((deltas - deltas_base).abs().max()),
            "vitdet_internal_fusion": 1.0,
            "vitdet_roi_quality": quality,
        }
        return scores, deltas

    def inference(self, predictions, proposals):
        return self.base_predictor.inference(predictions, proposals)

    def losses(self, predictions, proposals):
        return self.base_predictor.losses(predictions, proposals)

    def predict_boxes(self, predictions, proposals):
        return self.base_predictor.predict_boxes(predictions, proposals)

    def predict_probs(self, predictions, proposals):
        return self.base_predictor.predict_probs(predictions, proposals)

    def predict_boxes_for_gt_classes(self, predictions, proposals):
        return self.base_predictor.predict_boxes_for_gt_classes(predictions, proposals)


class Detectron2ViTDetInternalDKR(Detectron2ViTDet):
    """ViTDet with internal dynamic expert fusion in the ROI prediction head."""

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self._install_internal_fusion(args)

    def _install_internal_fusion(self, args: argparse.Namespace) -> None:
        predictor = getattr(self.model.roi_heads, "box_predictor", None)
        if predictor is None:
            raise RuntimeError("ViTDet internal DKR requires roi_heads.box_predictor.")
        self.model.roi_heads.box_predictor = ViTDetInternalDKRPredictor(
            predictor,
            max_experts=int(getattr(args, "vitdet_dkr_max_experts", 8)),
            temperature=float(getattr(args, "vitdet_dkr_router_temperature", 0.35)),
            tau_new=float(getattr(args, "vitdet_dkr_tau_new_expert", 0.68)),
            cls_strength=float(getattr(args, "vitdet_internal_cls_strength", 0.045)),
            box_strength=float(getattr(args, "vitdet_internal_box_strength", 0.012)),
            min_quality=float(getattr(args, "vitdet_dkr_min_quality", 0.18)),
        ).to(self.device).eval()

    @property
    def _internal_predictor(self) -> ViTDetInternalDKRPredictor:
        return self.model.roi_heads.box_predictor

    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        pred = super().predict(image_path, threshold)
        diag = dict(getattr(self._internal_predictor, "last_diag", {}))
        diag["base_count"] = float(pred["scores"].numel())
        diag["adapted_count"] = float(pred["scores"].numel())
        pred["diagnostics"] = diag
        return pred


def _image_retrieval_feature(image: Image.Image, bins: int = 8, size: int = 64) -> torch.Tensor:
    image = image.convert("RGB").resize((size, size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    parts = []
    for channel in range(3):
        hist, _ = np.histogram(arr[..., channel], bins=bins, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32)
        hist /= max(float(hist.sum()), 1.0)
        parts.append(hist)
    gray = image.convert("L")
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    stat = ImageStat.Stat(gray)
    scalar = np.array(
        [
            float(stat.mean[0]) / 255.0,
            float(stat.stddev[0]) / 255.0,
            float(edges.mean()),
            float(edges.std()),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([*parts, scalar])
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return torch.tensor(vec, dtype=torch.float32)


def _clip_ready_image(image: Image.Image, size: int = 224) -> Image.Image:
    """Pad/resize images and tiny crops before CLIP feature extraction."""
    resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
    return ImageOps.pad(image.convert("RGB"), (size, size), method=resample, color=(0, 0, 0))


class HFRTDetrV2StreamV2(HFRTDetrV2):
    """Frozen RT-DETRv2 plus lightweight online output-side stream_v2 adaptation.

    The original project stream_v2 hooks decoder layers in the local RT-DETR
    implementation. Hugging Face RT-DETRv2 does not expose the same mutable
    decoder path here, so this branch ports the online drift routing, expert
    creation/replacement, and conservative head/box residual behavior at the
    final prediction output level.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device)
        self.max_experts = int(args.stream_v2_max_experts)
        self.tau_new = float(args.stream_v2_tau_new_expert)
        self.temperature = float(args.stream_v2_router_temperature)
        self.score_strength = float(args.stream_v2_score_strength)
        self.box_strength = float(args.stream_v2_box_strength)
        self.threshold_scale = float(args.stream_v2_threshold_scale)
        self.nms_iou = float(args.stream_v2_nms_iou)
        self.stream_v426_soft_nms_enabled = bool(getattr(args, "stream_v426_soft_nms_enabled", False))
        self.stream_v426_soft_nms_sigma = float(getattr(args, "stream_v426_soft_nms_sigma", 0.5))
        self.stream_v426_soft_nms_min_score = float(getattr(args, "stream_v426_soft_nms_min_score", 0.0))
        self.topk = int(args.stream_v2_topk)
        self.scene_aware_nms_enabled = bool(getattr(args, "stream_v8_scene_aware_nms_enabled", False))
        self.scene_aware_nms_iou = float(getattr(args, "stream_v8_scene_aware_nms_iou", 0.70))
        self.scene_aware_nms_skip_keywords = str(getattr(args, "stream_v8_scene_aware_nms_skip_keywords", "fog,visibility,overcast"))
        self.sparse_count = float(args.stream_v2_sparse_count)
        self.adapt_stage = str(args.stream_v2_adapt_stage)
        self.mapped_class_bias = float(args.stream_v2_mapped_class_bias)
        self.unmapped_class_suppression = float(args.stream_v2_unmapped_class_suppression)
        self.pre_box_size_strength = float(args.stream_v2_pre_box_size_strength)
        self.pre_box_size_clamp = float(args.stream_v2_pre_box_size_clamp)
        self.v170_recall_promotion_enabled = bool(getattr(args, "stream_v170_recall_promotion_enabled", False))
        self.v170_candidate_threshold_scale = float(getattr(args, "stream_v170_candidate_threshold_scale", 0.55))
        self.v170_candidate_min_score = float(getattr(args, "stream_v170_candidate_min_score", 0.02))
        self.v170_candidate_score_mul = float(getattr(args, "stream_v170_candidate_score_mul", 1.0))
        self.v170_candidate_score_bias = float(getattr(args, "stream_v170_candidate_score_bias", 0.0))
        self.v170_candidate_score_cap = float(getattr(args, "stream_v170_candidate_score_cap", 0.18))
        self.v170_candidate_max_promote = int(getattr(args, "stream_v170_candidate_max_promote", 12))
        self.v170_candidate_existing_iou = float(getattr(args, "stream_v170_candidate_existing_iou", 0.62))
        self.v170_candidate_nms_iou = float(getattr(args, "stream_v170_candidate_nms_iou", 0.50))
        self.v170_candidate_min_area = float(getattr(args, "stream_v170_candidate_min_area", 8.0))
        self.v170_candidate_max_area_ratio = float(getattr(args, "stream_v170_candidate_max_area_ratio", 0.60))
        self.step = 0
        self.prototypes: list[torch.Tensor] = []
        self.calls: list[int] = []
        self.reliability: list[float] = []

    def _drift_embedding(self, scores: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if scores.numel() == 0:
            return torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        areas = ((boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)) * (512.0 * 512.0)
        small = (areas < 32.0 * 32.0).float().mean()
        medium = ((areas >= 32.0 * 32.0) & (areas < 96.0 * 96.0)).float().mean()
        large = (areas >= 96.0 * 96.0).float().mean()
        vehicle = torch.isin(labels, torch.tensor([2, 3, 4, 5], dtype=labels.dtype)).float().mean()
        person_like = torch.isin(labels, torch.tensor([0, 1, 6, 7], dtype=labels.dtype)).float().mean()
        count = torch.tensor(min(float(scores.numel()) / 100.0, 1.0))
        z = torch.stack((scores.mean(), scores.std(unbiased=False), scores.max(), count, small, medium, large, 0.5 * vehicle + 0.5 * person_like))
        return torch.nn.functional.normalize(z.float(), dim=0)

    def _route(self, z: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        created = 0
        replaced = 0
        if not self.prototypes:
            self.prototypes.append(z.clone())
            self.calls.append(0)
            self.reliability.append(0.5)
            created = 1
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        if float(sims.max()) < self.tau_new:
            if len(self.prototypes) < self.max_experts:
                self.prototypes.append(z.clone())
                self.calls.append(0)
                self.reliability.append(0.5)
                created = 1
            else:
                scores = [rel + 0.05 * math.log1p(call) for rel, call in zip(self.reliability, self.calls)]
                replace_idx = min(range(len(scores)), key=lambda idx: scores[idx])
                self.prototypes[replace_idx] = z.clone()
                self.calls[replace_idx] = 0
                self.reliability[replace_idx] = 0.5
                replaced = 1
        sims = torch.stack([torch.dot(z, proto) for proto in self.prototypes])
        alpha = torch.softmax(sims / max(self.temperature, 1e-4), dim=0)
        winner = int(alpha.argmax().item())
        self.calls[winner] += 1
        self.prototypes[winner] = torch.nn.functional.normalize(0.95 * self.prototypes[winner] + 0.05 * z, dim=0)
        return alpha, created, replaced

    def _empty_with_diag(self, created: int = 0, replaced: int = 0) -> dict[str, torch.Tensor]:
        return _empty_prediction() | {
            "diagnostics": {
                "active_experts": float(len(self.prototypes)),
                "created_experts": float(created),
                "replaced_experts": float(replaced),
            }
        }

    def _recall_promote_predictions(
        self,
        adapted_outputs: Any,
        pred: dict[str, torch.Tensor],
        width: int,
        height: int,
        threshold: float,
        threshold_scale: float,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        diag = {
            "v170_recall_promotion_enabled": 1.0 if self.v170_recall_promotion_enabled else 0.0,
            "v170_candidate_count": 0.0,
            "v170_promoted_count": 0.0,
            "v170_candidate_threshold": 0.0,
            "adapted_count_after_recall": float(pred.get("scores", torch.empty(0)).numel()),
        }
        if not self.v170_recall_promotion_enabled or self.v170_candidate_max_promote <= 0:
            return pred, diag
        candidate_threshold = max(
            1e-5,
            float(threshold) * float(threshold_scale) * max(0.05, self.v170_candidate_threshold_scale),
        )
        diag["v170_candidate_threshold"] = float(candidate_threshold)
        low_pred = self._postprocess_and_map(adapted_outputs, width, height, candidate_threshold)
        scores = low_pred.get("scores", torch.empty(0))
        labels = low_pred.get("labels", torch.empty(0, dtype=torch.long))
        boxes = low_pred.get("boxes", torch.empty(0, 4))
        if not torch.is_tensor(scores) or scores.numel() == 0:
            return pred, diag
        scores = scores.detach().float().cpu()
        labels = labels.detach().long().cpu()
        boxes = boxes.detach().float().cpu()
        high_threshold = float(threshold) * float(threshold_scale)
        area_px = ((boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)) * float(width * height)
        valid = (
            (scores >= max(self.v170_candidate_min_score, candidate_threshold))
            & (scores < high_threshold)
            & (area_px >= self.v170_candidate_min_area)
            & (area_px <= self.v170_candidate_max_area_ratio * float(width * height))
        )
        if valid.sum() == 0:
            return pred, diag
        cand_scores = scores[valid]
        cand_labels = labels[valid]
        cand_boxes = boxes[valid]
        diag["v170_candidate_count"] = float(cand_scores.numel())

        pred_scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
        pred_labels = pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        pred_boxes = pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        keep_mask = torch.ones(cand_scores.numel(), dtype=torch.bool)
        if pred_boxes.numel() > 0:
            for label in cand_labels.unique():
                cand_mask = cand_labels == label
                pred_mask = pred_labels == label
                if pred_mask.sum() == 0:
                    continue
                iou = _pairwise_xyxy_iou(cand_boxes[cand_mask], pred_boxes[pred_mask])
                duplicate = iou.max(dim=1).values >= self.v170_candidate_existing_iou
                keep_mask[cand_mask.nonzero(as_tuple=False).flatten()[duplicate]] = False
        if keep_mask.sum() == 0:
            return pred, diag
        cand_scores = cand_scores[keep_mask]
        cand_labels = cand_labels[keep_mask]
        cand_boxes = cand_boxes[keep_mask]

        nms_chunks = []
        for label in cand_labels.unique():
            label_mask = cand_labels == label
            keep_idx = _nms_xyxy(cand_boxes[label_mask], cand_scores[label_mask], self.v170_candidate_nms_iou)
            nms_chunks.append(label_mask.nonzero(as_tuple=False).flatten()[keep_idx])
        if nms_chunks:
            keep = torch.cat(nms_chunks)
            keep = keep[cand_scores[keep].argsort(descending=True)]
        else:
            keep = cand_scores.argsort(descending=True)
        keep = keep[: max(0, self.v170_candidate_max_promote)]
        if keep.numel() == 0:
            return pred, diag
        promo_scores = (cand_scores[keep] * self.v170_candidate_score_mul + self.v170_candidate_score_bias).clamp(
            0.0,
            max(0.0, self.v170_candidate_score_cap),
        )
        promo_labels = cand_labels[keep]
        promo_boxes = cand_boxes[keep]
        if pred_scores.numel() > 0:
            out_scores = torch.cat((pred_scores, promo_scores))
            out_labels = torch.cat((pred_labels, promo_labels))
            out_boxes = torch.cat((pred_boxes, promo_boxes))
        else:
            out_scores, out_labels, out_boxes = promo_scores, promo_labels, promo_boxes
        order = out_scores.argsort(descending=True)
        pred = dict(pred)
        pred["scores"] = out_scores[order]
        pred["labels"] = out_labels[order]
        pred["boxes"] = out_boxes[order]
        diag["v170_promoted_count"] = float(promo_scores.numel())
        diag["adapted_count_after_recall"] = float(out_scores.numel())
        return pred, diag

    def _adapt_pre_postprocess(
        self,
        outputs: Any,
        width: int,
        height: int,
        threshold: float,
        base_pred_override: dict[str, torch.Tensor] | None = None,
        route_override: tuple[torch.Tensor, int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        base_pred = base_pred_override if base_pred_override is not None else self._postprocess_and_map(outputs, width, height, threshold)
        if base_pred["scores"].numel() == 0:
            z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
            _, created, replaced = route_override if route_override is not None else self._route(z)
            return self._empty_with_diag(created, replaced)

        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        alpha, created, replaced = route_override if route_override is not None else self._route(z)
        router_conf = float(alpha.max().item())
        base_count = int(base_pred["scores"].numel())
        sparse_value = 0.0

        logits_base = outputs.logits.detach()
        boxes_base = outputs.pred_boxes.detach()
        logits = logits_base.clone()
        pred_boxes = boxes_base.clone()
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=logits.device)
        mapped_probs = torch.sigmoid(logits[:, :, mapped_idx])

        difficulty = float(router_conf * sparse_value)
        if self.unmapped_class_suppression:
            class_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
            class_mask[mapped_idx] = True
            logits[:, :, ~class_mask] -= self.unmapped_class_suppression * difficulty
        if self.mapped_class_bias:
            logits[:, :, mapped_idx] += self.mapped_class_bias * difficulty
        if self.score_strength:
            centered = mapped_probs - mapped_probs.mean(dim=-1, keepdim=True)
            logits[:, :, mapped_idx] += self.score_strength * difficulty * centered

        if self.pre_box_size_strength:
            query_area = (boxes_base[:, :, 2].clamp_min(0.0) * boxes_base[:, :, 3].clamp_min(0.0)) * float(width * height)
            small_factor = (query_area < 32.0 * 32.0).float()
            medium_factor = ((query_area >= 32.0 * 32.0) & (query_area < 96.0 * 96.0)).float()
            box_scale = 1.0 + self.pre_box_size_strength * difficulty * (0.75 * small_factor + 0.25 * medium_factor)
            box_scale = box_scale.clamp(1.0 - self.pre_box_size_clamp, 1.0 + self.pre_box_size_clamp)
            pred_boxes[:, :, 2:] = (pred_boxes[:, :, 2:] * box_scale.unsqueeze(-1)).clamp(1e-4, 1.0)

        adapted_outputs = SimpleNamespace(logits=logits, pred_boxes=pred_boxes)
        pred = self._postprocess_and_map(adapted_outputs, width, height, threshold * self.threshold_scale)
        pred, recall_diag = self._recall_promote_predictions(adapted_outputs, pred, width, height, threshold, self.threshold_scale)
        pred["diagnostics"] = {
            "active_experts": float(len(self.prototypes)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "router_max_weight": router_conf,
            "base_count": float(base_count),
            "adapted_count": float(pred["scores"].numel()),
            "mean_score_diff": float((torch.sigmoid(logits[:, :, mapped_idx]) - mapped_probs).abs().mean().detach().cpu()),
            "max_box_diff": float((pred_boxes - boxes_base).abs().max().detach().cpu()),
            "sparse_factor": float(sparse_value),
            **recall_diag,
        }
        return pred

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        if self.adapt_stage == "pre_postprocess":
            return self._adapt_pre_postprocess(outputs, width, height, threshold)

        base_pred = self._postprocess_and_map(outputs, width, height, threshold)
        if base_pred["scores"].numel() == 0:
            return self._empty_with_diag()
        scores_base = base_pred["scores"].float()
        labels_base = base_pred["labels"].long()
        boxes_base = base_pred["boxes"].float()
        base_count = int(scores_base.numel())
        z = self._drift_embedding(scores_base, boxes_base, labels_base)
        alpha, created, replaced = self._route(z)

        areas = ((boxes_base[:, 2] - boxes_base[:, 0]).clamp_min(0.0) * (boxes_base[:, 3] - boxes_base[:, 1]).clamp_min(0.0)) * float(width * height)
        small_factor = (areas < 32.0 * 32.0).float()
        sparse_factor = torch.full_like(scores_base, max(0.0, 1.0 - base_count / max(self.sparse_count, 1.0)))
        router_conf = float(alpha.max().item())
        score_center = scores_base.mean()
        difficulty = sparse_factor.clamp(0.0, 1.0)
        score_delta = self.score_strength * router_conf * difficulty * (scores_base - score_center)
        adapted_scores = (scores_base + score_delta).clamp(0.0, 1.0)
        box_scale = 1.0 + self.box_strength * router_conf * (0.8 * small_factor + 0.2 * sparse_factor)
        adapted_boxes = _expand_xyxy(boxes_base, box_scale.clamp(1.0, 1.04))

        adapted_threshold = float(threshold) * self.threshold_scale
        keep = adapted_scores >= adapted_threshold
        if keep.sum() == 0:
            return _empty_prediction() | {
                "diagnostics": {
                    "active_experts": len(self.prototypes),
                    "created_experts": created,
                    "replaced_experts": replaced,
                    "base_count": base_count,
                    "adapted_count": 0,
                }
            }
        selected_scores = adapted_scores[keep]
        selected_labels = labels_base[keep]
        selected_boxes = adapted_boxes[keep]
        if self.topk > 0 and selected_scores.numel() > self.topk:
            top = selected_scores.topk(self.topk).indices
            selected_scores = selected_scores[top]
            selected_labels = selected_labels[top]
            selected_boxes = selected_boxes[top]
        nms_keep = []
        for label in selected_labels.unique():
            label_mask = selected_labels == label
            keep_idx = _nms_xyxy(selected_boxes[label_mask], selected_scores[label_mask], self.nms_iou)
            absolute = label_mask.nonzero(as_tuple=False).flatten()[keep_idx]
            nms_keep.append(absolute)
        if nms_keep:
            keep_indices = torch.cat(nms_keep)
            order = selected_scores[keep_indices].argsort(descending=True)
            keep_indices = keep_indices[order]
            selected_scores = selected_scores[keep_indices]
            selected_labels = selected_labels[keep_indices]
            selected_boxes = selected_boxes[keep_indices]
        diag = {
            "active_experts": float(len(self.prototypes)),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "router_max_weight": router_conf,
            "base_count": float(base_count),
            "adapted_count": float(selected_scores.numel()),
            "mean_score_diff": float((adapted_scores - scores_base).abs().mean()),
            "max_box_diff": float((adapted_boxes - boxes_base).abs().max()),
        }
        return {"scores": selected_scores, "labels": selected_labels, "boxes": selected_boxes, "diagnostics": diag}


class HFRTDetrV2StreamV3(HFRTDetrV2StreamV2):
    """RT-DETRv2 stream_v3 with input frequency-style preprocessing.

    The public HF model path does not expose the same mutable decoder/encoder
    internals used by the in-repo RT-DETR stream_v3. This portable variant keeps
    stream_v2 online experts and adds an input-side high-frequency/illumination
    prompt before the frozen HF processor/model.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.input_strength = float(args.stream_v3_input_strength)
        self.input_sharpness = float(args.stream_v3_input_sharpness)
        self.input_contrast = float(args.stream_v3_input_contrast)
        self.input_dark_gamma = float(args.stream_v3_input_dark_gamma)
        self.input_dark_threshold = float(args.stream_v3_input_dark_threshold)
        self.v360_luminance_adaptive_input_enabled = bool(
            getattr(args, "stream_v360_luminance_adaptive_input_enabled", False)
        )
        self.v360_nondark_input_floor = float(getattr(args, "stream_v360_nondark_input_floor", 1.0))
        self.v365_split_luminance_input_enabled = bool(
            getattr(args, "stream_v365_split_luminance_input_enabled", False)
        )
        self.v365_nondark_sharpness_floor = float(getattr(args, "stream_v365_nondark_sharpness_floor", 1.0))
        self.v365_nondark_contrast_floor = float(getattr(args, "stream_v365_nondark_contrast_floor", 1.0))
        self.encoder_strength = float(args.stream_v3_encoder_strength)
        self.encoder_clamp = float(args.stream_v3_encoder_clamp)

    def _preprocess_image(self, image: Image.Image) -> tuple[Image.Image, dict[str, float]]:
        if self.input_strength <= 0:
            return image, {"input_preprocess_enabled": 0.0}
        gray_mean = float(ImageStat.Stat(image.convert("L")).mean[0]) / 255.0
        dark_weight = max(0.0, min(1.0, (self.input_dark_threshold - gray_mean) / max(self.input_dark_threshold, 1e-6)))
        input_strength = self.input_strength
        if self.v360_luminance_adaptive_input_enabled:
            floor = max(0.0, min(1.0, self.v360_nondark_input_floor))
            input_strength *= floor + (1.0 - floor) * dark_weight
        sharpness_strength = input_strength
        contrast_strength = input_strength
        if self.v365_split_luminance_input_enabled:
            sharp_floor = max(0.0, min(1.0, self.v365_nondark_sharpness_floor))
            contrast_floor = max(0.0, min(1.0, self.v365_nondark_contrast_floor))
            sharpness_strength = self.input_strength * (sharp_floor + (1.0 - sharp_floor) * dark_weight)
            contrast_strength = self.input_strength * (contrast_floor + (1.0 - contrast_floor) * dark_weight)
        processed = ImageEnhance.Sharpness(image).enhance(1.0 + sharpness_strength * self.input_sharpness)
        processed = ImageEnhance.Contrast(processed).enhance(1.0 + contrast_strength * self.input_contrast)
        if dark_weight > 0:
            lut = [int(255.0 * ((value / 255.0) ** self.input_dark_gamma)) for value in range(256)]
            gamma = processed.point(lut * 3)
            processed = Image.blend(processed, gamma, dark_weight)
        if self.input_strength > 0.5:
            processed = processed.filter(ImageFilter.UnsharpMask(radius=1.0, percent=int(60 * self.input_strength), threshold=3))
        return processed, {
            "input_preprocess_enabled": 1.0,
            "input_luminance_mean": gray_mean,
            "input_dark_weight_mean": dark_weight,
            "v360_luminance_adaptive_input_enabled": 1.0 if self.v360_luminance_adaptive_input_enabled else 0.0,
            "v360_input_strength": float(input_strength),
            "v365_split_luminance_input_enabled": 1.0 if self.v365_split_luminance_input_enabled else 0.0,
            "v365_sharpness_strength": float(sharpness_strength),
            "v365_contrast_strength": float(contrast_strength),
        }

    def _adapt_encoder_outputs(
        self,
        encoder_outputs: Any,
        alpha: torch.Tensor,
        base_pred: dict[str, torch.Tensor],
    ) -> tuple[BaseModelOutput, dict[str, float]]:
        if self.encoder_strength <= 0 or not hasattr(encoder_outputs, "encoder_last_hidden_state"):
            return BaseModelOutput(last_hidden_state=encoder_outputs.encoder_last_hidden_state), {"external_encoder_enabled": 0.0}
        features = encoder_outputs.encoder_last_hidden_state
        if not isinstance(features, (list, tuple)):
            return BaseModelOutput(last_hidden_state=features), {"external_encoder_enabled": 0.0}
        router_conf = float(getattr(self, "v4_last_router_strength", 0.0))
        if router_conf <= 0:
            router_conf = float(alpha.max().detach().cpu()) if alpha.numel() else 0.0
        detection_count = int(base_pred["scores"].numel())
        sparse = max(0.0, 1.0 - detection_count / max(self.sparse_count, 1.0))
        difficulty = router_conf * sparse
        adapted = []
        residual_norm = 0.0
        max_delta = 0.0
        for level, feature in enumerate(features):
            centered = feature - feature.mean(dim=(-2, -1), keepdim=True)
            normalized = centered / centered.flatten(2).std(dim=-1, keepdim=True).view(feature.shape[0], feature.shape[1], 1, 1).clamp_min(1e-4)
            level_scale = self.encoder_strength * difficulty / float(level + 1)
            delta = (level_scale * normalized).clamp(-self.encoder_clamp, self.encoder_clamp)
            adapted_feature = feature + delta
            adapted.append(adapted_feature)
            residual_norm += float(delta.norm().detach().cpu())
            max_delta = max(max_delta, float(delta.abs().max().detach().cpu()))
        return BaseModelOutput(last_hidden_state=adapted), {
            "external_encoder_enabled": 1.0,
            "external_encoder_router_conf": router_conf,
            "external_encoder_difficulty": float(difficulty),
            "external_encoder_residual_norm": residual_norm,
            "external_encoder_max_delta": max_delta,
        }

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        encoder_diag = {"external_encoder_enabled": 0.0}
        route_override = None
        base_pred = None
        if self.adapt_stage == "pre_postprocess" and self.encoder_strength > 0:
            base_pred = self._postprocess_and_map(outputs, width, height, threshold)
            z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
            route_override = self._route(z)
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
        pred = (
            self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
            if self.adapt_stage == "pre_postprocess"
            else super().predict(image_path, threshold)
        )
        pred["diagnostics"] = {**pred.get("diagnostics", {}), **preprocess_diag, **encoder_diag, "stream_v3_external_encoder_proxy": 1.0}
        return pred


class HFRTDetrV2StreamV4(HFRTDetrV2StreamV3):
    """Scene-aware global-local expert adaptation for HF RT-DETRv2.

    This portable branch keeps the frozen HF detector and extends stream_v3 with
    scene-conditioned global/local routing. Each scene family owns a compact
    local dynamic bank, while a global bank preserves cross-scene statistics.
    The final correction remains conservative and acts before post-processing.
    """

    SCENE_GROUPS = (
        "rain",
        "snow",
        "fog",
        "night",
        "compound",
        "small",
        "uav",
        "generic",
    )

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.v4_global_weight = float(args.stream_v4_global_weight)
        self.v4_local_weight = float(args.stream_v4_local_weight)
        self.v4_scene_prior_strength = float(args.stream_v4_scene_prior_strength)
        self.v4_scene_score_strength = float(args.stream_v4_scene_score_strength)
        self.v4_scene_box_strength = float(args.stream_v4_scene_box_strength)
        self.v4_scene_threshold_relax = float(args.stream_v4_scene_threshold_relax)
        self.v4_global_max_experts = int(args.stream_v4_global_max_experts)
        self.v4_local_max_experts = int(args.stream_v4_local_max_experts)
        self.v4_total_max_experts = int(args.stream_v4_total_max_experts)
        self.v4_router_topk = int(args.stream_v4_router_topk)
        self.v4_tau_new = float(args.stream_v4_tau_new_expert)
        self.v4_temperature = float(args.stream_v4_router_temperature)
        self.v4_min_quality = float(args.stream_v4_min_quality)
        self.v4_replace_min_calls = int(args.stream_v4_replace_min_calls)
        self.v4_replace_min_age = int(getattr(args, "stream_v4_replace_min_age", 0))
        self.v4_replace_quality_gap = float(getattr(args, "stream_v4_replace_quality_gap", 0.0))
        self.v4_freeze_initial_experts = int(getattr(args, "stream_v4_freeze_initial_experts", 0))
        self.v4_small_box_gain = float(args.stream_v4_small_box_gain)
        self.v405_medium_box_gain = float(getattr(args, "stream_v405_medium_box_gain", 0.35))
        self.v4_compound_gain = float(args.stream_v4_compound_gain)
        self.v20_dynamic_local_enabled = bool(getattr(args, "stream_v20_dynamic_local_enabled", False))
        self.v20_dynamic_local_min = float(getattr(args, "stream_v20_dynamic_local_min", 0.50))
        self.v20_dynamic_local_max = float(getattr(args, "stream_v20_dynamic_local_max", 0.70))
        self.v20_dynamic_quality_target = float(getattr(args, "stream_v20_dynamic_quality_target", 0.51))
        self.v20_dynamic_quality_gain = float(getattr(args, "stream_v20_dynamic_quality_gain", 1.60))
        self.v20_density_gate_enabled = bool(getattr(args, "stream_v20_density_gate_enabled", False))
        self.v20_density_low_thr = float(getattr(args, "stream_v20_density_low_thr", 0.20))
        self.v20_density_high_thr = float(getattr(args, "stream_v20_density_high_thr", 0.75))
        self.v20_density_high_quality_thr = float(getattr(args, "stream_v20_density_high_quality_thr", 0.0))
        self.v20_density_low_quality_enabled = bool(getattr(args, "stream_v20_density_low_quality_enabled", False))
        self.v20_density_low_quality_thr = float(getattr(args, "stream_v20_density_low_quality_thr", 0.37))
        self.v20_density_low_local = float(getattr(args, "stream_v20_density_low_local", 0.60))
        self.v20_density_mid_local = float(getattr(args, "stream_v20_density_mid_local", 0.65))
        self.v20_density_high_local = float(getattr(args, "stream_v20_density_high_local", 0.62))
        self.v20_density_low_delta = float(getattr(args, "stream_v20_density_low_delta", 1.02))
        self.v20_density_mid_delta = float(getattr(args, "stream_v20_density_mid_delta", 1.05))
        self.v20_density_high_delta = float(getattr(args, "stream_v20_density_high_delta", 1.00))
        self.v20_density_low_box = float(getattr(args, "stream_v20_density_low_box", 0.74))
        self.v20_density_mid_box = float(getattr(args, "stream_v20_density_mid_box", 0.75))
        self.v20_density_high_box = float(getattr(args, "stream_v20_density_high_box", 0.70))
        self.v20_density_low_score_mul = float(getattr(args, "stream_v20_density_low_score_mul", 1.0))
        self.v20_density_mid_score_mul = float(getattr(args, "stream_v20_density_mid_score_mul", 1.0))
        self.v20_density_high_score_mul = float(getattr(args, "stream_v20_density_high_score_mul", 1.0))
        self.v20_density_low_bias_mul = float(getattr(args, "stream_v20_density_low_bias_mul", 1.0))
        self.v20_density_mid_bias_mul = float(getattr(args, "stream_v20_density_mid_bias_mul", 1.0))
        self.v20_density_high_bias_mul = float(getattr(args, "stream_v20_density_high_bias_mul", 1.0))
        self.v20_density_low_scene_box_mul = float(getattr(args, "stream_v20_density_low_scene_box_mul", 1.0))
        self.v20_density_mid_scene_box_mul = float(getattr(args, "stream_v20_density_mid_scene_box_mul", 1.0))
        self.v20_density_high_scene_box_mul = float(getattr(args, "stream_v20_density_high_scene_box_mul", 1.0))
        self.v20_density_low_small_box_mul = float(getattr(args, "stream_v20_density_low_small_box_mul", 1.0))
        self.v20_density_mid_small_box_mul = float(getattr(args, "stream_v20_density_mid_small_box_mul", 1.0))
        self.v20_density_high_small_box_mul = float(getattr(args, "stream_v20_density_high_small_box_mul", 1.0))
        self.v20_density_low_medium_box_mul = float(getattr(args, "stream_v20_density_low_medium_box_mul", 1.0))
        self.v20_density_mid_medium_box_mul = float(getattr(args, "stream_v20_density_mid_medium_box_mul", 1.0))
        self.v20_density_high_medium_box_mul = float(getattr(args, "stream_v20_density_high_medium_box_mul", 1.0))
        self.v20_density_low_threshold_relax_mul = float(getattr(args, "stream_v20_density_low_threshold_relax_mul", 1.0))
        self.v20_density_mid_threshold_relax_mul = float(getattr(args, "stream_v20_density_mid_threshold_relax_mul", 1.0))
        self.v20_density_high_threshold_relax_mul = float(getattr(args, "stream_v20_density_high_threshold_relax_mul", 1.0))
        self.v20_runtime_score_mul = 1.0
        self.v20_runtime_bias_mul = 1.0
        self.v20_runtime_scene_box_mul = 1.0
        self.v20_runtime_small_box_mul = 1.0
        self.v20_runtime_medium_box_mul = 1.0
        self.v20_runtime_threshold_relax_mul = 1.0
        self.v20_density_quality_mid_enabled = bool(getattr(args, "stream_v20_density_quality_mid_enabled", False))
        self.v20_density_mid_quality_thr = float(getattr(args, "stream_v20_density_mid_quality_thr", 0.505))
        self.v20_density_mid_density_max = float(getattr(args, "stream_v20_density_mid_density_max", 0.55))
        self.v20_runtime_density_norm = 0.0
        self.v20_runtime_density_quality = 0.0
        self.v20_runtime_density_bucket = 1.0
        self.v20_runtime_local_weight: float | None = None
        self.v214_quality_mode = str(getattr(args, "stream_v214_quality_mode", "mean"))
        self.v214_quality_topk = int(getattr(args, "stream_v214_quality_topk", 50))
        self.v214_quality_count_weight = float(getattr(args, "stream_v214_quality_count_weight", 0.15))
        self.v214_quality_tail_weight = float(getattr(args, "stream_v214_quality_tail_weight", 0.10))
        self.v142_count_gate_enabled = bool(getattr(args, "stream_v142_count_gate_enabled", False))
        self.v142_count_low_thr = float(getattr(args, "stream_v142_count_low_thr", 240.0))
        self.v142_count_high_thr = float(getattr(args, "stream_v142_count_high_thr", 260.0))
        self.v142_count_low_scale = float(getattr(args, "stream_v142_count_low_scale", 0.35))
        self.v142_count_mid_scale = float(getattr(args, "stream_v142_count_mid_scale", 0.70))
        self.v142_count_high_scale = float(getattr(args, "stream_v142_count_high_scale", 1.15))
        self.v183_quality_gate_enabled = bool(getattr(args, "stream_v183_quality_gate_enabled", False))
        self.v183_quality_target = float(getattr(args, "stream_v183_quality_target", 0.52))
        self.v183_quality_gain = float(getattr(args, "stream_v183_quality_gain", 1.60))
        self.v183_quality_high_damp = float(getattr(args, "stream_v183_quality_high_damp", 0.65))
        self.v183_quality_min = float(getattr(args, "stream_v183_quality_min", 0.75))
        self.v183_quality_max = float(getattr(args, "stream_v183_quality_max", 1.55))
        self.v183_box_gain_mul = float(getattr(args, "stream_v183_box_gain_mul", 1.0))
        self.v183_threshold_relax_gain = float(getattr(args, "stream_v183_threshold_relax_gain", 0.0))
        self.v183_runtime_quality_gate = 1.0
        self.v183_runtime_box_gate = 1.0
        self.v183_runtime_threshold_gate = 1.0
        self.v346_query_score_gate_enabled = bool(getattr(args, "stream_v346_query_score_gate_enabled", False))
        self.v346_query_score_min_conf = float(getattr(args, "stream_v346_query_score_min_conf", 0.03))
        self.v346_query_score_full_conf = float(getattr(args, "stream_v346_query_score_full_conf", 0.14))
        self.v346_query_score_floor = float(getattr(args, "stream_v346_query_score_floor", 0.25))
        self.v349_small_score_gain = float(getattr(args, "stream_v349_small_score_gain", 0.0))
        self.v349_medium_score_gain = float(getattr(args, "stream_v349_medium_score_gain", 0.0))
        self.v355_source_box_stabilize_enabled = bool(
            getattr(args, "stream_v355_source_box_stabilize_enabled", False)
        )
        self.v355_small_source_box_mix = float(getattr(args, "stream_v355_small_source_box_mix", 0.0))
        self.v355_medium_source_box_mix = float(getattr(args, "stream_v355_medium_source_box_mix", 0.0))
        self.v187_source_anchor_merge_enabled = bool(getattr(args, "stream_v187_source_anchor_merge_enabled", False))
        self.v187_anchor_iou = float(getattr(args, "stream_v187_anchor_iou", 0.55))
        self.v187_anchor_min_score = float(getattr(args, "stream_v187_anchor_min_score", 0.05))
        self.v187_anchor_score_boost = float(getattr(args, "stream_v187_anchor_score_boost", 1.0))
        self.v187_anchor_box_mix = float(getattr(args, "stream_v187_anchor_box_mix", 0.25))
        self.v187_anchor_max_add = int(getattr(args, "stream_v187_anchor_max_add", 16))
        self.v190_source_primary_merge_enabled = bool(getattr(args, "stream_v190_source_primary_merge_enabled", False))
        self.v190_adapt_iou = float(getattr(args, "stream_v190_adapt_iou", 0.55))
        self.v190_adapt_min_score = float(getattr(args, "stream_v190_adapt_min_score", 0.04))
        self.v190_adapt_score_mul = float(getattr(args, "stream_v190_adapt_score_mul", 0.95))
        self.v190_adapt_score_cap = float(getattr(args, "stream_v190_adapt_score_cap", 0.30))
        self.v190_adapt_max_add = int(getattr(args, "stream_v190_adapt_max_add", 16))
        self.v216_count_guard_enabled = bool(getattr(args, "stream_v216_count_guard_enabled", False))
        self.v216_max_count_ratio = float(getattr(args, "stream_v216_max_count_ratio", 1.08))
        self.v216_prune_count_ratio = float(getattr(args, "stream_v216_prune_count_ratio", 1.06))
        self.v216_min_score_gain = float(getattr(args, "stream_v216_min_score_gain", 0.0))
        self.v216_min_keep = int(getattr(args, "stream_v216_min_keep", 80))
        self.v4_current_bucket = "generic"
        self.v4_current_scene = "generic"
        self.global_bank: list[dict[str, Any]] = []
        self.local_banks: dict[str, list[dict[str, Any]]] = {scene: [] for scene in self.SCENE_GROUPS}
        self.v4_last_router_strength = 0.0
        self.v4_cumulative_created = 0
        self.v4_cumulative_replaced = 0

    def _all_bank_slots(self) -> list[tuple[list[dict[str, Any]], int, dict[str, Any]]]:
        slots: list[tuple[list[dict[str, Any]], int, dict[str, Any]]] = []
        for idx, item in enumerate(self.global_bank):
            slots.append((self.global_bank, idx, item))
        for bank in self.local_banks.values():
            for idx, item in enumerate(bank):
                slots.append((bank, idx, item))
        return slots

    def _total_active_experts(self) -> int:
        return len(self.global_bank) + sum(len(bank) for bank in self.local_banks.values())

    def _evict_lowest_call_ratio(self, incoming_quality: float = 0.0) -> bool:
        slots = self._all_bank_slots()
        if not slots:
            return False
        eligible_slots = []
        for bank, idx, item in slots:
            age = self.step - int(item.get("age", self.step))
            if self.v4_freeze_initial_experts > 0 and int(item.get("age", self.step)) <= self.v4_freeze_initial_experts:
                continue
            if self.v4_replace_min_age > 0 and age < self.v4_replace_min_age:
                continue
            if self.v4_replace_quality_gap > 0 and float(incoming_quality) - float(item.get("reliability", 0.0)) < self.v4_replace_quality_gap:
                continue
            eligible_slots.append((bank, idx, item))
        if not eligible_slots:
            return False
        total_calls = sum(float(item.get("calls", 0.0)) for _, _, item in slots)
        denom = max(total_calls, 1.0)

        def score(slot: tuple[list[dict[str, Any]], int, dict[str, Any]]) -> tuple[float, float, float]:
            _, _, item = slot
            call_ratio = float(item.get("calls", 0.0)) / denom
            reliability = float(item.get("reliability", 0.0))
            age = float(self.step - int(item.get("age", self.step)))
            return (call_ratio, reliability, -age)

        bank, idx, _ = min(eligible_slots, key=score)
        del bank[idx]
        return True

    def _new_expert_item(self, z: torch.Tensor, quality: float) -> dict[str, Any]:
        return {"prototype": z.clone(), "calls": 0.0, "reliability": max(quality, 0.25), "age": self.step}

    def set_scene_context(self, bucket: str, dimension: str = "") -> None:
        self.v4_current_bucket = bucket or "generic"
        name = f"{bucket} {dimension}".lower()
        if "compound" in name or ("night" in name and any(key in name for key in ("rain", "snow", "fog"))):
            scene = "compound"
        elif "uav" in name or "drone" in name or "visdrone" in name:
            scene = "uav"
        elif "small" in name or "sparse" in name:
            scene = "small"
        elif "night" in name or "dark" in name or "low_light" in name or "dusk" in name or "dawn" in name:
            scene = "night"
        elif "fog" in name or "overcast" in name or "visibility" in name:
            scene = "fog"
        elif "snow" in name:
            scene = "snow"
        elif "rain" in name:
            scene = "rain"
        else:
            scene = "generic"
        self.v4_current_scene = scene

    def _scene_prior(self) -> torch.Tensor:
        vector = torch.zeros(len(self.SCENE_GROUPS), dtype=torch.float32)
        try:
            vector[self.SCENE_GROUPS.index(self.v4_current_scene)] = 1.0
        except ValueError:
            vector[-1] = 1.0
        return vector

    def _drift_embedding(self, scores: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        base = super()._drift_embedding(scores, boxes, labels)
        prior = self._scene_prior()
        z = torch.cat((base, self.v4_scene_prior_strength * prior), dim=0)
        return torch.nn.functional.normalize(z.float(), dim=0)

    def _prediction_quality(self, scores: torch.Tensor) -> float:
        if scores.numel() == 0:
            return 0.0
        if self.v214_quality_mode != "mean":
            flat = scores.detach().float().flatten()
            topk = max(1, min(int(self.v214_quality_topk), int(flat.numel())))
            top_vals = flat.topk(topk).values
            top_mean = float(top_vals.mean())
            tail_mean = float(flat.mean())
            count_bonus = min(float(flat.numel()) / max(self.sparse_count, 1.0), 1.0)
            tail_w = max(0.0, min(0.5, float(self.v214_quality_tail_weight)))
            count_w = max(0.0, min(0.5, float(self.v214_quality_count_weight)))
            top_w = max(0.0, 1.0 - tail_w - count_w)
            return top_w * top_mean + tail_w * tail_mean + count_w * count_bonus
        conf = float(scores.mean())
        count_bonus = min(float(scores.numel()) / max(self.sparse_count, 1.0), 1.0)
        return 0.75 * conf + 0.25 * count_bonus

    def _set_v20_density_runtime(self, scores: torch.Tensor) -> None:
        self.v20_runtime_density_norm = min(float(scores.numel()) / 100.0, 1.0)
        self.v20_runtime_density_quality = self._prediction_quality(scores)
        self.v20_runtime_local_weight = None
        self.v20_runtime_density_bucket = 1.0
        self.v20_runtime_score_mul = 1.0
        self.v20_runtime_bias_mul = 1.0
        self.v20_runtime_scene_box_mul = 1.0
        self.v20_runtime_small_box_mul = 1.0
        self.v20_runtime_medium_box_mul = 1.0
        self.v20_runtime_threshold_relax_mul = 1.0
        if not self.v20_density_gate_enabled:
            return
        if self.v20_density_low_quality_enabled and self.v20_runtime_density_quality <= self.v20_density_low_quality_thr:
            self.v20_runtime_density_bucket = 0.5
            self.v20_runtime_local_weight = self.v20_density_low_local
            self.v20_runtime_score_mul = self.v20_density_low_score_mul
            self.v20_runtime_bias_mul = self.v20_density_low_bias_mul
            self.v20_runtime_scene_box_mul = self.v20_density_low_scene_box_mul
            self.v20_runtime_small_box_mul = self.v20_density_low_small_box_mul
            self.v20_runtime_medium_box_mul = self.v20_density_low_medium_box_mul
            self.v20_runtime_threshold_relax_mul = self.v20_density_low_threshold_relax_mul
        elif self.v20_runtime_density_norm <= self.v20_density_low_thr:
            self.v20_runtime_density_bucket = 0.0
            self.v20_runtime_local_weight = self.v20_density_low_local
            self.v20_runtime_score_mul = self.v20_density_low_score_mul
            self.v20_runtime_bias_mul = self.v20_density_low_bias_mul
            self.v20_runtime_scene_box_mul = self.v20_density_low_scene_box_mul
            self.v20_runtime_small_box_mul = self.v20_density_low_small_box_mul
            self.v20_runtime_medium_box_mul = self.v20_density_low_medium_box_mul
            self.v20_runtime_threshold_relax_mul = self.v20_density_low_threshold_relax_mul
        elif (
            self.v20_density_quality_mid_enabled
            and self.v20_runtime_density_norm <= self.v20_density_mid_density_max
            and self.v20_runtime_density_quality >= self.v20_density_mid_quality_thr
        ):
            self.v20_runtime_density_bucket = 1.0
            self.v20_runtime_local_weight = self.v20_density_mid_local
            self.v20_runtime_score_mul = self.v20_density_mid_score_mul
            self.v20_runtime_bias_mul = self.v20_density_mid_bias_mul
            self.v20_runtime_scene_box_mul = self.v20_density_mid_scene_box_mul
            self.v20_runtime_small_box_mul = self.v20_density_mid_small_box_mul
            self.v20_runtime_medium_box_mul = self.v20_density_mid_medium_box_mul
            self.v20_runtime_threshold_relax_mul = self.v20_density_mid_threshold_relax_mul
        elif (
            self.v20_runtime_density_norm >= self.v20_density_high_thr
            and self.v20_runtime_density_quality >= self.v20_density_high_quality_thr
        ):
            self.v20_runtime_density_bucket = 2.0
            self.v20_runtime_local_weight = self.v20_density_high_local
            self.v20_runtime_score_mul = self.v20_density_high_score_mul
            self.v20_runtime_bias_mul = self.v20_density_high_bias_mul
            self.v20_runtime_scene_box_mul = self.v20_density_high_scene_box_mul
            self.v20_runtime_small_box_mul = self.v20_density_high_small_box_mul
            self.v20_runtime_medium_box_mul = self.v20_density_high_medium_box_mul
            self.v20_runtime_threshold_relax_mul = self.v20_density_high_threshold_relax_mul
        else:
            self.v20_runtime_density_bucket = 1.0
            self.v20_runtime_local_weight = self.v20_density_mid_local
            self.v20_runtime_score_mul = self.v20_density_mid_score_mul
            self.v20_runtime_bias_mul = self.v20_density_mid_bias_mul
            self.v20_runtime_scene_box_mul = self.v20_density_mid_scene_box_mul
            self.v20_runtime_small_box_mul = self.v20_density_mid_small_box_mul
            self.v20_runtime_medium_box_mul = self.v20_density_mid_medium_box_mul
            self.v20_runtime_threshold_relax_mul = self.v20_density_mid_threshold_relax_mul

    def _v142_count_gate(self, base_count: int) -> tuple[float, float]:
        if not self.v142_count_gate_enabled:
            return 1.0, 0.0
        count = float(base_count)
        if count < self.v142_count_low_thr:
            return self.v142_count_low_scale, 0.0
        if count >= self.v142_count_high_thr:
            return self.v142_count_high_scale, 2.0
        return self.v142_count_mid_scale, 1.0

    def _v183_quality_gate(self, quality: float) -> tuple[float, float, float]:
        if not self.v183_quality_gate_enabled:
            self.v183_runtime_quality_gate = 1.0
            self.v183_runtime_box_gate = 1.0
            self.v183_runtime_threshold_gate = 1.0
            return 1.0, 1.0, 1.0
        diff = float(self.v183_quality_target) - float(quality)
        if diff >= 0.0:
            gate = 1.0 + float(self.v183_quality_gain) * diff
            threshold_gate = 1.0 + float(self.v183_threshold_relax_gain) * diff
        else:
            gate = 1.0 + float(self.v183_quality_high_damp) * diff
            threshold_gate = 1.0
        gate = max(float(self.v183_quality_min), min(float(self.v183_quality_max), gate))
        box_gate = max(float(self.v183_quality_min), min(float(self.v183_quality_max), 1.0 + (gate - 1.0) * float(self.v183_box_gain_mul)))
        self.v183_runtime_quality_gate = gate
        self.v183_runtime_box_gate = box_gate
        self.v183_runtime_threshold_gate = threshold_gate
        return gate, box_gate, threshold_gate

    def _v346_query_score_gate(self, mapped_probs: torch.Tensor) -> torch.Tensor:
        query_conf = mapped_probs.detach().amax(dim=-1)
        if not self.v346_query_score_gate_enabled:
            return torch.ones_like(query_conf).unsqueeze(-1)
        lo = float(self.v346_query_score_min_conf)
        hi = max(float(self.v346_query_score_full_conf), lo + 1e-6)
        floor = max(0.0, min(1.0, float(self.v346_query_score_floor)))
        ramp = ((query_conf - lo) / (hi - lo)).clamp(0.0, 1.0)
        return (floor + (1.0 - floor) * ramp).unsqueeze(-1)

    def _v355_source_box_stabilize(
        self,
        pred_boxes: torch.Tensor,
        source_boxes: torch.Tensor,
        small_factor: torch.Tensor,
        medium_factor: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        diag = {
            "v355_source_box_stabilize_enabled": 1.0 if self.v355_source_box_stabilize_enabled else 0.0,
            "v355_source_box_mix_mean": 0.0,
            "v355_source_box_updates": 0.0,
        }
        if not self.v355_source_box_stabilize_enabled:
            return pred_boxes, diag
        mix = (
            max(0.0, min(1.0, self.v355_small_source_box_mix)) * small_factor
            + max(0.0, min(1.0, self.v355_medium_source_box_mix)) * medium_factor
        ).clamp(0.0, 1.0)
        if mix.numel() == 0 or not bool((mix > 0).any()):
            return pred_boxes, diag
        stabilized = ((1.0 - mix.unsqueeze(-1)) * pred_boxes + mix.unsqueeze(-1) * source_boxes).clamp(1e-4, 1.0)
        diag["v355_source_box_mix_mean"] = float(mix.mean().detach().cpu())
        diag["v355_source_box_updates"] = float((mix > 0).float().sum().detach().cpu())
        return stabilized, diag

    def _source_anchor_merge(
        self,
        pred: dict[str, torch.Tensor],
        base_pred: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        diag = {
            "v187_source_anchor_merge_enabled": 1.0 if self.v187_source_anchor_merge_enabled else 0.0,
            "v187_anchor_score_updates": 0.0,
            "v187_anchor_box_updates": 0.0,
            "v187_anchor_added": 0.0,
        }
        if not self.v187_source_anchor_merge_enabled:
            return pred, diag
        base_scores = base_pred.get("scores", torch.empty(0)).detach().float().cpu()
        base_labels = base_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        base_boxes = base_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        if base_scores.numel() == 0:
            return pred, diag
        pred_scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
        pred_labels = pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        pred_boxes = pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        added = 0
        score_updates = 0
        box_updates = 0
        for score, label, box in zip(base_scores, base_labels, base_boxes):
            if float(score) < self.v187_anchor_min_score:
                continue
            if pred_scores.numel() > 0:
                same = pred_labels == label
                if same.any():
                    same_idx = same.nonzero(as_tuple=False).flatten()
                    ious = _pairwise_xyxy_iou(box.view(1, 4), pred_boxes[same_idx]).flatten()
                    best_pos = int(ious.argmax().item())
                    best_iou = float(ious[best_pos].item())
                    if best_iou >= self.v187_anchor_iou:
                        idx = int(same_idx[best_pos].item())
                        new_score = min(1.0, float(score) * self.v187_anchor_score_boost)
                        if new_score > float(pred_scores[idx]):
                            pred_scores[idx] = new_score
                            score_updates += 1
                        mix = max(0.0, min(1.0, self.v187_anchor_box_mix))
                        if mix > 0.0:
                            pred_boxes[idx] = ((1.0 - mix) * pred_boxes[idx] + mix * box).clamp(0.0, 1.0)
                            box_updates += 1
                        continue
            if added < max(0, self.v187_anchor_max_add):
                pred_scores = torch.cat((pred_scores, torch.tensor([min(1.0, float(score) * self.v187_anchor_score_boost)])))
                pred_labels = torch.cat((pred_labels, label.view(1)))
                pred_boxes = torch.cat((pred_boxes, box.view(1, 4)))
                added += 1
        if pred_scores.numel() > 0:
            order = pred_scores.argsort(descending=True)
            pred = dict(pred)
            pred["scores"] = pred_scores[order]
            pred["labels"] = pred_labels[order]
            pred["boxes"] = pred_boxes[order]
        diag["v187_anchor_score_updates"] = float(score_updates)
        diag["v187_anchor_box_updates"] = float(box_updates)
        diag["v187_anchor_added"] = float(added)
        return pred, diag

    def _source_primary_merge(
        self,
        adapted_pred: dict[str, torch.Tensor],
        base_pred: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        diag = {
            "v190_source_primary_merge_enabled": 1.0 if self.v190_source_primary_merge_enabled else 0.0,
            "v190_adapt_added": 0.0,
        }
        if not self.v190_source_primary_merge_enabled:
            return adapted_pred, diag
        base_scores = base_pred.get("scores", torch.empty(0)).detach().float().cpu()
        base_labels = base_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        base_boxes = base_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        adapt_scores = adapted_pred.get("scores", torch.empty(0)).detach().float().cpu()
        adapt_labels = adapted_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        adapt_boxes = adapted_pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        out_scores, out_labels, out_boxes = base_scores.clone(), base_labels.clone(), base_boxes.clone()
        added = 0
        for score, label, box in zip(adapt_scores, adapt_labels, adapt_boxes):
            if float(score) < self.v190_adapt_min_score:
                continue
            duplicate = False
            if out_scores.numel() > 0:
                same = out_labels == label
                if same.any():
                    iou = _pairwise_xyxy_iou(box.view(1, 4), out_boxes[same]).max().item()
                    duplicate = float(iou) >= self.v190_adapt_iou
            if duplicate:
                continue
            if added >= max(0, self.v190_adapt_max_add):
                break
            out_scores = torch.cat(
                (
                    out_scores,
                    torch.tensor([min(max(0.0, float(score) * self.v190_adapt_score_mul), self.v190_adapt_score_cap)]),
                )
            )
            out_labels = torch.cat((out_labels, label.view(1)))
            out_boxes = torch.cat((out_boxes, box.view(1, 4)))
            added += 1
        if out_scores.numel() == 0:
            return _empty_prediction(), diag
        order = out_scores.argsort(descending=True)
        diag["v190_adapt_added"] = float(added)
        return {"scores": out_scores[order], "labels": out_labels[order], "boxes": out_boxes[order]}, diag

    def _count_guard_prune(
        self,
        pred: dict[str, torch.Tensor],
        base_pred: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        diag = {
            "v216_count_guard_enabled": 1.0 if self.v216_count_guard_enabled else 0.0,
            "v216_pruned": 0.0,
            "v216_count_ratio": 0.0,
            "v216_score_gain": 0.0,
        }
        if not self.v216_count_guard_enabled:
            return pred, diag
        scores = pred.get("scores", torch.empty(0)).detach().float().cpu()
        labels = pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long().cpu()
        boxes = pred.get("boxes", torch.empty(0, 4)).detach().float().cpu()
        base_scores = base_pred.get("scores", torch.empty(0)).detach().float().cpu()
        if scores.numel() == 0 or base_scores.numel() == 0:
            return pred, diag
        base_count = float(base_scores.numel())
        count_ratio = float(scores.numel()) / max(base_count, 1.0)
        score_gain = float(scores.mean() - base_scores.mean())
        diag["v216_count_ratio"] = count_ratio
        diag["v216_score_gain"] = score_gain
        if count_ratio <= self.v216_max_count_ratio or score_gain >= self.v216_min_score_gain:
            return pred, diag
        keep_n = max(int(self.v216_min_keep), int(math.ceil(base_count * max(1.0, self.v216_prune_count_ratio))))
        keep_n = min(int(scores.numel()), keep_n)
        if keep_n >= int(scores.numel()):
            return pred, diag
        order = scores.argsort(descending=True)[:keep_n]
        diag["v216_pruned"] = float(scores.numel() - keep_n)
        return {"scores": scores[order], "labels": labels[order], "boxes": boxes[order]}, diag

    def _upsert_bank(self, bank: list[dict[str, Any]], z: torch.Tensor, quality: float, max_experts: int) -> tuple[torch.Tensor, int, int]:
        for item in bank:
            if torch.is_tensor(item.get("prototype")) and item["prototype"].device != z.device:
                item["prototype"] = item["prototype"].to(z.device)
        if bool(getattr(self, "retention_eval_mode", False)):
            if not bank:
                return torch.zeros(0, device=z.device), 0, 0
            sims = torch.stack([torch.dot(z, item["prototype"]) for item in bank])
            alpha = torch.softmax(sims / max(self.v4_temperature, 1e-4), dim=0)
            if self.v4_router_topk > 0 and alpha.numel() > self.v4_router_topk:
                top_values, top_indices = torch.topk(alpha, self.v4_router_topk)
                masked = torch.zeros_like(alpha)
                masked[top_indices] = top_values
                alpha = masked / masked.sum().clamp_min(1e-6)
            return alpha, 0, 0
        created = 0
        replaced = 0
        total_cap = self.v4_total_max_experts if self.v4_total_max_experts > 0 else 10**9
        if not bank:
            if self._total_active_experts() >= total_cap and self._evict_lowest_call_ratio(quality):
                replaced = 1
            bank.append(self._new_expert_item(z, max(quality, 0.25)))
            created = 1
        sims = torch.stack([torch.dot(z, item["prototype"]) for item in bank])
        if float(sims.max()) < self.v4_tau_new and quality >= self.v4_min_quality:
            if len(bank) < max_experts and self._total_active_experts() < total_cap:
                bank.append(self._new_expert_item(z, quality))
                created = 1
            else:
                if self._total_active_experts() >= total_cap and self._evict_lowest_call_ratio(quality):
                    bank.append(self._new_expert_item(z, quality))
                    created = 1
                    replaced = 1
                else:
                    def value(item: dict[str, Any]) -> float:
                        usage = float(item.get("calls", 0.0))
                        total_calls = sum(float(slot.get("calls", 0.0)) for slot in bank)
                        call_ratio = usage / max(total_calls, 1.0)
                        return call_ratio + 0.1 * float(item.get("reliability", 0.0))

                    replace_idx = min(range(len(bank)), key=lambda idx: value(bank[idx]))
                    candidate = bank[replace_idx]
                    candidate_age = self.step - int(candidate.get("age", self.step))
                    age_ok = self.v4_replace_min_age <= 0 or candidate_age >= self.v4_replace_min_age
                    quality_ok = self.v4_replace_quality_gap <= 0 or quality - float(candidate.get("reliability", 0.0)) >= self.v4_replace_quality_gap
                    frozen_ok = self.v4_freeze_initial_experts <= 0 or int(candidate.get("age", self.step)) > self.v4_freeze_initial_experts
                    if float(candidate.get("calls", 0.0)) >= float(self.v4_replace_min_calls) and age_ok and quality_ok and frozen_ok:
                        bank[replace_idx] = self._new_expert_item(z, quality)
                        replaced = 1
        sims = torch.stack([torch.dot(z, item["prototype"]) for item in bank])
        alpha = torch.softmax(sims / max(self.v4_temperature, 1e-4), dim=0)
        if self.v4_router_topk > 0 and alpha.numel() > self.v4_router_topk:
            top_values, top_indices = torch.topk(alpha, self.v4_router_topk)
            masked = torch.zeros_like(alpha)
            masked[top_indices] = top_values
            alpha = masked / masked.sum().clamp_min(1e-6)
        for idx, weight in enumerate(alpha):
            w = float(weight.item())
            if w <= 1e-6:
                continue
            bank[idx]["calls"] = float(bank[idx].get("calls", 0.0)) + w
            bank[idx]["reliability"] = (1.0 - 0.08 * w) * float(bank[idx].get("reliability", quality)) + 0.08 * w * quality
            bank[idx]["prototype"] = torch.nn.functional.normalize((1.0 - 0.06 * w) * bank[idx]["prototype"] + 0.06 * w * z, dim=0)
        return alpha, created, replaced

    def _route(self, z: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        # Keep stream_v2 route semantics for compatibility. stream_v4 uses
        # _route_scene_aware for final adaptation.
        return super()._route(z)

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:
        global_alpha, global_created, global_replaced = self._upsert_bank(self.global_bank, z, quality, self.v4_global_max_experts)
        local_bank = self.local_banks.setdefault(self.v4_current_scene, [])
        local_alpha, local_created, local_replaced = self._upsert_bank(local_bank, z, quality, self.v4_local_max_experts)
        total_created = global_created + local_created
        total_replaced = global_replaced + local_replaced
        self.v4_cumulative_created += total_created
        self.v4_cumulative_replaced += total_replaced
        global_conf = float(global_alpha.max().item()) if global_alpha.numel() else 0.0
        local_conf = float(local_alpha.max().item()) if local_alpha.numel() else 0.0
        global_weight = float(self.v4_global_weight)
        local_weight = float(self.v4_local_weight)
        if self.v20_density_gate_enabled and self.v20_runtime_local_weight is not None:
            local_weight = self.v20_runtime_local_weight
            global_weight = 1.0 - local_weight
        elif self.v20_dynamic_local_enabled:
            local_weight = local_weight + self.v20_dynamic_quality_gain * (float(quality) - self.v20_dynamic_quality_target)
            local_weight = max(self.v20_dynamic_local_min, min(self.v20_dynamic_local_max, local_weight))
            global_weight = 1.0 - local_weight
        fused_conf = global_weight * global_conf + local_weight * local_conf
        weighted_parts = []
        if global_alpha.numel():
            weighted_parts.append(global_weight * global_alpha)
        if local_alpha.numel():
            weighted_parts.append(local_weight * local_alpha)
        mixed_alpha = torch.cat(weighted_parts) if weighted_parts else torch.zeros(0)
        if mixed_alpha.numel():
            mixed_alpha = mixed_alpha / mixed_alpha.sum().clamp_min(1e-6)
        entropy = float(-(mixed_alpha * mixed_alpha.clamp_min(1e-8).log()).sum().item()) if mixed_alpha.numel() else 0.0
        effective = float(1.0 / mixed_alpha.square().sum().clamp_min(1e-6).item()) if mixed_alpha.numel() else 0.0
        self.v4_last_router_strength = fused_conf
        scene_factor = 1.0
        if self.v4_current_scene in {"compound", "night", "small", "uav"}:
            scene_factor += self.v4_compound_gain
        diag = {
            "scene_id": float(self.SCENE_GROUPS.index(self.v4_current_scene) if self.v4_current_scene in self.SCENE_GROUPS else -1),
            "global_active_experts": float(len(self.global_bank)),
            "local_active_experts": float(len(local_bank)),
            "global_router_conf": global_conf,
            "local_router_conf": local_conf,
            "fused_router_conf": fused_conf,
            "dynamic_global_weight": global_weight,
            "dynamic_local_weight": local_weight,
            "density_gate_enabled": float(self.v20_density_gate_enabled),
            "density_gate_norm": self.v20_runtime_density_norm,
            "density_gate_quality": self.v20_runtime_density_quality,
            "density_gate_bucket": self.v20_runtime_density_bucket,
            "density_score_mul": self.v20_runtime_score_mul,
            "density_bias_mul": self.v20_runtime_bias_mul,
            "density_scene_box_mul": self.v20_runtime_scene_box_mul,
            "density_small_box_mul": self.v20_runtime_small_box_mul,
            "density_medium_box_mul": self.v20_runtime_medium_box_mul,
            "density_threshold_relax_mul": self.v20_runtime_threshold_relax_mul,
            "router_entropy": entropy,
            "router_effective_experts": effective,
            "total_active_experts": float(self._total_active_experts()),
            "cumulative_created_experts": float(self.v4_cumulative_created),
            "cumulative_replaced_experts": float(self.v4_cumulative_replaced),
            "scene_factor": scene_factor,
        }
        return mixed_alpha, total_created, total_replaced, diag

    def _adapt_pre_postprocess(
        self,
        outputs: Any,
        width: int,
        height: int,
        threshold: float,
        base_pred_override: dict[str, torch.Tensor] | None = None,
        route_override: tuple[torch.Tensor, int, int] | tuple[torch.Tensor, int, int, dict[str, float]] | None = None,
    ) -> dict[str, torch.Tensor]:
        base_pred = base_pred_override if base_pred_override is not None else self._postprocess_and_map(outputs, width, height, threshold)
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        if route_override is None:
            alpha, created, replaced, scene_diag = self._route_scene_aware(z, quality)
        elif len(route_override) == 4:
            alpha, created, replaced, scene_diag = route_override  # type: ignore[misc]
        else:
            alpha, created, replaced = route_override  # type: ignore[misc]
            scene_diag = {}
        if base_pred["scores"].numel() == 0:
            pred = self._empty_with_diag(created, replaced)
            pred["diagnostics"] = {**pred.get("diagnostics", {}), **scene_diag, "scene_quality": quality}
            return pred

        router_conf = float(scene_diag.get("fused_router_conf", 0.0))
        if router_conf <= 0:
            router_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        base_count = int(base_pred["scores"].numel())
        sparse_value = max(0.0, 1.0 - base_count / max(self.sparse_count, 1.0))

        logits_base = outputs.logits.detach()
        boxes_base = outputs.pred_boxes.detach()
        logits = logits_base.clone()
        pred_boxes = boxes_base.clone()
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=logits.device)
        mapped_probs = torch.sigmoid(logits[:, :, mapped_idx])
        class_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        class_mask[mapped_idx] = True

        scene_factor = float(scene_diag.get("scene_factor", 1.0))
        difficulty = float(router_conf * (0.55 + 0.45 * sparse_value) * scene_factor)
        count_gate_scale, count_gate_bucket = self._v142_count_gate(base_count)
        difficulty *= count_gate_scale
        quality_gate, box_quality_gate, threshold_quality_gate = self._v183_quality_gate(quality)
        difficulty *= quality_gate
        score_mul = float(getattr(self, "v20_runtime_score_mul", 1.0))
        bias_mul = float(getattr(self, "v20_runtime_bias_mul", 1.0))
        scene_box_mul = float(getattr(self, "v20_runtime_scene_box_mul", 1.0))
        small_box_mul = float(getattr(self, "v20_runtime_small_box_mul", 1.0))
        medium_box_mul = float(getattr(self, "v20_runtime_medium_box_mul", 1.0))
        threshold_relax_mul = float(getattr(self, "v20_runtime_threshold_relax_mul", 1.0))
        scene_score_strength = self.v4_scene_score_strength * score_mul
        query_score_gate = self._v346_query_score_gate(mapped_probs)
        logits[:, :, ~class_mask] -= (self.unmapped_class_suppression + 0.5 * scene_score_strength) * difficulty
        logits[:, :, mapped_idx] += query_score_gate * (self.mapped_class_bias * bias_mul + 0.5 * scene_score_strength) * difficulty
        centered = mapped_probs - mapped_probs.mean(dim=-1, keepdim=True)

        query_area = (boxes_base[:, :, 2].clamp_min(0.0) * boxes_base[:, :, 3].clamp_min(0.0)) * float(width * height)
        small_factor = (query_area < 32.0 * 32.0).float()
        medium_factor = ((query_area >= 32.0 * 32.0) & (query_area < 96.0 * 96.0)).float()
        v349_score_mul = 1.0 + self.v349_small_score_gain * small_factor + self.v349_medium_score_gain * medium_factor
        logits[:, :, mapped_idx] += (
            query_score_gate
            * v349_score_mul.unsqueeze(-1)
            * (self.score_strength * score_mul + scene_score_strength)
            * difficulty
            * centered
        )
        scale_gain = self.v4_scene_box_strength * scene_box_mul * box_quality_gate * difficulty * (
            self.v4_small_box_gain * small_box_mul * small_factor
            + self.v405_medium_box_gain * medium_box_mul * medium_factor
        )
        pred_boxes[:, :, 2:] = (pred_boxes[:, :, 2:] * (1.0 + scale_gain.unsqueeze(-1)).clamp(0.96, 1.05)).clamp(1e-4, 1.0)
        pred_boxes, source_box_diag = self._v355_source_box_stabilize(
            pred_boxes,
            boxes_base,
            small_factor,
            medium_factor,
        )

        threshold_scale = max(
            0.72,
            self.threshold_scale * (1.0 - self.v4_scene_threshold_relax * threshold_relax_mul * threshold_quality_gate * difficulty),
        )
        v6_floor = float(getattr(self, "v6_min_threshold_floor", 0.0))
        scene_name = str(getattr(self, "v4_current_scene", ""))
        bucket_name = str(getattr(self, "v4_current_bucket", ""))
        if scene_name == "rain" or "rain" in bucket_name.lower():
            v6_floor = max(v6_floor, float(getattr(self, "v6_rain_threshold_floor", 0.0)))
        if v6_floor > 0.0:
            threshold_scale = max(threshold_scale, v6_floor)
        if hasattr(self, "_v7_scene_threshold_multiplier"):
            threshold_scale *= float(self._v7_scene_threshold_multiplier())
        adapted_outputs = SimpleNamespace(logits=logits, pred_boxes=pred_boxes)
        pred = self._postprocess_and_map(adapted_outputs, width, height, threshold * threshold_scale)
        pred, recall_diag = self._recall_promote_predictions(adapted_outputs, pred, width, height, threshold, threshold_scale)
        pred, source_primary_diag = self._source_primary_merge(pred, base_pred)
        pred, anchor_diag = self._source_anchor_merge(pred, base_pred)
        pred, count_guard_diag = self._count_guard_prune(pred, base_pred)
        pred["diagnostics"] = {
            "active_experts": float(self._total_active_experts()),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "router_max_weight": router_conf,
            "base_count": float(base_count),
            "adapted_count": float(pred["scores"].numel()),
            "mean_score_diff": float((torch.sigmoid(logits[:, :, mapped_idx]) - mapped_probs).abs().mean().detach().cpu()),
            "max_box_diff": float((pred_boxes - boxes_base).abs().max().detach().cpu()),
            "sparse_factor": float(sparse_value),
            "scene_quality": quality,
            "count_gate_enabled": float(self.v142_count_gate_enabled),
            "count_gate_scale": float(count_gate_scale),
            "count_gate_bucket": float(count_gate_bucket),
            "v183_quality_gate_enabled": 1.0 if self.v183_quality_gate_enabled else 0.0,
            "v183_quality_gate": float(quality_gate),
            "v183_box_quality_gate": float(box_quality_gate),
            "v183_threshold_quality_gate": float(threshold_quality_gate),
            "v346_query_score_gate_enabled": 1.0 if self.v346_query_score_gate_enabled else 0.0,
            "v346_query_score_gate_mean": float(query_score_gate.mean().detach().cpu()),
            "v349_score_mul_mean": float(v349_score_mul.mean().detach().cpu()),
            "v349_small_query_ratio": float(small_factor.mean().detach().cpu()),
            "threshold_scale": float(threshold_scale),
            **source_box_diag,
            **recall_diag,
            **source_primary_diag,
            **anchor_diag,
            **count_guard_diag,
            **scene_diag,
        }
        return pred

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        base_pred = self._postprocess_and_map(outputs, width, height, threshold)
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            "stream_v4_scene_aware_global_local": 1.0,
        }
        return pred


class HFRTDetrV2StreamV5(HFRTDetrV2StreamV4):
    """stream_v5: local experts attached to encoder/decoder/head FFN outputs."""

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.v5_encoder_ffn_strength = float(args.stream_v5_encoder_ffn_strength)
        self.v5_decoder_ffn_strength = float(args.stream_v5_decoder_ffn_strength)
        self.v5_class_head_ffn_strength = float(args.stream_v5_class_head_ffn_strength)
        self.v5_box_head_ffn_strength = float(args.stream_v5_box_head_ffn_strength)
        self.v5_clamp = float(args.stream_v5_ffn_clamp)
        self.v5_route_conf = 0.0
        self.v5_scene_factor = 1.0
        self.v5_hooks_enabled = False
        self.v5_diag = {
            "v5_encoder_ffn_hooks": 0.0,
            "v5_decoder_ffn_hooks": 0.0,
            "v5_class_head_hooks": 0.0,
            "v5_box_head_hooks": 0.0,
            "v5_encoder_ffn_delta_norm": 0.0,
            "v5_decoder_ffn_delta_norm": 0.0,
            "v5_class_head_delta_norm": 0.0,
            "v5_box_head_delta_norm": 0.0,
        }
        self.v5_hook_counts = {
            "v5_encoder_ffn_hooks": 0.0,
            "v5_decoder_ffn_hooks": 0.0,
            "v5_class_head_hooks": 0.0,
            "v5_box_head_hooks": 0.0,
        }
        self._v5_hook_handles = []
        self._register_v5_ffn_hooks()

    def _reset_v5_diag(self) -> None:
        for key in self.v5_diag:
            self.v5_diag[key] = 0.0
        self.v5_diag.update(self.v5_hook_counts)

    def _ffn_residual(self, output: torch.Tensor, strength: float, kind: str) -> torch.Tensor:
        if not self.v5_hooks_enabled or strength <= 0 or not torch.is_tensor(output):
            return output
        scale = strength * self.v5_route_conf * self.v5_scene_factor
        if scale <= 0:
            return output
        if output.ndim >= 2:
            centered = output - output.mean(dim=-1, keepdim=True)
            denom = centered.flatten(1).std(dim=-1, keepdim=True).view(*centered.shape[:1], *([1] * (centered.ndim - 1))).clamp_min(1e-4)
            residual = (scale * centered / denom).clamp(-self.v5_clamp, self.v5_clamp)
        else:
            centered = output - output.mean()
            residual = (scale * centered / centered.std().clamp_min(1e-4)).clamp(-self.v5_clamp, self.v5_clamp)
        self.v5_diag[f"v5_{kind}_delta_norm"] += float(residual.norm().detach().cpu())
        return output + residual

    def _head_residual(self, output: torch.Tensor, strength: float, kind: str) -> torch.Tensor:
        if not self.v5_hooks_enabled or strength <= 0 or not torch.is_tensor(output):
            return output
        scale = strength * self.v5_route_conf * self.v5_scene_factor
        if scale <= 0:
            return output
        centered = output - output.mean(dim=-1, keepdim=True)
        residual = (scale * centered).clamp(-self.v5_clamp, self.v5_clamp)
        self.v5_diag[f"v5_{kind}_delta_norm"] += float(residual.norm().detach().cpu())
        return output + residual

    def _register_v5_ffn_hooks(self) -> None:
        for name, module in self.model.named_modules():
            if name == "model.encoder.aifi.0.layers.0.mlp":
                self.v5_hook_counts["v5_encoder_ffn_hooks"] += 1.0
                self._v5_hook_handles.append(
                    module.register_forward_hook(
                        lambda _m, _inp, out: self._ffn_residual(out, self.v5_encoder_ffn_strength, "encoder_ffn")
                    )
                )
            elif name.startswith("model.decoder.layers.") and name.endswith(".mlp"):
                self.v5_hook_counts["v5_decoder_ffn_hooks"] += 1.0
                self._v5_hook_handles.append(
                    module.register_forward_hook(
                        lambda _m, _inp, out: self._ffn_residual(out, self.v5_decoder_ffn_strength, "decoder_ffn")
                    )
                )
            elif name.startswith("model.decoder.class_embed."):
                self.v5_hook_counts["v5_class_head_hooks"] += 1.0
                self._v5_hook_handles.append(
                    module.register_forward_hook(
                        lambda _m, _inp, out: self._head_residual(out, self.v5_class_head_ffn_strength, "class_head")
                    )
                )
            elif name.startswith("model.decoder.bbox_embed.") and name.endswith(".layers.2"):
                self.v5_hook_counts["v5_box_head_hooks"] += 1.0
                self._v5_hook_handles.append(
                    module.register_forward_hook(
                        lambda _m, _inp, out: self._head_residual(out, self.v5_box_head_ffn_strength, "box_head")
                    )
                )

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        self._reset_v5_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        self.v5_hooks_enabled = False
        base_outputs = self.model(**inputs)
        base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))

        self.v5_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v5_hooks_enabled = False

        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            self.v5_hooks_enabled = True
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
            self.v5_hooks_enabled = False
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            **self.v5_diag,
            "stream_v5_ffn_local_expert": 1.0,
        }
        return pred


class HFRTDetrV2StreamV6(HFRTDetrV2StreamV5):
    """stream_v6: EFTP-style local MLP weight-delta experts with multi-expert routing."""

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.v6_weight_delta_scale = float(args.stream_v6_weight_delta_scale)
        self.v6_encoder_weight_scale = float(args.stream_v6_encoder_weight_scale)
        self.v6_decoder_weight_scale = float(args.stream_v6_decoder_weight_scale)
        self.v6_class_weight_scale = float(args.stream_v6_class_weight_scale)
        self.v6_box_weight_scale = float(args.stream_v6_box_weight_scale)
        self.v6_bias_scale = float(args.stream_v6_bias_scale)
        self.v6_delta_clamp = float(args.stream_v6_delta_clamp)
        self.v6_min_threshold_floor = float(getattr(args, "stream_v6_min_threshold_floor", 0.0))
        self.v6_rain_threshold_floor = float(getattr(args, "stream_v6_rain_threshold_floor", 0.0))
        self.v6_trainable_delta_rank = int(getattr(args, "stream_v6_trainable_delta_rank", 0))
        self.v6_trainable_delta_scale = float(getattr(args, "stream_v6_trainable_delta_scale", 1.0))
        self.v20_runtime_trainable_delta_scale = self.v6_trainable_delta_scale
        self.v20_runtime_box_weight_scale = float(getattr(args, "stream_v6_box_weight_scale", 0.7))
        self.v6_trainable_bias = bool(getattr(args, "stream_v6_trainable_bias", False))
        self.v6_ffn_scope = str(getattr(args, "stream_v6_ffn_scope", "legacy"))
        self.v30_per_expert_deltas = bool(getattr(args, "stream_v30_per_expert_deltas", False))
        self.v30_init_v_std = float(getattr(args, "stream_v30_init_v_std", 0.0))
        self.v31_expert_alpha_dropout = float(getattr(args, "stream_v31_expert_alpha_dropout", 0.0))
        self.v31_expert_alpha_temperature = float(getattr(args, "stream_v31_expert_alpha_temperature", 1.0))
        self.v30_experts_per_kind = {
            "encoder": int(getattr(args, "stream_v15_encoder_max_experts", 2)),
            "decoder": int(getattr(args, "stream_v15_decoder_max_experts", 2)),
            "class": int(getattr(args, "stream_v15_class_max_experts", 2)),
            "box": int(getattr(args, "stream_v15_box_max_experts", 2)),
        }
        self.v21_blackbox_coeffs = bool(getattr(args, "stream_v21_blackbox_coeffs", False))
        self.v21_latent_coeff_strength = float(getattr(args, "stream_v21_latent_coeff_strength", 0.20))
        self.v6_trainable_deltas = nn.ParameterDict()
        self.v6_hook_specs: dict[str, tuple[str, nn.Linear]] = {}
        self.v6_hooks_enabled = False
        self.v6_router_alpha = torch.zeros(0)
        self.v6_diag = {
            "v6_encoder_weight_delta_norm": 0.0,
            "v6_decoder_weight_delta_norm": 0.0,
            "v6_class_weight_delta_norm": 0.0,
            "v6_box_weight_delta_norm": 0.0,
            "v6_linear_hooks": 0.0,
            "v6_mlp_weight_delta_expert": 1.0,
            "v6_trainable_delta_norm": 0.0,
            "v6_trainable_params": 0.0,
        }
        self.v6_hook_count = 0.0
        self._v6_hook_handles = []
        self._register_v6_linear_hooks()
        self.v6_trainable_deltas.to(device)
        self.v6_diag["v6_trainable_params"] = float(sum(p.numel() for p in self.v6_trainable_deltas.parameters()))
        self.v6_supervised_warmup = bool(getattr(args, "stream_v6_supervised_warmup", False))
        self.v6_pseudo_warmup = bool(getattr(args, "stream_v6_pseudo_warmup", False))
        self.v6_warmup_lr = float(getattr(args, "stream_v6_warmup_lr", 5e-5))
        self.v6_warmup_weight_decay = float(getattr(args, "stream_v6_warmup_weight_decay", 0.01))
        self.v6_warmup_cls_weight = float(getattr(args, "stream_v6_warmup_cls_weight", 1.0))
        self.v6_warmup_box_weight = float(getattr(args, "stream_v6_warmup_box_weight", 4.0))
        self.v6_warmup_giou_weight = float(getattr(args, "stream_v6_warmup_giou_weight", 1.5))
        self.v6_warmup_teacher_weight = float(getattr(args, "stream_v6_warmup_teacher_weight", 0.05))
        self.v6_warmup_grad_clip = float(getattr(args, "stream_v6_warmup_grad_clip", 1.0))
        self.v6_warmup_stability_weight = float(getattr(args, "warmup_stability_weight", 1.0))
        self.v259_weighted_warmup_loss_enabled = bool(getattr(args, "stream_v259_weighted_warmup_loss_enabled", False))
        self.v260_warmup_loss_blend_enabled = bool(getattr(args, "stream_v260_warmup_loss_blend_enabled", False))
        self.v260_warmup_extra_cls_weight = float(getattr(args, "stream_v260_warmup_extra_cls_weight", 0.0))
        self.v260_warmup_extra_bbox_weight = float(getattr(args, "stream_v260_warmup_extra_bbox_weight", 0.0))
        self.v260_warmup_extra_giou_weight = float(getattr(args, "stream_v260_warmup_extra_giou_weight", 0.0))
        self.v376_warmup_stability_enabled = bool(getattr(args, "stream_v376_warmup_stability_enabled", False))
        self.v376_warmup_anchor_weight = float(getattr(args, "stream_v376_warmup_anchor_weight", 0.0))
        self.v376_warmup_small_box_gain = float(getattr(args, "stream_v376_warmup_small_box_gain", 0.0))
        self.v376_warmup_small_area_px = float(getattr(args, "stream_v376_warmup_small_area_px", 32.0 * 32.0))
        self.v397_warmup_source_box_refine_enabled = bool(getattr(args, "stream_v397_warmup_source_box_refine_enabled", False))
        self.v397_warmup_source_box_refine_weight = float(getattr(args, "stream_v397_warmup_source_box_refine_weight", 0.0))
        self.v397_warmup_source_box_refine_iou_floor = float(getattr(args, "stream_v397_warmup_source_box_refine_iou_floor", 0.25))
        self.v397_warmup_source_box_refine_score_floor = float(getattr(args, "stream_v397_warmup_source_box_refine_score_floor", 0.10))
        self.v397_warmup_source_box_refine_l1_weight = float(getattr(args, "stream_v397_warmup_source_box_refine_l1_weight", 1.0))
        self.v397_warmup_source_box_refine_giou_weight = float(getattr(args, "stream_v397_warmup_source_box_refine_giou_weight", 1.0))
        self.v401_router_trust_enabled = bool(getattr(args, "stream_v401_router_trust_enabled", False))
        self.v401_router_trust_weight = float(getattr(args, "stream_v401_router_trust_weight", 0.0))
        self.v401_router_anchor_l2_weight = float(getattr(args, "stream_v401_router_anchor_l2_weight", 1.0))
        self.v401_router_max_weight = float(getattr(args, "stream_v401_router_max_weight", 0.56))
        self.v401_router_max_penalty_weight = float(getattr(args, "stream_v401_router_max_penalty_weight", 1.0))
        self.v401_router_entropy_floor = float(getattr(args, "stream_v401_router_entropy_floor", 0.0))
        self.v401_router_entropy_weight = float(getattr(args, "stream_v401_router_entropy_weight", 0.0))
        self.v6_warmup_optimizer: torch.optim.Optimizer | None = None
        self.v6_warmup_steps = 0
        params = [p for p in self.v6_trainable_deltas.parameters() if p.requires_grad]
        if params and (self.v6_supervised_warmup or self.v6_pseudo_warmup):
            self.v6_warmup_optimizer = torch.optim.AdamW(
                params,
                lr=self.v6_warmup_lr,
                weight_decay=self.v6_warmup_weight_decay,
            )

    def _make_expert_coeffs(self, z: torch.Tensor, quality: float) -> dict[str, float]:
        if getattr(self, "v21_blackbox_coeffs", False):
            values = z.detach().float().flatten().to(self.device)
            if values.numel() < 4:
                values = torch.cat((values, torch.zeros(4 - values.numel(), device=self.device)))
            centered = torch.tanh(values[:4])
            base = max(0.2, min(1.25, float(quality) + 0.25))
            strength = max(0.0, float(getattr(self, "v21_latent_coeff_strength", 0.20)))
            coeff = {
                "encoder": base * (1.0 + strength * float(centered[0].item())),
                "decoder": base * (1.0 + strength * float(centered[1].item())),
                "class": base * (1.0 + strength * float(centered[2].item())),
                "box": base * (1.0 + strength * float(centered[3].item())),
            }
            return {key: max(0.15, min(1.35, value)) for key, value in coeff.items()}
        scene = self.v4_current_scene
        z0 = float(z[0].item()) if z.numel() else 0.0
        z1 = float(z[1].item()) if z.numel() > 1 else 0.0
        z2 = float(z[2].item()) if z.numel() > 2 else 0.0
        scene_gain = {
            "rain": (0.85, 1.05, 0.95, 1.10),
            "snow": (0.90, 1.00, 1.05, 1.05),
            "fog": (1.10, 0.95, 1.00, 1.00),
            "night": (1.05, 1.10, 1.10, 0.95),
            "compound": (1.15, 1.15, 1.10, 1.10),
            "small": (0.95, 1.05, 0.95, 1.25),
            "uav": (0.85, 1.10, 0.90, 1.20),
        }.get(scene, (1.0, 1.0, 1.0, 1.0))
        base = max(0.2, min(1.2, quality + 0.25))
        return {
            "encoder": base * scene_gain[0] * (1.0 + 0.25 * z0),
            "decoder": base * scene_gain[1] * (1.0 + 0.20 * z1),
            "class": base * scene_gain[2] * (1.0 + 0.15 * z2),
            "box": base * scene_gain[3] * (1.0 + 0.30 * abs(z1)),
        }

    def _new_expert_item(self, z: torch.Tensor, quality: float) -> dict[str, Any]:
        return {
            "prototype": z.clone(),
            "calls": 0.0,
            "reliability": max(quality, 0.25),
            "age": self.step,
            "coeffs": self._make_expert_coeffs(z, quality),
        }

    def _upsert_bank(self, bank: list[dict[str, Any]], z: torch.Tensor, quality: float, max_experts: int) -> tuple[torch.Tensor, int, int]:
        alpha, created, replaced = super()._upsert_bank(bank, z, quality, max_experts)
        for item in bank:
            if "coeffs" not in item:
                item["coeffs"] = self._make_expert_coeffs(item["prototype"], float(item.get("reliability", quality)))
        return alpha, created, replaced

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, float]:
        items = list(self.global_bank) + list(self.local_banks.get(self.v4_current_scene, []))
        if not items or alpha.numel() == 0:
            return {"encoder": 0.0, "decoder": 0.0, "class": 0.0, "box": 0.0}
        n = min(len(items), int(alpha.numel()))
        weights = alpha[:n]
        weights = weights / weights.sum().clamp_min(1e-6)
        out = {"encoder": 0.0, "decoder": 0.0, "class": 0.0, "box": 0.0}
        for w, item in zip(weights, items[:n]):
            coeffs = item.get("coeffs") or {}
            for key in out:
                out[key] += float(w.item()) * float(coeffs.get(key, 0.0))
        return out

    def _reset_v6_diag(self) -> None:
        for key in self.v6_diag:
            self.v6_diag[key] = 0.0
        self.v6_diag["v6_linear_hooks"] = self.v6_hook_count
        self.v6_diag["v6_mlp_weight_delta_expert"] = 1.0
        self.v6_diag["v6_trainable_params"] = float(sum(p.numel() for p in self.v6_trainable_deltas.parameters()))
        self.v20_runtime_trainable_delta_scale = self.v6_trainable_delta_scale
        self.v20_runtime_box_weight_scale = self.v6_box_weight_scale

    def _set_v20_v6_runtime(self, scores: torch.Tensor) -> None:
        self._set_v20_density_runtime(scores)
        self.v20_runtime_trainable_delta_scale = self.v6_trainable_delta_scale
        self.v20_runtime_box_weight_scale = self.v6_box_weight_scale
        if not self.v20_density_gate_enabled:
            return
        bucket = int(self.v20_runtime_density_bucket)
        if bucket == 0:
            self.v20_runtime_trainable_delta_scale = self.v20_density_low_delta
            self.v20_runtime_box_weight_scale = self.v20_density_low_box
        elif bucket == 2:
            self.v20_runtime_trainable_delta_scale = self.v20_density_high_delta
            self.v20_runtime_box_weight_scale = self.v20_density_high_box
        else:
            self.v20_runtime_trainable_delta_scale = self.v20_density_mid_delta
            self.v20_runtime_box_weight_scale = self.v20_density_mid_box

    @staticmethod
    def _safe_key(name: str) -> str:
        return name.replace(".", "__").replace("-", "_")

    def _register_trainable_delta(self, key: str, module: nn.Linear, kind: str = "") -> None:
        if self.v6_trainable_delta_rank <= 0:
            return
        rank = min(self.v6_trainable_delta_rank, int(module.in_features), int(module.out_features))
        if self.v30_per_expert_deltas and kind:
            experts = max(1, int(self.v30_experts_per_kind.get(kind, 1)))
            for slot in range(experts):
                u = torch.empty(int(module.out_features), rank, device=self.device)
                v = torch.empty(rank, int(module.in_features), device=self.device)
                nn.init.normal_(u, mean=0.0, std=1e-4)
                if self.v30_init_v_std > 0.0:
                    nn.init.normal_(v, mean=0.0, std=self.v30_init_v_std)
                else:
                    nn.init.zeros_(v)
                self.v6_trainable_deltas[f"{key}__e{slot}__u"] = nn.Parameter(u)
                self.v6_trainable_deltas[f"{key}__e{slot}__v"] = nn.Parameter(v)
                if self.v6_trainable_bias and module.bias is not None:
                    self.v6_trainable_deltas[f"{key}__e{slot}__b"] = nn.Parameter(torch.zeros(int(module.out_features), device=self.device))
            return
        u = torch.empty(int(module.out_features), rank, device=self.device)
        v = torch.zeros(rank, int(module.in_features), device=self.device)
        nn.init.normal_(u, mean=0.0, std=1e-4)
        self.v6_trainable_deltas[f"{key}__u"] = nn.Parameter(u)
        self.v6_trainable_deltas[f"{key}__v"] = nn.Parameter(v)
        if self.v6_trainable_bias and module.bias is not None:
            self.v6_trainable_deltas[f"{key}__b"] = nn.Parameter(torch.zeros(int(module.out_features), device=self.device))

    def stream_v6_trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.v6_trainable_deltas.parameters() if p.requires_grad]

    def _map_warmup_labels_to_coco(self, labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        src_labels = labels["class_labels"].detach().cpu()
        boxes = labels["boxes"].detach().cpu()
        mapped_labels, mapped_boxes = [], []
        for label, box in zip(src_labels, boxes):
            mapped = BDD_TO_COCO80.get(int(label.item()))
            if mapped is None:
                continue
            mapped_labels.append(mapped)
            mapped_boxes.append(box)
        if not mapped_labels:
            return None
        return {
            "class_labels": torch.tensor(mapped_labels, dtype=torch.long, device=self.device),
            "boxes": torch.stack(mapped_boxes).to(self.device),
        }

    def _stream_v6_pseudo_loss(self, student_outputs: Any, teacher_outputs: Any) -> torch.Tensor | None:
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=self.device)
        teacher_probs = torch.sigmoid(teacher_outputs.logits.detach()[:, :, mapped_idx])
        student_logits = student_outputs.logits[:, :, mapped_idx]
        confidence = teacher_probs.max(dim=-1).values
        mask = confidence > float(getattr(self, "eftp_tau_conf", 0.45))
        if int(mask.sum().item()) <= 0:
            return None
        cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(student_logits[mask], teacher_probs[mask])
        box_loss = torch.nn.functional.l1_loss(student_outputs.pred_boxes[mask], teacher_outputs.pred_boxes.detach()[mask])
        return self.v6_warmup_teacher_weight * cls_loss + self.v6_warmup_box_weight * box_loss

    def _stream_v6_loss_parts(self, outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        loss_dict = getattr(outputs, "loss_dict", None)
        if not isinstance(loss_dict, dict):
            return None
        parts = {"cls": [], "bbox": [], "giou": []}
        for key, value in loss_dict.items():
            if not torch.is_tensor(value):
                continue
            if "loss_vfl" in key or "loss_ce" in key or "loss_cls" in key:
                parts["cls"].append(value)
            elif "loss_bbox" in key:
                parts["bbox"].append(value)
            elif "loss_giou" in key:
                parts["giou"].append(value)
        zero = torch.zeros((), device=self.device)
        cls_loss = torch.stack(parts["cls"]).sum() if parts["cls"] else zero
        bbox_loss = torch.stack(parts["bbox"]).sum() if parts["bbox"] else zero
        giou_loss = torch.stack(parts["giou"]).sum() if parts["giou"] else zero
        return cls_loss, bbox_loss, giou_loss

    def _stream_v6_supervised_loss(self, outputs: Any) -> tuple[torch.Tensor | None, dict[str, float]]:
        loss_parts = self._stream_v6_loss_parts(outputs)
        if self.v260_warmup_loss_blend_enabled:
            base_loss = getattr(outputs, "loss", None)
            if loss_parts is None:
                return base_loss, {
                    "stream_v259_weighted_warmup_loss": 0.0,
                    "stream_v260_warmup_loss_blend": 0.0,
                    "stream_v259_loss_cls": 0.0,
                    "stream_v259_loss_bbox": 0.0,
                    "stream_v259_loss_giou": 0.0,
                }
            cls_loss, bbox_loss, giou_loss = loss_parts
            if base_loss is None:
                base_loss = torch.zeros((), device=self.device)
            loss = (
                base_loss
                + self.v260_warmup_extra_cls_weight * cls_loss
                + self.v260_warmup_extra_bbox_weight * bbox_loss
                + self.v260_warmup_extra_giou_weight * giou_loss
            )
            return loss, {
                "stream_v259_weighted_warmup_loss": 0.0,
                "stream_v260_warmup_loss_blend": 1.0,
                "stream_v259_loss_cls": float(cls_loss.detach().cpu()),
                "stream_v259_loss_bbox": float(bbox_loss.detach().cpu()),
                "stream_v259_loss_giou": float(giou_loss.detach().cpu()),
            }
        if not self.v259_weighted_warmup_loss_enabled:
            loss = getattr(outputs, "loss", None)
            return loss, {
                "stream_v259_weighted_warmup_loss": 0.0,
                "stream_v260_warmup_loss_blend": 0.0,
                "stream_v259_loss_cls": 0.0,
                "stream_v259_loss_bbox": 0.0,
                "stream_v259_loss_giou": 0.0,
            }
        if loss_parts is None:
            loss = getattr(outputs, "loss", None)
            return loss, {
                "stream_v259_weighted_warmup_loss": 0.0,
                "stream_v260_warmup_loss_blend": 0.0,
                "stream_v259_loss_cls": 0.0,
                "stream_v259_loss_bbox": 0.0,
                "stream_v259_loss_giou": 0.0,
            }
        cls_loss, bbox_loss, giou_loss = loss_parts
        loss = self.v6_warmup_cls_weight * cls_loss + self.v6_warmup_box_weight * bbox_loss + self.v6_warmup_giou_weight * giou_loss
        return loss, {
            "stream_v259_weighted_warmup_loss": 1.0,
            "stream_v260_warmup_loss_blend": 0.0,
            "stream_v259_loss_cls": float(cls_loss.detach().cpu()),
            "stream_v259_loss_bbox": float(bbox_loss.detach().cpu()),
            "stream_v259_loss_giou": float(giou_loss.detach().cpu()),
        }

    def _stream_v376_small_box_ratio(self, labels: dict[str, torch.Tensor] | None) -> float:
        if labels is None:
            return 0.0
        boxes = labels.get("boxes")
        if not torch.is_tensor(boxes) or boxes.numel() == 0:
            return 0.0
        area_px = boxes[:, 2].detach().float().clamp_min(0.0) * boxes[:, 3].detach().float().clamp_min(0.0)
        area_px = area_px * (512.0 * 512.0)
        return float((area_px < self.v376_warmup_small_area_px).float().mean().cpu())

    def _stream_v376_warmup_stability_loss(
        self,
        outputs: Any,
        teacher_outputs: Any | None,
        labels: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        zero = torch.zeros((), device=self.device)
        diag = {
            "stream_v376_warmup_stability": 0.0,
            "stream_v376_warmup_stability_weight": float(self.v6_warmup_stability_weight),
            "stream_v376_warmup_small_ratio": 0.0,
            "stream_v376_warmup_small_box_extra": 0.0,
            "stream_v376_warmup_anchor_extra": 0.0,
        }
        if not self.v376_warmup_stability_enabled:
            return zero, diag
        extra = zero
        small_ratio = self._stream_v376_small_box_ratio(labels)
        diag["stream_v376_warmup_stability"] = 1.0
        diag["stream_v376_warmup_small_ratio"] = small_ratio
        if self.v376_warmup_small_box_gain > 0.0 and small_ratio > 0.0:
            loss_parts = self._stream_v6_loss_parts(outputs)
            if loss_parts is not None:
                _cls_loss, bbox_loss, giou_loss = loss_parts
                box_extra = self.v376_warmup_small_box_gain * small_ratio * (
                    self.v6_warmup_box_weight * bbox_loss + self.v6_warmup_giou_weight * giou_loss
                )
                extra = extra + box_extra
                diag["stream_v376_warmup_small_box_extra"] = float(box_extra.detach().cpu())
        if self.v376_warmup_anchor_weight > 0.0 and teacher_outputs is not None:
            anchor_loss = self._stream_v6_pseudo_loss(outputs, teacher_outputs)
            if anchor_loss is not None and torch.isfinite(anchor_loss):
                anchor_extra = self.v376_warmup_anchor_weight * anchor_loss
                extra = extra + anchor_extra
                diag["stream_v376_warmup_anchor_extra"] = float(anchor_extra.detach().cpu())
        return self.v6_warmup_stability_weight * extra, diag

    def _stream_v397_warmup_source_box_refine_loss(
        self,
        outputs: Any,
        source_outputs: Any | None,
        labels: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        zero = torch.zeros((), device=self.device)
        diag = {
            "stream_v397_warmup_source_box_refine": 0.0,
            "stream_v397_warmup_source_box_pairs": 0.0,
            "stream_v397_warmup_source_box_refined": 0.0,
            "stream_v397_warmup_source_box_anchor_iou": 0.0,
            "stream_v397_warmup_source_box_anchor_score": 0.0,
            "stream_v397_warmup_source_box_extra": 0.0,
        }
        if (
            not self.v397_warmup_source_box_refine_enabled
            or self.v397_warmup_source_box_refine_weight <= 0.0
            or source_outputs is None
            or labels is None
        ):
            return zero, diag
        student_boxes = getattr(outputs, "pred_boxes", None)
        source_boxes = getattr(source_outputs, "pred_boxes", None)
        source_logits = getattr(source_outputs, "logits", None)
        target_boxes = labels.get("boxes")
        target_labels = labels.get("class_labels")
        if (
            not torch.is_tensor(student_boxes)
            or not torch.is_tensor(source_boxes)
            or not torch.is_tensor(source_logits)
            or not torch.is_tensor(target_boxes)
            or not torch.is_tensor(target_labels)
            or student_boxes.numel() == 0
            or source_boxes.numel() == 0
            or target_boxes.numel() == 0
        ):
            return zero, diag
        valid = (target_labels >= 0) & (target_labels < source_logits.shape[-1])
        if not bool(valid.any()):
            return zero, diag
        target_boxes = target_boxes[valid].to(self.device).float().clamp(0.0, 1.0)
        target_labels = target_labels[valid].to(self.device).long()
        anchor_boxes = source_boxes.detach()[0].float().clamp(0.0, 1.0)
        anchor_logits = source_logits.detach()[0]
        anchor_scores = torch.sigmoid(anchor_logits[:, target_labels])
        anchor_iou = _pairwise_xyxy_iou(_cxcywh_to_xyxy(anchor_boxes).detach().cpu(), _cxcywh_to_xyxy(target_boxes).detach().cpu()).to(self.device)
        with torch.no_grad():
            cls_cost = -anchor_scores
            bbox_cost = torch.cdist(anchor_boxes, target_boxes, p=1)
            cost = cls_cost + 5.0 * bbox_cost + 2.0 * (1.0 - anchor_iou)
            src_idx, tgt_idx = linear_sum_assignment(cost.detach().cpu().numpy())
        src = torch.as_tensor(src_idx, device=self.device, dtype=torch.long)
        tgt = torch.as_tensor(tgt_idx, device=self.device, dtype=torch.long)
        if src.numel() == 0:
            return zero, diag
        matched_iou = anchor_iou[src, tgt]
        matched_scores = anchor_scores[src, tgt]
        keep = (
            matched_iou >= self.v397_warmup_source_box_refine_iou_floor
        ) & (
            matched_scores >= self.v397_warmup_source_box_refine_score_floor
        )
        diag["stream_v397_warmup_source_box_refine"] = 1.0
        diag["stream_v397_warmup_source_box_pairs"] = float(src.numel())
        diag["stream_v397_warmup_source_box_anchor_iou"] = float(matched_iou.mean().detach().cpu())
        diag["stream_v397_warmup_source_box_anchor_score"] = float(matched_scores.mean().detach().cpu())
        if not bool(keep.any()):
            return zero, diag
        src = src[keep]
        tgt = tgt[keep]
        refined_boxes = student_boxes[0, src].float().clamp(0.0, 1.0)
        refined_targets = target_boxes[tgt]
        l1 = torch.nn.functional.l1_loss(refined_boxes, refined_targets)
        giou = (
            1.0
            - generalized_box_iou(
                _cxcywh_to_xyxy(refined_boxes).clamp(0.0, 1.0),
                _cxcywh_to_xyxy(refined_targets).clamp(0.0, 1.0),
            ).diag()
        ).mean()
        extra = self.v397_warmup_source_box_refine_weight * (
            self.v397_warmup_source_box_refine_l1_weight * l1
            + self.v397_warmup_source_box_refine_giou_weight * giou
        )
        diag["stream_v397_warmup_source_box_refined"] = float(src.numel())
        diag["stream_v397_warmup_source_box_extra"] = float(extra.detach().cpu())
        return extra, diag

    def _stream_v401_router_trust_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        zero = torch.zeros((), device=self.device)
        diag = {
            "stream_v401_router_trust": 0.0,
            "stream_v401_router_anchor_l2": 0.0,
            "stream_v401_router_max_excess": 0.0,
            "stream_v401_router_entropy_gap": 0.0,
            "stream_v401_router_trust_extra": 0.0,
        }
        if not self.v401_router_trust_enabled or self.v401_router_trust_weight <= 0.0:
            return zero, diag
        stage_alphas = getattr(self, "v14_stage_router_alpha", None)
        anchor_alphas = getattr(self, "v14_stage_router_anchor_alpha", None)
        if not isinstance(stage_alphas, dict) or not isinstance(anchor_alphas, dict):
            return zero, diag

        anchor_terms: list[torch.Tensor] = []
        max_terms: list[torch.Tensor] = []
        entropy_terms: list[torch.Tensor] = []
        for key, alpha in stage_alphas.items():
            anchor = anchor_alphas.get(key)
            if not torch.is_tensor(alpha) or not torch.is_tensor(anchor) or alpha.numel() == 0 or anchor.numel() == 0:
                continue
            n = min(alpha.numel(), anchor.numel())
            cur = alpha[:n].float()
            ref = anchor[:n].to(cur.device).float().detach()
            ref = ref / ref.sum().clamp_min(1e-6)
            anchor_terms.append((cur - ref).square().mean())
            max_terms.append(torch.nn.functional.relu(cur.max() - self.v401_router_max_weight).square())
            if self.v401_router_entropy_floor > 0.0:
                entropy = -(cur * cur.clamp_min(1e-8).log()).sum()
                entropy_terms.append(torch.nn.functional.relu(self.v401_router_entropy_floor - entropy).square())

        if not anchor_terms:
            return zero, diag
        anchor_l2 = torch.stack(anchor_terms).mean()
        max_excess = torch.stack(max_terms).mean() if max_terms else zero
        entropy_gap = torch.stack(entropy_terms).mean() if entropy_terms else zero
        extra = self.v401_router_trust_weight * (
            self.v401_router_anchor_l2_weight * anchor_l2
            + self.v401_router_max_penalty_weight * max_excess
            + self.v401_router_entropy_weight * entropy_gap
        )
        diag["stream_v401_router_trust"] = 1.0
        diag["stream_v401_router_anchor_l2"] = float(anchor_l2.detach().cpu())
        diag["stream_v401_router_max_excess"] = float(max_excess.detach().cpu())
        diag["stream_v401_router_entropy_gap"] = float(entropy_gap.detach().cpu())
        diag["stream_v401_router_trust_extra"] = float(extra.detach().cpu())
        return extra, diag

    def warmup_batch(self, batch: dict[str, Any], image_root: str, threshold: float) -> dict[str, float]:
        file_name = batch["meta"][0]["file_name"]
        image = Image.open(Path(image_root) / file_name).convert("RGB")
        previous_warmup_phase = bool(getattr(self, "v227_warmup_phase", False))
        self.v227_warmup_phase = True
        try:
            inputs, route_info, _preprocess_diag, route_override = self.prepare_stream_v6_route(
                image,
                threshold,
                update_bank=True,
            )
        finally:
            self.v227_warmup_phase = previous_warmup_phase
        warmup_quality = self._prediction_quality(route_info["base_pred"].get("scores", torch.empty(0, device=self.device)))
        router_warmup_diag: dict[str, float] = {}
        if self.v6_warmup_optimizer is None:
            router_warmup_diag = self._v449_router_warmup_update(warmup_quality)
            return {
                "stream_v6_warmup_train_enabled": 0.0,
                "stream_v6_warmup_loss": 0.0,
                "stream_v6_warmup_steps": float(self.v6_warmup_steps),
                "stream_v6_warmup_created": float(route_override[1]),
                "stream_v6_warmup_replaced": float(route_override[2]),
                **router_warmup_diag,
            }
        self._reset_v5_diag()
        self._reset_v6_diag()
        self.model.eval()
        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        mapped = self._map_warmup_labels_to_coco(batch["labels"][0]) if self.v6_supervised_warmup else None
        outputs = None
        anchor_outputs = route_info["base_pred"].get("raw_outputs", None)
        needs_warmup_anchor = (
            self.v376_warmup_stability_enabled and self.v376_warmup_anchor_weight > 0.0
        ) or (
            self.v397_warmup_source_box_refine_enabled and self.v397_warmup_source_box_refine_weight > 0.0
        )
        if needs_warmup_anchor and anchor_outputs is None:
            self.v6_hooks_enabled = False
            with torch.no_grad():
                anchor_outputs = self.model(**inputs)
            self.v6_hooks_enabled = True
        loss = None
        loss_diag: dict[str, float] = {}
        if mapped is not None:
            outputs = self.model(**inputs, labels=[mapped])
            supervised_loss, loss_diag = self._stream_v6_supervised_loss(outputs)
            stability_loss, stability_diag = self._stream_v376_warmup_stability_loss(
                outputs,
                anchor_outputs,
                mapped,
            )
            refine_loss, refine_diag = self._stream_v397_warmup_source_box_refine_loss(
                outputs,
                anchor_outputs,
                mapped,
            )
            router_trust_loss, router_trust_diag = self._stream_v401_router_trust_loss()
            loss_diag.update(stability_diag)
            loss_diag.update(refine_diag)
            loss_diag.update(router_trust_diag)
            if supervised_loss is not None:
                supervised_loss = supervised_loss + stability_loss + refine_loss + router_trust_loss
            if supervised_loss is not None and torch.isfinite(supervised_loss):
                loss = supervised_loss
        if loss is None and self.v6_pseudo_warmup:
            outputs = self.model(**inputs)
            loss = self._stream_v6_pseudo_loss(outputs, route_info["base_pred"].get("raw_outputs", None)) if False else None
        self.v6_hooks_enabled = False
        if loss is None or not torch.isfinite(loss):
            self.v6_warmup_optimizer.zero_grad(set_to_none=True)
            router_warmup_diag = self._v449_router_warmup_update(warmup_quality)
            return {
                "stream_v6_warmup_train_enabled": 1.0,
                "stream_v6_warmup_skipped": 1.0,
                "stream_v6_warmup_loss": float("nan") if loss is not None else 0.0,
                "stream_v6_warmup_steps": float(self.v6_warmup_steps),
                "stream_v6_warmup_created": float(route_override[1]),
                "stream_v6_warmup_replaced": float(route_override[2]),
                **router_warmup_diag,
            }
        self.v6_warmup_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.v6_warmup_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.stream_v6_trainable_parameters(), self.v6_warmup_grad_clip)
        self.v6_warmup_optimizer.step()
        self.v6_warmup_steps += 1
        router_warmup_diag = self._v449_router_warmup_update(warmup_quality)
        return {
            "stream_v6_warmup_train_enabled": 1.0,
            "stream_v6_warmup_skipped": 0.0,
            "stream_v6_warmup_loss": float(loss.detach().cpu()),
            "stream_v6_warmup_steps": float(self.v6_warmup_steps),
            "stream_v6_warmup_created": float(route_override[1]),
            "stream_v6_warmup_replaced": float(route_override[2]),
            **router_warmup_diag,
            **loss_diag,
            **self.v6_diag,
        }

    def stream_v6_state_dict(self) -> dict[str, Any]:
        return {
            "trainable_deltas": self.v6_trainable_deltas.state_dict(),
            "global_bank": self.global_bank,
            "local_banks": self.local_banks,
            "step": self.step,
            "v4_cumulative_created": self.v4_cumulative_created,
            "v4_cumulative_replaced": self.v4_cumulative_replaced,
        }

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:
        state = payload.get("stream_v6_state", payload)
        delta_state = state.get("trainable_deltas", state)
        result = self.v6_trainable_deltas.load_state_dict(delta_state, strict=False)
        self.global_bank = self._bank_to_device(state.get("global_bank", self.global_bank))
        self.local_banks = {key: self._bank_to_device(value) for key, value in state.get("local_banks", self.local_banks).items()}
        self.step = int(state.get("step", self.step))
        self.v4_cumulative_created = int(state.get("v4_cumulative_created", self.v4_cumulative_created))
        self.v4_cumulative_replaced = int(state.get("v4_cumulative_replaced", self.v4_cumulative_replaced))
        return {"missing": len(result.missing_keys), "unexpected": len(result.unexpected_keys)}

    def _bank_to_device(self, bank: list[dict[str, Any]]) -> list[dict[str, Any]]:
        moved = []
        for item in bank:
            out = dict(item)
            if torch.is_tensor(out.get("prototype")):
                out["prototype"] = out["prototype"].to(self.device)
            moved.append(out)
        return moved

    def load_stream_v6_checkpoint(self, path: str | Path) -> dict[str, int]:
        checkpoint = torch.load(Path(path), map_location=self.device)
        return self.load_stream_v6_state_dict(checkpoint)

    def _trainable_delta(self, key: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        u = self.v6_trainable_deltas.get(f"{key}__u")
        v = self.v6_trainable_deltas.get(f"{key}__v")
        if u is None or v is None:
            return None, None
        weight = torch.matmul(u, v)
        bias = self.v6_trainable_deltas.get(f"{key}__b")
        return weight, bias

    def _per_expert_trainable_delta(self, key: str, kind: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        stage_alpha = getattr(self, "v14_stage_router_alpha", {}).get(kind) if hasattr(self, "v14_stage_router_alpha") else None
        if not torch.is_tensor(stage_alpha) or stage_alpha.numel() == 0:
            return None, None
        experts = max(1, int(self.v30_experts_per_kind.get(kind, 1)))
        n = min(experts, int(stage_alpha.numel()))
        weights = stage_alpha[:n].to(self.device).float()
        temperature = max(float(self.v31_expert_alpha_temperature), 1e-4)
        if abs(temperature - 1.0) > 1e-6:
            weights = torch.softmax(weights.clamp_min(1e-8).log() / temperature, dim=0)
        if torch.is_grad_enabled() and self.v31_expert_alpha_dropout > 0.0 and weights.numel() > 1:
            keep_prob = max(1e-4, min(1.0, 1.0 - self.v31_expert_alpha_dropout))
            mask = (torch.rand_like(weights) < keep_prob).float()
            if float(mask.sum().detach().cpu()) <= 0.0:
                mask[int(torch.argmax(weights).detach().cpu())] = 1.0
            weights = weights * mask
        weights = weights / weights.sum().clamp_min(1e-6)
        merged_weight = None
        merged_bias = None
        for slot, alpha_value in enumerate(weights):
            u = self.v6_trainable_deltas.get(f"{key}__e{slot}__u")
            v = self.v6_trainable_deltas.get(f"{key}__e{slot}__v")
            if u is None or v is None:
                continue
            delta = torch.matmul(u, v) * alpha_value
            merged_weight = delta if merged_weight is None else merged_weight + delta
            bias = self.v6_trainable_deltas.get(f"{key}__e{slot}__b")
            if bias is not None:
                weighted_bias = bias * alpha_value
                merged_bias = weighted_bias if merged_bias is None else merged_bias + weighted_bias
        return merged_weight, merged_bias

    def _linear_delta_hook(self, module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor, kind: str) -> torch.Tensor:
        if not self.v6_hooks_enabled or not torch.is_tensor(output) or not inputs or not torch.is_tensor(inputs[0]):
            return output
        coeff = self._mixed_coeffs(self.v6_router_alpha).get(kind, 0.0)
        if torch.is_tensor(coeff):
            if float(coeff.detach().abs().cpu()) <= 1e-8:
                return output
        elif coeff == 0.0:
            return output
        scale_map = {
            "encoder": self.v6_encoder_weight_scale,
            "decoder": self.v6_decoder_weight_scale,
            "class": self.v6_class_weight_scale,
            "box": self.v20_runtime_box_weight_scale,
        }
        scale = self.v6_weight_delta_scale * scale_map[kind] * coeff * self.v5_route_conf * self.v5_scene_factor
        if scale <= 0:
            return output
        weight = module.weight.detach()
        weight_norm = weight / weight.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-4).view(weight.shape[0], *([1] * (weight.ndim - 1)))
        delta_weight = (scale * weight_norm).clamp(-self.v6_delta_clamp, self.v6_delta_clamp)
        delta_bias = None
        if getattr(module, "bias", None) is not None:
            delta_bias = (self.v6_bias_scale * scale * module.bias.detach()).clamp(-self.v6_delta_clamp, self.v6_delta_clamp)
        delta = torch.nn.functional.linear(inputs[0], delta_weight, delta_bias)
        key = getattr(module, "_stream_v6_delta_key", "")
        if key and self.v30_per_expert_deltas:
            train_weight, train_bias = self._per_expert_trainable_delta(key, kind)
        else:
            train_weight, train_bias = self._trainable_delta(key) if key else (None, None)
        if train_weight is not None:
            train_scale = self.v20_runtime_trainable_delta_scale * scale_map[kind] * coeff * self.v5_route_conf * self.v5_scene_factor
            train_delta = torch.nn.functional.linear(
                inputs[0],
                (train_scale * train_weight).clamp(-self.v6_delta_clamp, self.v6_delta_clamp),
                (train_scale * train_bias).clamp(-self.v6_delta_clamp, self.v6_delta_clamp) if train_bias is not None else None,
            )
            delta = delta + train_delta
            self.v6_diag["v6_trainable_delta_norm"] += float(train_delta.norm().detach().cpu())
        self.v6_diag[f"v6_{kind}_weight_delta_norm"] += float(delta.norm().detach().cpu())
        return output + delta

    def _register_v6_linear_hooks(self) -> None:
        for name, module in self.model.named_modules():
            kind = ""
            if self.v6_ffn_scope == "full":
                if name.startswith("model.encoder.") and ".mlp.fc" in name:
                    kind = "encoder"
                elif name.startswith("model.decoder.layers.") and ".mlp.fc" in name:
                    kind = "decoder"
                elif name.startswith("model.decoder.class_embed."):
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.") and ".layers." in name:
                    kind = "box"
            elif self.v6_ffn_scope == "encoder_last_ffn":
                if name.startswith("model.encoder.") and ".mlp.fc" in name:
                    kind = "encoder"
            elif self.v6_ffn_scope == "decoder_last_ffn":
                if name.startswith("model.decoder.layers.5.mlp.") and ".fc" in name:
                    kind = "decoder"
            elif self.v6_ffn_scope == "head_last":
                if name == "model.decoder.class_embed.5":
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.5.") and ".layers." in name:
                    kind = "box"
            elif self.v6_ffn_scope == "no_encoder_full":
                if name.startswith("model.decoder.layers.") and ".mlp.fc" in name:
                    kind = "decoder"
                elif name.startswith("model.decoder.class_embed."):
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.") and ".layers." in name:
                    kind = "box"
            elif self.v6_ffn_scope == "decoder_last_head":
                if name.startswith("model.decoder.layers.5.mlp.") and ".fc" in name:
                    kind = "decoder"
                elif name == "model.decoder.class_embed.5":
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.5.") and ".layers." in name:
                    kind = "box"
            elif self.v6_ffn_scope == "encoder_decoder_last":
                if name.startswith("model.encoder.") and ".mlp.fc" in name:
                    kind = "encoder"
                elif name.startswith("model.decoder.layers.5.mlp.") and ".fc" in name:
                    kind = "decoder"
            elif self.v6_ffn_scope == "last_all":
                if name.startswith("model.encoder.") and ".mlp.fc" in name:
                    kind = "encoder"
                elif name.startswith("model.decoder.layers.5.mlp.") and ".fc" in name:
                    kind = "decoder"
                elif name == "model.decoder.class_embed.5":
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.5.") and ".layers." in name:
                    kind = "box"
            else:
                if name == "model.encoder.aifi.0.layers.0.mlp.fc2":
                    kind = "encoder"
                elif name.startswith("model.decoder.layers.") and name.endswith(".mlp.fc2"):
                    kind = "decoder"
                elif name.startswith("model.decoder.class_embed."):
                    kind = "class"
                elif name.startswith("model.decoder.bbox_embed.") and name.endswith(".layers.2"):
                    kind = "box"
            if not kind:
                continue
            if name.startswith("model.decoder.class_embed."):
                kind = "class"
            elif name.startswith("model.decoder.bbox_embed."):
                kind = "box"
            if not isinstance(module, nn.Linear):
                continue
            key = self._safe_key(name)
            module._stream_v6_delta_key = key
            self.v6_hook_specs[key] = (kind, module)
            self._register_trainable_delta(key, module, kind)
            self.v6_hook_count += 1.0
            self._v6_hook_handles.append(
                module.register_forward_hook(
                    lambda m, inp, out, hook_kind=kind: self._linear_delta_hook(m, inp, out, hook_kind)
                )
            )

    def prepare_stream_v6_route(
        self,
        image: Image.Image,
        threshold: float,
        update_bank: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float], Any]:
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        with torch.no_grad():
            base_outputs = self.model(**inputs)
            base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
            self._set_v20_v6_runtime(base_pred["scores"])
            z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
            quality = self._prediction_quality(base_pred["scores"])
            if update_bank:
                route_override = self._route_scene_aware(z, quality)
            else:
                route_override = (self.v6_router_alpha, 0, 0, {})
        self.v6_router_alpha = route_override[0].detach()
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))
        return inputs, {"width": width, "height": height, "base_pred": base_pred}, preprocess_diag, route_override

    def forward_stream_v6_student(self, inputs: dict[str, torch.Tensor]) -> Any:
        self._reset_v5_diag()
        self._reset_v6_diag()
        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v6_hooks_enabled = False
        return outputs

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        self.step += 1
        self._reset_v5_diag()
        self._reset_v6_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        base_outputs = self.model(**inputs)
        base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
        self._set_v20_v6_runtime(base_pred["scores"])
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        self.v6_router_alpha = route_override[0].detach()
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v6_hooks_enabled = False

        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            self.v6_hooks_enabled = True
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
            self.v6_hooks_enabled = False
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            **self.v5_diag,
            **self.v6_diag,
            "stream_v6_eftp_mlp_weight_delta": 1.0,
            "v20_runtime_trainable_delta_scale": self.v20_runtime_trainable_delta_scale,
            "v20_runtime_box_weight_scale": self.v20_runtime_box_weight_scale,
        }
        return pred


class HFRTDetrV2StreamV12(HFRTDetrV2StreamV6):
    """stream_v12: black-box latent expert mixing without scene-fixed banks.

    This keeps the stream_v6 MLP weight-delta adaptation path and unified input
    preprocessing, but removes scene-named local banks. Experts are latent slots
    generated from the current drift embedding. Routing is a soft top-k mixture
    over all active experts, so mixed shifts can be represented as a weighted
    combination of multiple latent experts without assigning an expert to rain,
    fog, night, or any other hand-written class.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.global_bank = []
        self.local_banks = {}
        self.v4_current_scene = "latent"
        self.v12_min_experts = int(getattr(args, "stream_v12_min_experts", 4))

    def set_scene_context(self, bucket: str, dimension: str = "") -> None:
        self.v4_current_bucket = bucket or "generic"
        self.v4_current_scene = "latent"

    def _drift_embedding(self, scores: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return HFRTDetrV2StreamV2._drift_embedding(self, scores, boxes, labels)

    def _all_bank_slots(self) -> list[tuple[list[dict[str, Any]], int, dict[str, Any]]]:
        return [(self.global_bank, idx, item) for idx, item in enumerate(self.global_bank)]

    def _total_active_experts(self) -> int:
        return len(self.global_bank)

    def _make_expert_coeffs(self, z: torch.Tensor, quality: float) -> dict[str, float]:
        z0 = float(z[0].item()) if z.numel() else 0.0
        z1 = float(z[1].item()) if z.numel() > 1 else 0.0
        z2 = float(z[2].item()) if z.numel() > 2 else 0.0
        z3 = float(z[3].item()) if z.numel() > 3 else 0.0
        z4 = float(z[4].item()) if z.numel() > 4 else 0.0
        z5 = float(z[5].item()) if z.numel() > 5 else 0.0
        base = max(0.2, min(1.2, quality + 0.25))
        density_gain = 1.0 + 0.20 * z3
        small_gain = 1.0 + 0.35 * z4
        mid_gain = 1.0 + 0.18 * z5
        confidence_gain = 1.0 + 0.20 * z0
        uncertainty_gain = 1.0 + 0.25 * z1
        max_score_gain = 1.0 + 0.15 * z2
        return {
            "encoder": base * density_gain * confidence_gain,
            "decoder": base * density_gain * uncertainty_gain,
            "class": base * confidence_gain * max_score_gain,
            "box": base * small_gain * mid_gain * uncertainty_gain,
        }

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:
        max_experts = self.v4_total_max_experts or self.v4_global_max_experts
        pre_created = 0
        if (
            not bool(getattr(self, "retention_eval_mode", False))
            and self.global_bank
            and len(self.global_bank) < min(self.v12_min_experts, max_experts)
            and quality >= self.v4_min_quality
        ):
            self.global_bank.append(self._new_expert_item(z, quality))
            pre_created = 1
        alpha, created, replaced = self._upsert_bank(self.global_bank, z, quality, max_experts)
        created += pre_created
        self.v4_cumulative_created += created
        self.v4_cumulative_replaced += replaced
        router_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        entropy = float(-(alpha * alpha.clamp_min(1e-8).log()).sum().item()) if alpha.numel() else 0.0
        effective = float(1.0 / alpha.square().sum().clamp_min(1e-6).item()) if alpha.numel() else 0.0
        self.v4_last_router_strength = router_conf
        diag = {
            "scene_id": -1.0,
            "latent_blackbox_expert_bank": 1.0,
            "global_active_experts": float(len(self.global_bank)),
            "local_active_experts": 0.0,
            "global_router_conf": router_conf,
            "local_router_conf": 0.0,
            "fused_router_conf": router_conf,
            "router_entropy": entropy,
            "router_effective_experts": effective,
            "total_active_experts": float(len(self.global_bank)),
            "cumulative_created_experts": float(self.v4_cumulative_created),
            "cumulative_replaced_experts": float(self.v4_cumulative_replaced),
            "scene_factor": 1.0,
        }
        return alpha, created, replaced, diag

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, float]:
        items = list(self.global_bank)
        if not items or alpha.numel() == 0:
            return {"encoder": 0.0, "decoder": 0.0, "class": 0.0, "box": 0.0}
        n = min(len(items), int(alpha.numel()))
        weights = alpha[:n] / alpha[:n].sum().clamp_min(1e-6)
        out = {"encoder": 0.0, "decoder": 0.0, "class": 0.0, "box": 0.0}
        for w, item in zip(weights, items[:n]):
            coeffs = item.get("coeffs") or {}
            for key in out:
                out[key] += float(w.item()) * float(coeffs.get(key, 0.0))
        return out

    def stream_v6_state_dict(self) -> dict[str, Any]:
        state = super().stream_v6_state_dict()
        state["latent_bank"] = self.global_bank
        state["local_banks"] = {}
        return state

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:
        state = payload.get("stream_v6_state", payload)
        result = super().load_stream_v6_state_dict(payload)
        latent_bank = state.get("latent_bank", state.get("global_bank", self.global_bank))
        self.global_bank = self._bank_to_device(latent_bank)
        self.local_banks = {}
        return result


class HFRTDetrV2StreamV13(HFRTDetrV2StreamV12):
    """stream_v13: EFTP-style trainable router for latent FFN experts.

    The expert bank remains black-box and latent, as in stream_v12. The router
    is now a trainable MLP that receives only frozen global-model pre-FFN
    activation statistics from encoder, decoder, class head, and box head. It
    does not consume final detection score/box/label drift statistics.
    """

    V13_FEATURE_KEYS = ("encoder", "decoder", "class", "box")

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        self.v13_router_enabled = bool(getattr(args, "stream_v13_router_enabled", True))
        self.v13_router_hidden = int(getattr(args, "stream_v13_router_hidden", 64))
        self.v13_router_depth = max(1, int(getattr(args, "stream_v13_router_depth", 1)))
        self.v13_router_source = str(getattr(args, "stream_v13_router_source", "pre_ffn"))
        self.v13_router_prompt = str(getattr(args, "stream_v13_router_prompt", "source-domain restoration through black-box local expert fusion"))
        self.v13_router_blend = float(getattr(args, "stream_v13_router_blend", 0.70))
        self.v13_stage_gate_strength = float(getattr(args, "stream_v13_stage_gate_strength", 0.20))
        self.v25_route_bank_with_pre_ffn = bool(getattr(args, "stream_v25_route_bank_with_pre_ffn", False))
        self.v13_feature_capture_enabled = False
        self.v13_feature_sums: dict[str, torch.Tensor] = {}
        self.v13_feature_counts: dict[str, float] = {}
        self.v13_last_feature_vector = torch.zeros(16)
        self.v13_last_image_vector = torch.zeros(16)
        self.v13_last_prompt_vector = torch.zeros(16)
        self.v13_last_route_q = torch.zeros(16)
        self.v13_last_stage_gates: dict[str, torch.Tensor] = {}
        super().__init__(model_id, device, args)
        self.v13_router = self._make_v13_mlp(68, 1, self.v13_router_hidden, self.v13_router_depth).to(self.device)
        self.v13_stage_router = self._make_v13_mlp(
            16,
            len(self.V13_FEATURE_KEYS),
            self.v13_router_hidden,
            self.v13_router_depth,
        ).to(self.device)
        for module in list(self.v13_router.modules()) + list(self.v13_stage_router.modules()):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-4)
                nn.init.zeros_(module.bias)
        self._v13_feature_handles = []
        self._register_v13_feature_hooks()

    @staticmethod
    def _make_v13_mlp(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(max(1, depth)):
            layers.extend([nn.Linear(dim, hidden), nn.GELU(), nn.LayerNorm(hidden)])
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _load_shape_compatible(module: nn.Module, state_dict: dict[str, Any]) -> dict[str, int]:
        current = module.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in current and torch.is_tensor(value) and tuple(current[key].shape) == tuple(value.shape)
        }
        result = module.load_state_dict(compatible, strict=False)
        skipped = len(state_dict) - len(compatible)
        return {"missing": len(result.missing_keys), "unexpected": len(result.unexpected_keys) + skipped}

    def stream_v6_trainable_parameters(self) -> list[nn.Parameter]:  # type: ignore[override]
        params = super().stream_v6_trainable_parameters()
        if self.v13_router_enabled:
            params.extend([p for p in self.v13_router.parameters() if p.requires_grad])
            params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
        return params

    def stream_v6_state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        state = super().stream_v6_state_dict()
        state["v13_router"] = self.v13_router.state_dict()
        state["v13_stage_router"] = self.v13_stage_router.state_dict()
        return state

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:  # type: ignore[override]
        result = super().load_stream_v6_state_dict(payload)
        state = payload.get("stream_v6_state", payload)
        missing = result.get("missing", 0)
        unexpected = result.get("unexpected", 0)
        if "v13_router" in state:
            router_result = self._load_shape_compatible(self.v13_router, state["v13_router"])
            missing += router_result["missing"]
            unexpected += router_result["unexpected"]
        if "v13_stage_router" in state:
            stage_result = self._load_shape_compatible(self.v13_stage_router, state["v13_stage_router"])
            missing += stage_result["missing"]
            unexpected += stage_result["unexpected"]
        return {"missing": missing, "unexpected": unexpected}

    def _reset_v13_feature_stats(self) -> None:
        self.v13_feature_sums = {key: torch.zeros(4, device=self.device) for key in self.V13_FEATURE_KEYS}
        self.v13_feature_counts = {key: 0.0 for key in self.V13_FEATURE_KEYS}
        self.v13_last_feature_vector = torch.zeros(16, device=self.device)

    def _v13_pre_ffn_hook(self, module: torch.nn.Module, inputs: tuple[Any, ...], kind: str) -> None:
        if not self.v13_feature_capture_enabled or not inputs or not torch.is_tensor(inputs[0]):
            return
        x = inputs[0].detach().float()
        if x.numel() == 0:
            return
        stats = torch.stack((x.mean(), x.std(unbiased=False), x.abs().mean(), x.detach().abs().amax())).to(self.device)
        self.v13_feature_sums[kind] = self.v13_feature_sums.get(kind, torch.zeros(4, device=self.device)) + stats
        self.v13_feature_counts[kind] = float(self.v13_feature_counts.get(kind, 0.0)) + 1.0

    def _register_v13_feature_hooks(self) -> None:
        for _key, (kind, module) in self.v6_hook_specs.items():
            if kind not in self.V13_FEATURE_KEYS:
                continue
            self._v13_feature_handles.append(
                module.register_forward_pre_hook(lambda m, inp, hook_kind=kind: self._v13_pre_ffn_hook(m, inp, hook_kind))
            )

    def _finalize_v13_feature_vector(self) -> torch.Tensor:
        chunks = []
        for key in self.V13_FEATURE_KEYS:
            count = max(float(self.v13_feature_counts.get(key, 0.0)), 1.0)
            chunks.append(self.v13_feature_sums.get(key, torch.zeros(4, device=self.device)) / count)
        feat = torch.cat(chunks).float()
        feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        feat = feat / feat.abs().amax().clamp_min(1.0)
        self.v13_last_feature_vector = feat.detach()
        return feat

    def _v13_latent_embedding(self) -> torch.Tensor:
        feat = self.v13_last_feature_vector.to(self.device).float()
        if feat.numel() < 16:
            feat = torch.cat((feat, torch.zeros(16 - feat.numel(), device=self.device)))
        elif feat.numel() > 16:
            feat = feat[:16]
        return torch.nn.functional.normalize(feat, dim=0)

    def _v13_image_embedding(self) -> torch.Tensor:
        feat = self.v13_last_image_vector.to(self.device).float()
        if feat.numel() < 16:
            feat = torch.cat((feat, torch.zeros(16 - feat.numel(), device=self.device)))
        elif feat.numel() > 16:
            feat = feat[:16]
        return torch.nn.functional.normalize(feat, dim=0)

    def _v13_prompt_embedding(self) -> torch.Tensor:
        prompt = str(getattr(self, "v13_router_prompt", "")).strip().lower()
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        values = [(digest[idx] / 255.0) * 2.0 - 1.0 for idx in range(16)]
        feat = torch.tensor(values, dtype=torch.float32, device=self.device)
        self.v13_last_prompt_vector = feat.detach()
        return torch.nn.functional.normalize(feat, dim=0)

    def _compute_v13_image_vector(self, image: Image.Image) -> torch.Tensor:
        small = image.convert("RGB").resize((64, 64))
        rgb_stat = ImageStat.Stat(small)
        rgb_mean = [float(v) / 255.0 for v in rgb_stat.mean[:3]]
        rgb_std = [float(v) / 255.0 for v in rgb_stat.stddev[:3]]
        gray = small.convert("L")
        gray_stat = ImageStat.Stat(gray)
        gray_mean = float(gray_stat.mean[0]) / 255.0
        gray_std = float(gray_stat.stddev[0]) / 255.0
        extrema = gray.getextrema()
        gray_min = float(extrema[0]) / 255.0
        gray_max = float(extrema[1]) / 255.0
        hist = gray.histogram()
        total = max(float(sum(hist)), 1.0)
        dark = sum(hist[:64]) / total
        bright = sum(hist[192:]) / total
        contrast = max(0.0, gray_max - gray_min)
        edge = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]) / 255.0
        hsv = small.convert("HSV")
        hsv_stat = ImageStat.Stat(hsv)
        sat_mean = float(hsv_stat.mean[1]) / 255.0
        sat_std = float(hsv_stat.stddev[1]) / 255.0
        values = rgb_mean + rgb_std + [
            gray_mean,
            gray_std,
            dark,
            bright,
            contrast,
            edge,
            sat_mean,
            sat_std,
            1.0 - gray_mean,
            abs(gray_mean - 0.5),
        ]
        return torch.tensor(values[:16], dtype=torch.float32, device=self.device)

    def _v13_router_input(self, z: torch.Tensor) -> torch.Tensor:
        source = self.v13_router_source.lower()
        pre_ffn = self._v13_latent_embedding()
        image = self._v13_image_embedding()
        prompt = self._v13_prompt_embedding()
        if source == "prompt":
            return prompt
        if source == "prompt_image":
            return torch.nn.functional.normalize(0.65 * prompt + 0.35 * image, dim=0)
        if source == "prompt_hybrid":
            return torch.nn.functional.normalize(0.50 * prompt + 0.30 * pre_ffn + 0.20 * image, dim=0)
        if source == "image":
            return image
        if source == "hybrid":
            return torch.nn.functional.normalize(0.5 * pre_ffn + 0.5 * image, dim=0)
        return pre_ffn

    def _make_expert_coeffs(self, z: torch.Tensor, quality: float) -> dict[str, float]:  # type: ignore[override]
        z = z.to(self.device).float()
        if z.numel() < 16:
            z = torch.cat((z, torch.zeros(16 - z.numel(), device=self.device)))
        elif z.numel() > 16:
            z = z[:16]
        chunks = z.view(4, 4)
        stage_energy = chunks.abs().mean(dim=1)
        stage_energy = stage_energy / stage_energy.mean().clamp_min(1e-6)
        base = max(0.2, min(1.2, float(quality) + 0.25))
        return {
            "encoder": base * float(stage_energy[0].clamp(0.5, 1.8).item()),
            "decoder": base * float(stage_energy[1].clamp(0.5, 1.8).item()),
            "class": base * float(stage_energy[2].clamp(0.5, 1.8).item()),
            "box": base * float(stage_energy[3].clamp(0.5, 1.8).item()),
        }

    def _new_expert_item(self, z: torch.Tensor, quality: float) -> dict[str, Any]:  # type: ignore[override]
        item = super()._new_expert_item(z, quality)
        item["router_calls"] = 0.0
        item["router_last_weight"] = 0.0
        item["update_count"] = 0.0
        item["key_version"] = float(self.step)
        return item

    def _expert_pair_input(self, q: torch.Tensor, item: dict[str, Any]) -> torch.Tensor:
        q = q.to(self.device).float()
        if q.numel() < 16:
            q = torch.cat((q, torch.zeros(16 - q.numel(), device=self.device)))
        elif q.numel() > 16:
            q = q[:16]
        proto = item.get("prototype")
        if not torch.is_tensor(proto):
            proto = torch.zeros_like(q)
        proto = proto.to(self.device).float()
        if proto.numel() < 16:
            proto = torch.cat((proto, torch.zeros(16 - proto.numel(), device=self.device)))
        elif proto.numel() > 16:
            proto = proto[:16]
        q = torch.nn.functional.normalize(q, dim=0)
        proto = torch.nn.functional.normalize(proto, dim=0)
        total_router_calls = sum(float(slot.get("router_calls", slot.get("calls", 0.0))) for slot in self.global_bank)
        usage_ratio = float(item.get("router_calls", item.get("calls", 0.0))) / max(total_router_calls, 1.0)
        age = min(float(self.step - int(item.get("age", self.step))) / 500.0, 1.0)
        update_count = min(float(item.get("update_count", 0.0)) / 100.0, 1.0)
        reliability = float(item.get("reliability", 0.5))
        meta = torch.tensor([reliability, usage_ratio, age, update_count], dtype=torch.float32, device=self.device)
        return torch.cat((q, proto, q - proto, q * proto, meta), dim=0)

    def _apply_expert_feedback(self, q: torch.Tensor, alpha: torch.Tensor, quality: float) -> None:
        if not self.global_bank or alpha.numel() == 0:
            return
        q = torch.nn.functional.normalize(q.to(self.device).float(), dim=0).detach()
        n = min(len(self.global_bank), int(alpha.numel()))
        weights = alpha[:n].detach().to(self.device).float()
        weights = weights / weights.sum().clamp_min(1e-6)
        for item, weight in zip(self.global_bank[:n], weights):
            w = float(weight.item())
            if w <= 1e-8:
                continue
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(self.device).float()
                if proto.numel() == q.numel():
                    item["prototype"] = torch.nn.functional.normalize((1.0 - 0.05 * w) * proto + 0.05 * w * q, dim=0)
            item["router_calls"] = float(item.get("router_calls", 0.0)) + w
            item["router_last_weight"] = w
            item["update_count"] = float(item.get("update_count", 0.0)) + w
            item["reliability"] = (1.0 - 0.05 * w) * float(item.get("reliability", quality)) + 0.05 * w * float(quality)
            item["key_version"] = float(self.step)

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:  # type: ignore[override]
        alpha, created, replaced, diag = super()._route_scene_aware(z, quality)
        self.v13_last_stage_gates = {key: torch.ones((), device=self.device) for key in self.V13_FEATURE_KEYS}
        if not self.v13_router_enabled or alpha.numel() == 0 or not self.global_bank:
            diag.update({"stream_v13_pre_ffn_feedback_router": 0.0, "v13_router_blend": 0.0})
            return alpha, created, replaced, diag

        q = self._v13_router_input(z)
        self.v13_last_route_q = q.detach()
        n = min(len(self.global_bank), int(alpha.numel()), self.v4_total_max_experts)
        learned_logits = torch.stack([self.v13_router(self._expert_pair_input(q, item)).squeeze() for item in self.global_bank[:n]])
        learned_alpha = torch.softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
        base_alpha = alpha[:n].to(self.device).float()
        base_alpha = base_alpha / base_alpha.sum().clamp_min(1e-6)
        blend = max(0.0, min(1.0, self.v13_router_blend))
        mixed = (1.0 - blend) * base_alpha + blend * learned_alpha
        mixed = mixed / mixed.sum().clamp_min(1e-6)
        if alpha.numel() > n:
            alpha = torch.cat((mixed, alpha[n:].to(self.device).float()))
            alpha = alpha / alpha.sum().clamp_min(1e-6)
        else:
            alpha = mixed
        if self.v4_router_topk > 0 and alpha.numel() > self.v4_router_topk:
            top_values, top_indices = torch.topk(alpha, self.v4_router_topk)
            masked = torch.zeros_like(alpha)
            masked[top_indices] = top_values
            alpha = masked / masked.sum().clamp_min(1e-6)

        self._apply_expert_feedback(q, alpha, quality)
        stage_raw = self.v13_stage_router(q)
        for key, raw in zip(self.V13_FEATURE_KEYS, stage_raw):
            self.v13_last_stage_gates[key] = (1.0 + self.v13_stage_gate_strength * torch.tanh(raw)).clamp(0.6, 1.4)
        entropy = float(-(alpha * alpha.clamp_min(1e-8).log()).sum().detach().cpu())
        effective = float(1.0 / alpha.square().sum().clamp_min(1e-6).detach().cpu())
        diag.update(
            {
                "stream_v13_pre_ffn_feedback_router": 1.0,
                "v13_router_source_image": 1.0 if self.v13_router_source.lower() == "image" else 0.0,
                "v13_router_source_hybrid": 1.0 if self.v13_router_source.lower() == "hybrid" else 0.0,
                "v13_router_source_prompt": 1.0 if "prompt" in self.v13_router_source.lower() else 0.0,
                "v13_router_depth": float(self.v13_router_depth),
                "v13_router_blend": blend,
                "v13_router_entropy": entropy,
                "v13_router_effective_experts": effective,
                "v13_router_pairwise_matching": 1.0,
                "v13_expert_feedback_enabled": 1.0,
                "v13_router_call_total": float(sum(float(item.get("router_calls", 0.0)) for item in self.global_bank)),
                "v13_encoder_gate": float(self.v13_last_stage_gates["encoder"].detach().cpu()),
                "v13_decoder_gate": float(self.v13_last_stage_gates["decoder"].detach().cpu()),
                "v13_class_gate": float(self.v13_last_stage_gates["class"].detach().cpu()),
                "v13_box_gate": float(self.v13_last_stage_gates["box"].detach().cpu()),
                "fused_router_conf": float(alpha.max().detach().cpu()),
                "router_entropy": entropy,
                "router_effective_experts": effective,
            }
        )
        self.v4_last_router_strength = float(alpha.max().detach().cpu())
        return alpha, created, replaced, diag

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, float]:
        if not self.global_bank or alpha.numel() == 0:
            return {"encoder": 0.0, "decoder": 0.0, "class": 0.0, "box": 0.0}
        n = min(len(self.global_bank), int(alpha.numel()))
        weights = alpha[:n].to(self.device).float()
        weights = weights / weights.sum().clamp_min(1e-6)
        out: dict[str, torch.Tensor] = {
            "encoder": torch.zeros((), dtype=torch.float32, device=self.device),
            "decoder": torch.zeros((), dtype=torch.float32, device=self.device),
            "class": torch.zeros((), dtype=torch.float32, device=self.device),
            "box": torch.zeros((), dtype=torch.float32, device=self.device),
        }
        for weight, item in zip(weights, self.global_bank[:n]):
            coeffs = item.get("coeffs") or {}
            for key in out:
                out[key] = out[key] + weight * float(coeffs.get(key, 0.0))
        for key in out:
            gate = self.v13_last_stage_gates.get(key)
            if torch.is_tensor(gate):
                out[key] = out[key] * gate.to(self.device)
        return out  # type: ignore[return-value]

    def _adapt_pre_postprocess(
        self,
        outputs: Any,
        width: int,
        height: int,
        threshold: float,
        base_pred_override: dict[str, torch.Tensor] | None = None,
        route_override: tuple[torch.Tensor, int, int] | tuple[torch.Tensor, int, int, dict[str, float]] | None = None,
    ) -> dict[str, torch.Tensor]:
        base_pred = base_pred_override if base_pred_override is not None else self._postprocess_and_map(outputs, width, height, threshold)
        if route_override is None:
            z = self._v13_latent_embedding()
            route_override = self._route_scene_aware(z, 0.5)
        if len(route_override) == 4:
            alpha, created, replaced, scene_diag = route_override  # type: ignore[misc]
        else:
            alpha, created, replaced = route_override  # type: ignore[misc]
            scene_diag = {}
        if base_pred["scores"].numel() == 0:
            pred = self._empty_with_diag(created, replaced)
            pred["diagnostics"] = {**pred.get("diagnostics", {}), **scene_diag, "scene_quality": 0.5}
            return pred

        quality = self._prediction_quality(base_pred["scores"])
        router_conf = float(scene_diag.get("fused_router_conf", 0.0))
        if router_conf <= 0:
            router_conf = float(alpha.max().item()) if alpha.numel() else 0.0
        base_count = int(base_pred["scores"].numel())
        sparse_value = max(0.0, 1.0 - base_count / max(self.sparse_count, 1.0))

        logits_base = outputs.logits.detach()
        boxes_base = outputs.pred_boxes.detach()
        logits = logits_base.clone()
        pred_boxes = boxes_base.clone()
        mapped_idx = torch.tensor(MAPPED_COCO_CLASSES, dtype=torch.long, device=logits.device)
        mapped_probs = torch.sigmoid(logits[:, :, mapped_idx])
        class_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        class_mask[mapped_idx] = True

        difficulty = float(router_conf)
        count_gate_scale, count_gate_bucket = self._v142_count_gate(base_count)
        difficulty *= count_gate_scale
        quality_gate, box_quality_gate, threshold_quality_gate = self._v183_quality_gate(quality)
        difficulty *= quality_gate
        score_mul = float(getattr(self, "v20_runtime_score_mul", 1.0))
        bias_mul = float(getattr(self, "v20_runtime_bias_mul", 1.0))
        scene_box_mul = float(getattr(self, "v20_runtime_scene_box_mul", 1.0))
        small_box_mul = float(getattr(self, "v20_runtime_small_box_mul", 1.0))
        medium_box_mul = float(getattr(self, "v20_runtime_medium_box_mul", 1.0))
        threshold_relax_mul = float(getattr(self, "v20_runtime_threshold_relax_mul", 1.0))
        scene_score_strength = self.v4_scene_score_strength * score_mul
        query_score_gate = self._v346_query_score_gate(mapped_probs)
        logits[:, :, ~class_mask] -= (self.unmapped_class_suppression + 0.5 * scene_score_strength) * difficulty
        logits[:, :, mapped_idx] += query_score_gate * (self.mapped_class_bias * bias_mul + 0.5 * scene_score_strength) * difficulty
        centered = mapped_probs - mapped_probs.mean(dim=-1, keepdim=True)

        query_area = (boxes_base[:, :, 2].clamp_min(0.0) * boxes_base[:, :, 3].clamp_min(0.0)) * float(width * height)
        small_factor = (query_area < 32.0 * 32.0).float()
        medium_factor = ((query_area >= 32.0 * 32.0) & (query_area < 96.0 * 96.0)).float()
        v349_score_mul = 1.0 + self.v349_small_score_gain * small_factor + self.v349_medium_score_gain * medium_factor
        logits[:, :, mapped_idx] += (
            query_score_gate
            * v349_score_mul.unsqueeze(-1)
            * (self.score_strength * score_mul + scene_score_strength)
            * difficulty
            * centered
        )
        scale_gain = self.v4_scene_box_strength * scene_box_mul * box_quality_gate * difficulty * (
            self.v4_small_box_gain * small_box_mul * small_factor
            + self.v405_medium_box_gain * medium_box_mul * medium_factor
        )
        pred_boxes[:, :, 2:] = (pred_boxes[:, :, 2:] * (1.0 + scale_gain.unsqueeze(-1)).clamp(0.96, 1.05)).clamp(1e-4, 1.0)
        pred_boxes, source_box_diag = self._v355_source_box_stabilize(
            pred_boxes,
            boxes_base,
            small_factor,
            medium_factor,
        )

        threshold_scale = max(
            0.72,
            self.threshold_scale * (1.0 - self.v4_scene_threshold_relax * threshold_relax_mul * threshold_quality_gate * difficulty),
        )
        v6_floor = float(getattr(self, "v6_min_threshold_floor", 0.0))
        if v6_floor > 0.0:
            threshold_scale = max(threshold_scale, v6_floor)
        adapted_outputs = SimpleNamespace(logits=logits, pred_boxes=pred_boxes)
        pred = self._postprocess_and_map(adapted_outputs, width, height, threshold * threshold_scale)
        pred, recall_diag = self._recall_promote_predictions(adapted_outputs, pred, width, height, threshold, threshold_scale)
        pred, source_primary_diag = self._source_primary_merge(pred, base_pred)
        pred, anchor_diag = self._source_anchor_merge(pred, base_pred)
        pred, count_guard_diag = self._count_guard_prune(pred, base_pred)
        pred["diagnostics"] = {
            "active_experts": float(self._total_active_experts()),
            "created_experts": float(created),
            "replaced_experts": float(replaced),
            "router_max_weight": router_conf,
            "base_count": float(base_count),
            "adapted_count": float(pred["scores"].numel()),
            "mean_score_diff": float((torch.sigmoid(logits[:, :, mapped_idx]) - mapped_probs).abs().mean().detach().cpu()),
            "max_box_diff": float((pred_boxes - boxes_base).abs().max().detach().cpu()),
            "sparse_factor": float(sparse_value),
            "scene_quality": quality,
            "count_gate_enabled": float(self.v142_count_gate_enabled),
            "count_gate_scale": float(count_gate_scale),
            "count_gate_bucket": float(count_gate_bucket),
            "v183_quality_gate_enabled": 1.0 if self.v183_quality_gate_enabled else 0.0,
            "v183_quality_gate": float(quality_gate),
            "v183_box_quality_gate": float(box_quality_gate),
            "v183_threshold_quality_gate": float(threshold_quality_gate),
            "v346_query_score_gate_enabled": 1.0 if self.v346_query_score_gate_enabled else 0.0,
            "v346_query_score_gate_mean": float(query_score_gate.mean().detach().cpu()),
            "v349_score_mul_mean": float(v349_score_mul.mean().detach().cpu()),
            "v349_small_query_ratio": float(small_factor.mean().detach().cpu()),
            "threshold_scale": float(threshold_scale),
            **source_box_diag,
            **recall_diag,
            "density_gate_enabled": float(getattr(self, "v20_density_gate_enabled", False)),
            "density_gate_norm": float(getattr(self, "v20_runtime_density_norm", 0.0)),
            "density_gate_quality": float(getattr(self, "v20_runtime_density_quality", 0.0)),
            "density_gate_bucket": float(getattr(self, "v20_runtime_density_bucket", 0.0)),
            "density_score_mul": score_mul,
            "density_bias_mul": bias_mul,
            "density_scene_box_mul": scene_box_mul,
            "density_small_box_mul": small_box_mul,
            "density_medium_box_mul": medium_box_mul,
            "density_threshold_relax_mul": threshold_relax_mul,
            **source_primary_diag,
            **anchor_diag,
            **count_guard_diag,
            **scene_diag,
        }
        return pred

    def prepare_stream_v6_route(
        self,
        image: Image.Image,
        threshold: float,
        update_bank: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float], Any]:
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        self.v13_last_image_vector = self._compute_v13_image_vector(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        self._reset_v13_feature_stats()
        self.v13_feature_capture_enabled = True
        with torch.no_grad():
            base_outputs = self.model(**inputs)
        self.v13_feature_capture_enabled = False
        self._finalize_v13_feature_vector()
        with torch.no_grad():
            base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
            self._set_v20_v6_runtime(base_pred["scores"])
        z = self._v13_latent_embedding()
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality) if update_bank else (self.v6_router_alpha, 0, 0, {})
        self.v6_router_alpha = route_override[0]
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = 1.0
        return inputs, {"width": width, "height": height, "base_pred": base_pred}, preprocess_diag, route_override

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:  # type: ignore[override]
        self.step += 1
        self._reset_v5_diag()
        self._reset_v6_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        self.v13_last_image_vector = self._compute_v13_image_vector(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        self._reset_v13_feature_stats()
        self.v13_feature_capture_enabled = True
        base_outputs = self.model(**inputs)
        self.v13_feature_capture_enabled = False
        self._finalize_v13_feature_vector()

        base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
        self._set_v20_v6_runtime(base_pred["scores"])
        z = self._v13_latent_embedding()
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        self.v6_router_alpha = route_override[0].detach()
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = 1.0

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v6_hooks_enabled = False

        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            self.v6_hooks_enabled = True
            outputs = self.model(pixel_values=inputs["pixel_values"], pixel_mask=inputs.get("pixel_mask"), encoder_outputs=encoder_outputs)
            self.v6_hooks_enabled = False
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        post_feedback_diag = {}
        if hasattr(self, "_apply_post_adapt_stage_feedback"):
            post_feedback_diag = self._apply_post_adapt_stage_feedback(base_pred, pred)  # type: ignore[attr-defined]
        online_router_diag = {}
        if hasattr(self, "_v270_online_router_update"):
            online_router_diag = self._v270_online_router_update(base_pred, pred, post_feedback_diag)  # type: ignore[attr-defined]
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            **self.v5_diag,
            **self.v6_diag,
            **post_feedback_diag,
            **online_router_diag,
            "stream_v6_eftp_mlp_weight_delta": 1.0,
            "stream_v13_pre_ffn_feedback_router": 1.0,
            "v20_runtime_trainable_delta_scale": self.v20_runtime_trainable_delta_scale,
            "v20_runtime_box_weight_scale": self.v20_runtime_box_weight_scale,
        }
        return pred


class HFRTDetrV2StreamV14(HFRTDetrV2StreamV13):
    """stream_v14: stage-specific expert routers.

    stream_v13 uses one global expert distribution for encoder, decoder, class
    head, and box head, then applies stage gates. stream_v14 keeps the same
    black-box expert bank and expert feedback, but learns separate expert
    distributions for each FFN stage.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        hidden = int(getattr(args, "stream_v14_router_hidden", self.v13_router_hidden))
        depth = max(1, int(getattr(args, "stream_v14_router_depth", self.v13_router_depth)))
        self.v21_train_router_with_grad = bool(getattr(args, "stream_v21_train_router_with_grad", False))
        self.v13_router_lr_multiplier = float(getattr(args, "stream_v13_router_lr_multiplier", 1.0))
        self.v14_router_blend = float(getattr(args, "stream_v14_router_blend", self.v13_router_blend))
        self.v14_stage_expert_routers = nn.ModuleDict(
            {
                key: self._make_v13_mlp(68, 1, hidden, depth).to(self.device)
                for key in self.V13_FEATURE_KEYS
            }
        )
        self.v14_router_depth = depth
        for module in self.v14_stage_expert_routers.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-4)
                nn.init.zeros_(module.bias)
        self.v14_stage_router_alpha: dict[str, torch.Tensor] = {
            key: torch.zeros(0, device=self.device) for key in self.V13_FEATURE_KEYS
        }
        if self.v21_train_router_with_grad and self.v6_warmup_optimizer is not None:
            local_params = [p for p in self.v6_trainable_deltas.parameters() if p.requires_grad]
            router_params = [
                p
                for module in (self.v14_stage_expert_routers, self.v13_stage_router)
                for p in module.parameters()
                if p.requires_grad
            ]
            param_groups: list[dict[str, Any]] = []
            if local_params:
                param_groups.append({"params": local_params})
            if router_params:
                param_groups.append(
                    {
                        "params": router_params,
                        "lr": self.v6_warmup_lr * max(0.0, self.v13_router_lr_multiplier),
                    }
                )
            if param_groups:
                self.v6_warmup_optimizer = torch.optim.AdamW(
                    param_groups,
                    lr=self.v6_warmup_lr,
                    weight_decay=self.v6_warmup_weight_decay,
                )

    def stream_v6_trainable_parameters(self) -> list[nn.Parameter]:  # type: ignore[override]
        params = HFRTDetrV2StreamV12.stream_v6_trainable_parameters(self)
        params.extend([p for p in self.v14_stage_expert_routers.parameters() if p.requires_grad])
        params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
        return params

    def stream_v6_state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        state = HFRTDetrV2StreamV12.stream_v6_state_dict(self)
        state["v14_stage_expert_routers"] = self.v14_stage_expert_routers.state_dict()
        state["v13_stage_router"] = self.v13_stage_router.state_dict()
        return state

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:  # type: ignore[override]
        result = HFRTDetrV2StreamV12.load_stream_v6_state_dict(self, payload)
        state = payload.get("stream_v6_state", payload)
        missing = result.get("missing", 0)
        unexpected = result.get("unexpected", 0)
        if "v14_stage_expert_routers" in state:
            router_result = self._load_shape_compatible(self.v14_stage_expert_routers, state["v14_stage_expert_routers"])
            missing += router_result["missing"]
            unexpected += router_result["unexpected"]
        if "v13_stage_router" in state:
            stage_result = self._load_shape_compatible(self.v13_stage_router, state["v13_stage_router"])
            missing += stage_result["missing"]
            unexpected += stage_result["unexpected"]
        return {"missing": missing, "unexpected": unexpected}

    def _stage_router_alpha(self, key: str, q: torch.Tensor, base_alpha: torch.Tensor, n: int) -> torch.Tensor:
        learned_logits = torch.stack(
            [
                self.v14_stage_expert_routers[key](self._expert_pair_input(q, item)).squeeze()
                for item in self.global_bank[:n]
            ]
        )
        learned_alpha = torch.softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
        base = base_alpha[:n].to(self.device).float()
        base = base / base.sum().clamp_min(1e-6)
        blend = max(0.0, min(1.0, self.v14_router_blend))
        alpha = (1.0 - blend) * base + blend * learned_alpha
        alpha = alpha / alpha.sum().clamp_min(1e-6)
        if self.v4_router_topk > 0 and alpha.numel() > self.v4_router_topk:
            top_values, top_indices = torch.topk(alpha, self.v4_router_topk)
            masked = torch.zeros_like(alpha)
            masked[top_indices] = top_values
            alpha = masked / masked.sum().clamp_min(1e-6)
        return alpha

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:  # type: ignore[override]
        q = self._v13_router_input(z)
        bank_z = q if self.v25_route_bank_with_pre_ffn else z
        base_alpha, created, replaced, diag = HFRTDetrV2StreamV12._route_scene_aware(self, bank_z, quality)
        self.v13_last_stage_gates = {key: torch.ones((), device=self.device) for key in self.V13_FEATURE_KEYS}
        self.v14_stage_router_anchor_alpha = {}
        if base_alpha.numel() == 0 or not self.global_bank:
            diag.update({"stream_v14_stage_specific_router": 0.0})
            return base_alpha, created, replaced, diag

        self.v13_last_route_q = q.detach()
        n = min(len(self.global_bank), int(base_alpha.numel()), self.v4_total_max_experts)
        base_anchor = base_alpha[:n].to(self.device).float()
        base_anchor = base_anchor / base_anchor.sum().clamp_min(1e-6)
        if self.v4_router_topk > 0 and base_anchor.numel() > self.v4_router_topk:
            top_values, top_indices = torch.topk(base_anchor, self.v4_router_topk)
            masked = torch.zeros_like(base_anchor)
            masked[top_indices] = top_values
            base_anchor = masked / masked.sum().clamp_min(1e-6)
        self.v14_stage_router_anchor_alpha = {key: base_anchor.detach() for key in self.V13_FEATURE_KEYS}
        stage_alphas = {key: self._stage_router_alpha(key, q, base_alpha, n) for key in self.V13_FEATURE_KEYS}
        self.v14_stage_router_alpha = stage_alphas
        alpha_stack = torch.stack([stage_alphas[key] for key in self.V13_FEATURE_KEYS])
        alpha_mean = alpha_stack.mean(dim=0)
        alpha_mean = alpha_mean / alpha_mean.sum().clamp_min(1e-6)

        self._apply_expert_feedback(q, alpha_mean, quality)
        stage_raw = self.v13_stage_router(q)
        for key, raw in zip(self.V13_FEATURE_KEYS, stage_raw):
            self.v13_last_stage_gates[key] = (1.0 + self.v13_stage_gate_strength * torch.tanh(raw)).clamp(0.6, 1.4)

        def _entropy(alpha: torch.Tensor) -> float:
            return float(-(alpha * alpha.clamp_min(1e-8).log()).sum().detach().cpu())

        diag.update(
            {
                "stream_v14_stage_specific_router": 1.0,
                "v25_route_bank_with_pre_ffn": 1.0 if self.v25_route_bank_with_pre_ffn else 0.0,
                "v14_router_blend": float(max(0.0, min(1.0, self.v14_router_blend))),
                "v14_router_depth": float(self.v14_router_depth),
                "v14_alpha_encoder_entropy": _entropy(stage_alphas["encoder"]),
                "v14_alpha_decoder_entropy": _entropy(stage_alphas["decoder"]),
                "v14_alpha_class_entropy": _entropy(stage_alphas["class"]),
                "v14_alpha_box_entropy": _entropy(stage_alphas["box"]),
                "v14_alpha_encoder_max": float(stage_alphas["encoder"].max().detach().cpu()),
                "v14_alpha_decoder_max": float(stage_alphas["decoder"].max().detach().cpu()),
                "v14_alpha_class_max": float(stage_alphas["class"].max().detach().cpu()),
                "v14_alpha_box_max": float(stage_alphas["box"].max().detach().cpu()),
                "v14_stage_alpha_l1_gap": float(
                    (
                        (stage_alphas["encoder"] - stage_alphas["decoder"]).abs().mean()
                        + (stage_alphas["class"] - stage_alphas["box"]).abs().mean()
                    ).detach().cpu()
                ),
                "v13_expert_feedback_enabled": 1.0,
                "v13_router_call_total": float(sum(float(item.get("router_calls", 0.0)) for item in self.global_bank)),
                "v13_encoder_gate": float(self.v13_last_stage_gates["encoder"].detach().cpu()),
                "v13_decoder_gate": float(self.v13_last_stage_gates["decoder"].detach().cpu()),
                "v13_class_gate": float(self.v13_last_stage_gates["class"].detach().cpu()),
                "v13_box_gate": float(self.v13_last_stage_gates["box"].detach().cpu()),
                "fused_router_conf": float(alpha_mean.max().detach().cpu()),
                "router_entropy": _entropy(alpha_mean),
                "router_effective_experts": float(1.0 / alpha_mean.square().sum().clamp_min(1e-6).detach().cpu()),
            }
        )
        self.v4_last_router_strength = float(alpha_mean.max().detach().cpu())
        return alpha_mean, created, replaced, diag

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        if not self.global_bank:
            return {key: torch.zeros((), dtype=torch.float32, device=self.device) for key in self.V13_FEATURE_KEYS}
        out: dict[str, torch.Tensor] = {}
        for key in self.V13_FEATURE_KEYS:
            stage_alpha = self.v14_stage_router_alpha.get(key)
            if not torch.is_tensor(stage_alpha) or stage_alpha.numel() == 0:
                stage_alpha = alpha
            if stage_alpha.numel() == 0:
                out[key] = torch.zeros((), dtype=torch.float32, device=self.device)
                continue
            n = min(len(self.global_bank), int(stage_alpha.numel()))
            weights = stage_alpha[:n].to(self.device).float()
            weights = weights / weights.sum().clamp_min(1e-6)
            value = torch.zeros((), dtype=torch.float32, device=self.device)
            for weight, item in zip(weights, self.global_bank[:n]):
                coeffs = item.get("coeffs") or {}
                value = value + weight * float(coeffs.get(key, 0.0))
            gate = self.v13_last_stage_gates.get(key)
            if torch.is_tensor(gate):
                value = value * gate.to(self.device)
            out[key] = value
        return out


class HFRTDetrV2StreamV15(HFRTDetrV2StreamV14):
    """stream_v15: module-specific expert banks plus module-specific routers.

    Encoder, decoder, class head, and box head each keep their own latent
    expert bank. Experts are still black-box slots, not fixed rain/fog/night
    experts. Replacement and usage feedback are computed inside each module
    bank so a box-useful expert is not evicted due to class-head usage.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.v15_stage_max_experts = {
            "encoder": int(getattr(args, "stream_v15_encoder_max_experts", 2)),
            "decoder": int(getattr(args, "stream_v15_decoder_max_experts", 2)),
            "class": int(getattr(args, "stream_v15_class_max_experts", 2)),
            "box": int(getattr(args, "stream_v15_box_max_experts", 2)),
        }
        self.v15_stage_min_experts = int(getattr(args, "stream_v15_stage_min_experts", 2))
        self.v15_conf_mode = str(getattr(args, "stream_v15_conf_mode", "mean_alpha_max"))
        self.v15_conf_gain = float(getattr(args, "stream_v15_conf_gain", 1.0))
        self.v15_conf_floor = float(getattr(args, "stream_v15_conf_floor", 0.0))
        self.v15_conf_cap = float(getattr(args, "stream_v15_conf_cap", 1.0))
        self.v23_feedback_prior_enabled = bool(getattr(args, "stream_v23_feedback_prior_enabled", False))
        self.v23_prior_similarity_weight = float(getattr(args, "stream_v23_prior_similarity_weight", 1.0))
        self.v23_prior_reliability_weight = float(getattr(args, "stream_v23_prior_reliability_weight", 0.6))
        self.v23_prior_last_weight = float(getattr(args, "stream_v23_prior_last_weight", 0.25))
        self.v23_prior_usage_penalty = float(getattr(args, "stream_v23_prior_usage_penalty", 0.05))
        self.v23_prior_age_weight = float(getattr(args, "stream_v23_prior_age_weight", 0.04))
        self.v23_prior_temperature = float(getattr(args, "stream_v23_prior_temperature", 0.20))
        self.v23_prototype_jitter = float(getattr(args, "stream_v23_prototype_jitter", 0.0))
        self.v63_quality_feedback_enabled = bool(getattr(args, "stream_v63_quality_feedback_enabled", False))
        self.v63_quality_score_weight = float(getattr(args, "stream_v63_quality_score_weight", 0.45))
        self.v63_quality_count_weight = float(getattr(args, "stream_v63_quality_count_weight", 0.25))
        self.v63_quality_gain_weight = float(getattr(args, "stream_v63_quality_gain_weight", 0.20))
        self.v63_quality_floor = float(getattr(args, "stream_v63_quality_floor", 0.20))
        self.v63_quality_cap = float(getattr(args, "stream_v63_quality_cap", 0.90))
        self.v63_post_feedback_momentum = float(getattr(args, "stream_v63_post_feedback_momentum", 0.08))
        self.v48_prefill_enabled = bool(getattr(args, "stream_v48_prefill_enabled", False))
        self.v48_prefill_steps = int(getattr(args, "stream_v48_prefill_steps", 0))
        self.v48_prefill_interval = max(1, int(getattr(args, "stream_v48_prefill_interval", 1)))
        self.v48_prefill_quality_floor = float(getattr(args, "stream_v48_prefill_quality_floor", 0.0))
        self.v48_creation_tau = float(getattr(args, "stream_v48_creation_tau", 0.0))
        self.v48_low_usage_replace_enabled = bool(getattr(args, "stream_v48_low_usage_replace_enabled", False))
        self.v48_low_usage_replace_after = int(getattr(args, "stream_v48_low_usage_replace_after", 0))
        self.v48_low_usage_ratio = float(getattr(args, "stream_v48_low_usage_ratio", 0.02))
        self.v74_low_usage_replace_max = int(getattr(args, "stream_v74_low_usage_replace_max", 0))
        self.v67_online_expand_enabled = bool(getattr(args, "stream_v67_online_expand_enabled", False))
        self.v67_online_expand_until = int(getattr(args, "stream_v67_online_expand_until", 0))
        self.v67_online_expand_interval = max(1, int(getattr(args, "stream_v67_online_expand_interval", 30)))
        self.v67_online_expand_quality_floor = float(getattr(args, "stream_v67_online_expand_quality_floor", 0.20))
        self.v67_online_expand_created = 0
        self.v48_prefill_created = 0
        self.v48_low_usage_replaced = 0
        self.v99_candidate_pool_enabled = bool(getattr(args, "stream_v99_candidate_pool_enabled", False))
        self.v99_candidate_min_hits = max(1, int(getattr(args, "stream_v99_candidate_min_hits", 2)))
        self.v99_candidate_match_tau = float(getattr(args, "stream_v99_candidate_match_tau", 0.92))
        self.v99_candidate_activation_quality = float(getattr(args, "stream_v99_candidate_activation_quality", 0.38))
        self.v99_candidate_quality_momentum = float(getattr(args, "stream_v99_candidate_quality_momentum", 0.35))
        self.v99_max_activations = int(getattr(args, "stream_v99_max_activations", 4))
        self.v99_replace_quality_gap = float(getattr(args, "stream_v99_replace_quality_gap", 0.08))
        self.v99_prior_similarity_reliability_weight = float(getattr(args, "stream_v99_prior_similarity_reliability_weight", 0.0))
        self.v288_candidate_force_replace_enabled = bool(getattr(args, "stream_v288_candidate_force_replace_enabled", False))
        self.v288_candidate_force_quality_gap = float(getattr(args, "stream_v288_candidate_force_quality_gap", 0.02))
        self.v288_candidate_force_max_replacements = int(getattr(args, "stream_v288_candidate_force_max_replacements", 0))
        self.v116_quality_write_gate_enabled = bool(getattr(args, "stream_v116_quality_write_gate_enabled", False))
        self.v116_write_min_quality = float(getattr(args, "stream_v116_write_min_quality", self.v4_min_quality))
        self.v116_write_skipped_quality = 0
        self.v116_write_skipped_empty_bank = 0
        self.v227_protect_warmup_experts = bool(getattr(args, "stream_v227_protect_warmup_experts", False))
        self.v227_warmup_replace_quality_gap = float(getattr(args, "stream_v227_warmup_replace_quality_gap", 0.12))
        self.v227_warmup_phase = False
        self.v227_warmup_experts_created = 0
        self.v227_checkpoint_experts_loaded = 0
        self.v227_warmup_replace_blocked = 0
        self.v281_warmup_extra_cap = max(0, int(getattr(args, "stream_v281_warmup_extra_cap", 0)))
        self.v281_warmup_extra_skipped = 0
        self.v232_copy_nearest_coeffs_enabled = bool(getattr(args, "stream_v232_copy_nearest_coeffs", False))
        self.v232_new_coeff_blend = float(getattr(args, "stream_v232_new_coeff_blend", 0.20))
        self.v232_coeff_copies = 0
        self.v233_online_candidates_only = bool(getattr(args, "stream_v233_online_candidates_only", False))
        self.v233_warmup_candidate_suppressed = 0
        self.v236_candidate_pool_online_only = bool(getattr(args, "stream_v236_candidate_pool_online_only", False))
        self.v236_warmup_direct_inserted = 0
        self.v237_periodic_online_candidate_enabled = bool(getattr(args, "stream_v237_periodic_online_candidate_enabled", False))
        self.v237_periodic_candidate_interval = max(1, int(getattr(args, "stream_v237_periodic_candidate_interval", 20)))
        self.v237_periodic_candidate_until = int(getattr(args, "stream_v237_periodic_candidate_until", 0))
        self.v237_periodic_candidate_quality_floor = float(getattr(args, "stream_v237_periodic_candidate_quality_floor", 0.30))
        self.v237_periodic_candidate_calls = 0
        self.v254_quality_router_topk_enabled = bool(getattr(args, "stream_v254_quality_router_topk_enabled", False))
        self.v254_quality_router_topk_thr = float(getattr(args, "stream_v254_quality_router_topk_thr", 0.345))
        self.v254_quality_router_topk = int(getattr(args, "stream_v254_quality_router_topk", 3))
        self.v254_dynamic_topk_sum = 0.0
        self.v254_dynamic_topk_count = 0
        self.v270_online_router_train_enabled = bool(getattr(args, "stream_v270_online_router_train_enabled", False))
        self.v270_online_router_lr = float(getattr(args, "stream_v270_online_router_lr", 1e-6))
        self.v270_online_router_weight_decay = float(getattr(args, "stream_v270_online_router_weight_decay", 0.0))
        self.v270_online_router_update_every = max(1, int(getattr(args, "stream_v270_online_router_update_every", 5)))
        self.v270_online_router_grad_clip = float(getattr(args, "stream_v270_online_router_grad_clip", 0.25))
        self.v270_online_router_target_temperature = float(getattr(args, "stream_v270_online_router_target_temperature", 0.20))
        self.v270_online_router_entropy_weight = float(getattr(args, "stream_v270_online_router_entropy_weight", 0.01))
        self.v270_online_router_target_entropy = float(getattr(args, "stream_v270_online_router_target_entropy", 1.05))
        self.v270_online_router_min_quality = float(getattr(args, "stream_v270_online_router_min_quality", 0.20))
        self.v270_online_router_reward_weight = float(getattr(args, "stream_v270_online_router_reward_weight", 0.15))
        self.v270_online_router_policy_weight = float(getattr(args, "stream_v270_online_router_policy_weight", 0.0))
        self.v270_online_router_reward_scale = float(getattr(args, "stream_v270_online_router_reward_scale", 80.0))
        self.v270_online_router_optimizer: torch.optim.Optimizer | None = None
        self.v270_online_router_steps = 0
        self.v270_online_router_skipped = 0
        # Paper protocol: inference must see the bank state from t-1. The
        # candidate write is committed only after the prediction is formed.
        self.paper_test_then_update = bool(getattr(args, "paper_test_then_update", False))
        self._paper_route_read_only = False
        self._paper_pending_bank_update: tuple[dict[str, torch.Tensor], float] | None = None
        self.v440_router_guard_enabled = bool(getattr(args, "stream_v440_router_guard_enabled", False))
        self.v440_router_uniform_fallback = float(getattr(args, "stream_v440_router_uniform_fallback", 0.65))
        self.v440_router_trust_floor = float(getattr(args, "stream_v440_router_trust_floor", 0.30))
        self.v440_router_trust_cap = float(getattr(args, "stream_v440_router_trust_cap", 0.58))
        self.v440_router_confident_topk = max(0, int(getattr(args, "stream_v440_router_confident_topk", 3)))
        self.v440_router_uncertain_topk = max(0, int(getattr(args, "stream_v440_router_uncertain_topk", 5)))
        self.v440_router_guard_trust_sum = 0.0
        self.v440_router_guard_topk_sum = 0.0
        self.v440_router_guard_count = 0
        self.v441_uniform_static_alpha_enabled = bool(getattr(args, "stream_v441_uniform_static_alpha_enabled", False))
        self.v441_freeze_stage_bank_enabled = bool(getattr(args, "stream_v441_freeze_stage_bank_enabled", False))
        self.v441_feedback_credit_enabled = bool(getattr(args, "stream_v441_feedback_credit_enabled", False))
        self.v441_credit_momentum = float(getattr(args, "stream_v441_credit_momentum", 0.12))
        self.v441_credit_reward_scale = float(getattr(args, "stream_v441_credit_reward_scale", 20.0))
        self.v441_credit_clip = float(getattr(args, "stream_v441_credit_clip", 1.0))
        self.v441_prior_credit_weight = float(getattr(args, "stream_v441_prior_credit_weight", 0.0))
        self.v441_target_similarity_weight = float(getattr(args, "stream_v441_target_similarity_weight", 1.0))
        self.v441_target_reliability_weight = float(getattr(args, "stream_v441_target_reliability_weight", 0.85))
        self.v441_target_last_weight = float(getattr(args, "stream_v441_target_last_weight", 0.35))
        self.v441_target_usage_penalty = float(getattr(args, "stream_v441_target_usage_penalty", 0.08))
        self.v441_target_age_penalty = float(getattr(args, "stream_v441_target_age_penalty", 0.04))
        self.v441_target_credit_weight = float(getattr(args, "stream_v441_target_credit_weight", 0.0))
        self.v441_credit_update_count = 0
        self.v441_credit_reward_sum = 0.0
        self.v442_teacher_consistency_feedback_enabled = bool(
            getattr(args, "stream_v442_teacher_consistency_feedback_enabled", False)
        )
        self.v442_teacher_consistency_weight = float(getattr(args, "stream_v442_teacher_consistency_weight", 0.10))
        self.v442_teacher_match_iou = float(getattr(args, "stream_v442_teacher_match_iou", 0.50))
        self.v442_prototype_guard_fallback_enabled = bool(
            getattr(args, "stream_v442_prototype_guard_fallback_enabled", False)
        )
        self.v442_prototype_guard_weight = float(getattr(args, "stream_v442_prototype_guard_weight", 0.65))
        self.v445_selective_static_anchor_enabled = bool(
            getattr(args, "stream_v445_selective_static_anchor_enabled", False)
        )
        self.v445_selective_static_quality_thr = float(getattr(args, "stream_v445_selective_static_quality_thr", 0.30))
        self.v445_selective_static_trust_thr = float(getattr(args, "stream_v445_selective_static_trust_thr", 0.06))
        self.v445_selective_static_strength = float(getattr(args, "stream_v445_selective_static_strength", 0.85))
        self.v448_stage_static_anchor_enabled = bool(getattr(args, "stream_v448_stage_static_anchor_enabled", False))
        self.v448_stage_static_strength = {
            "encoder": float(getattr(args, "stream_v448_encoder_static_strength", 1.0)),
            "decoder": float(getattr(args, "stream_v448_decoder_static_strength", 1.0)),
            "class": float(getattr(args, "stream_v448_class_static_strength", 1.0)),
            "box": float(getattr(args, "stream_v448_box_static_strength", 1.0)),
        }
        self.v448_stage_static_strength_sum = 0.0
        self.v448_stage_static_strength_count = 0
        self.v449_router_warmup_enabled = bool(getattr(args, "stream_v449_router_warmup_enabled", False))
        self.v449_router_warmup_lr = float(getattr(args, "stream_v449_router_warmup_lr", 2e-6))
        self.v449_router_warmup_weight_decay = float(getattr(args, "stream_v449_router_warmup_weight_decay", 0.0))
        self.v449_router_warmup_grad_clip = float(getattr(args, "stream_v449_router_warmup_grad_clip", 0.20))
        self.v449_router_warmup_min_quality = float(getattr(args, "stream_v449_router_warmup_min_quality", 0.24))
        self.v449_router_warmup_max_steps = int(getattr(args, "stream_v449_router_warmup_max_steps", 0))
        self.v449_router_warmup_entropy_weight = float(getattr(args, "stream_v449_router_warmup_entropy_weight", 0.006))
        self.v449_router_warmup_target_entropy = float(getattr(args, "stream_v449_router_warmup_target_entropy", 1.08))
        self.v449_router_warmup_target_temperature = float(getattr(args, "stream_v449_router_warmup_target_temperature", 0.85))
        self.v450_router_target_nearest_boost = float(getattr(args, "stream_v450_router_target_nearest_boost", 0.0))
        self.v451_router_quality_contrast_enabled = bool(
            getattr(args, "stream_v451_router_quality_contrast_enabled", False)
        )
        self.v451_target_similarity_weight = float(getattr(args, "stream_v451_target_similarity_weight", 1.20))
        self.v451_target_reliability_weight = float(getattr(args, "stream_v451_target_reliability_weight", 0.90))
        self.v451_target_credit_weight = float(getattr(args, "stream_v451_target_credit_weight", 0.70))
        self.v451_target_last_weight = float(getattr(args, "stream_v451_target_last_weight", 0.25))
        self.v451_target_usage_penalty = float(getattr(args, "stream_v451_target_usage_penalty", 0.12))
        self.v451_target_age_penalty = float(getattr(args, "stream_v451_target_age_penalty", 0.06))
        self.v451_target_temperature = float(getattr(args, "stream_v451_target_temperature", 0.55))
        self.v451_target_top_boost = float(getattr(args, "stream_v451_target_top_boost", 0.25))
        self.v451_target_uniform_mix = float(getattr(args, "stream_v451_target_uniform_mix", 0.04))
        self.v449_router_warmup_optimizer: torch.optim.Optimizer | None = None
        self.v449_router_warmup_steps = 0
        self.v449_router_warmup_skipped = 0
        self.v445_selective_static_weight_sum = 0.0
        self.v445_selective_static_trust_sum = 0.0
        self.v445_selective_static_quality_sum = 0.0
        self.v445_selective_static_count = 0
        self.v99_candidate_pools: dict[str, list[dict[str, Any]]] = {key: [] for key in self.V13_FEATURE_KEYS}
        self.v99_candidate_seen = 0
        self.v99_candidate_promoted = 0
        self.v99_candidate_replaced = 0
        self.v288_candidate_fail_quality = 0
        self.v288_candidate_fail_min_hits = 0
        self.v288_candidate_fail_max_activations = 0
        self.v288_candidate_insert_blocked = 0
        self.v288_candidate_force_replaced = 0
        self.v288_candidate_force_no_slot = 0
        self.v23_last_prior_gap = 0.0
        self.v15_stage_banks: dict[str, list[dict[str, Any]]] = {key: [] for key in self.V13_FEATURE_KEYS}
        self.v15_last_stage_q: dict[str, torch.Tensor] = {key: torch.zeros(16, device=self.device) for key in self.V13_FEATURE_KEYS}
        self.global_bank = []
        self.local_banks = {}
        self._init_v270_online_router_optimizer()
        self._init_v449_router_warmup_optimizer()

    def _v441_stage_bank_frozen(self) -> bool:
        return self.v441_freeze_stage_bank_enabled or bool(getattr(self, "retention_eval_mode", False))

    def _init_v270_online_router_optimizer(self) -> None:
        if not self.v270_online_router_train_enabled:
            return
        params: list[nn.Parameter] = []
        if hasattr(self, "v14_stage_expert_routers"):
            params.extend([p for p in self.v14_stage_expert_routers.parameters() if p.requires_grad])
        if hasattr(self, "v13_stage_router"):
            params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
        if not params:
            return
        self.v270_online_router_optimizer = torch.optim.AdamW(
            params,
            lr=self.v270_online_router_lr,
            weight_decay=self.v270_online_router_weight_decay,
        )

    def _init_v449_router_warmup_optimizer(self) -> None:
        if not self.v449_router_warmup_enabled:
            return
        params: list[nn.Parameter] = []
        if hasattr(self, "v14_stage_expert_routers"):
            params.extend([p for p in self.v14_stage_expert_routers.parameters() if p.requires_grad])
        if hasattr(self, "v13_stage_router"):
            params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
        if not params:
            return
        self.v449_router_warmup_optimizer = torch.optim.AdamW(
            params,
            lr=self.v449_router_warmup_lr,
            weight_decay=self.v449_router_warmup_weight_decay,
        )

    def _all_bank_slots(self) -> list[tuple[list[dict[str, Any]], int, dict[str, Any]]]:  # type: ignore[override]
        slots: list[tuple[list[dict[str, Any]], int, dict[str, Any]]] = []
        for bank in self.v15_stage_banks.values():
            for idx, item in enumerate(bank):
                slots.append((bank, idx, item))
        return slots

    def _total_active_experts(self) -> int:  # type: ignore[override]
        return sum(len(bank) for bank in self.v15_stage_banks.values())

    def _bank_to_device(self, bank: list[dict[str, Any]]) -> list[dict[str, Any]]:  # type: ignore[override]
        moved = super()._bank_to_device(bank)
        for item in moved:
            if torch.is_tensor(item.get("prototype")):
                item["prototype"] = item["prototype"].to(self.device)
        return moved

    def _expert_pair_input_for_bank(self, q: torch.Tensor, item: dict[str, Any], bank: list[dict[str, Any]]) -> torch.Tensor:
        q = q.to(self.device).float()
        if q.numel() < 16:
            q = torch.cat((q, torch.zeros(16 - q.numel(), device=self.device)))
        elif q.numel() > 16:
            q = q[:16]
        proto = item.get("prototype")
        if not torch.is_tensor(proto):
            proto = torch.zeros_like(q)
        proto = proto.to(self.device).float()
        if proto.numel() < 16:
            proto = torch.cat((proto, torch.zeros(16 - proto.numel(), device=self.device)))
        elif proto.numel() > 16:
            proto = proto[:16]
        q = torch.nn.functional.normalize(q, dim=0)
        proto = torch.nn.functional.normalize(proto, dim=0)
        total_router_calls = sum(float(slot.get("router_calls", slot.get("calls", 0.0))) for slot in bank)
        usage_ratio = float(item.get("router_calls", item.get("calls", 0.0))) / max(total_router_calls, 1.0)
        age = min(float(self.step - int(item.get("age", self.step))) / 500.0, 1.0)
        update_count = min(float(item.get("update_count", item.get("calls", 0.0))) / 100.0, 1.0)
        reliability = float(item.get("reliability", 0.5))
        meta = torch.tensor([reliability, usage_ratio, age, update_count], dtype=torch.float32, device=self.device)
        return torch.cat((q, proto, q - proto, q * proto, meta), dim=0)

    def _stage_query(self, key: str, q: torch.Tensor) -> torch.Tensor:
        q = q.to(self.device).float()
        if q.numel() < 16:
            q = torch.cat((q, torch.zeros(16 - q.numel(), device=self.device)))
        elif q.numel() > 16:
            q = q[:16]
        stage_index = {name: idx for idx, name in enumerate(self.V13_FEATURE_KEYS)}.get(key, 0)
        mask = torch.full((16,), 0.35, dtype=torch.float32, device=self.device)
        start = stage_index * 4
        mask[start : start + 4] = 1.0
        return torch.nn.functional.normalize(q * mask, dim=0)

    def _new_stage_expert_item(self, key: str, q: torch.Tensor, quality: float, slot_index: int) -> dict[str, Any]:
        proto = q.to(self.device).float()
        jitter = max(0.0, float(self.v23_prototype_jitter))
        if jitter > 0.0 and proto.numel():
            seed = hashlib.sha256(f"{key}:{slot_index}".encode("utf-8")).digest()
            values = [(seed[idx % len(seed)] / 255.0) * 2.0 - 1.0 for idx in range(int(proto.numel()))]
            noise = torch.tensor(values, dtype=torch.float32, device=self.device)
            noise = noise - (noise * proto).sum() * proto
            noise = torch.nn.functional.normalize(noise, dim=0)
            proto = torch.nn.functional.normalize(proto + jitter * noise, dim=0)
        item = self._new_expert_item(proto, quality)
        item["stage_key"] = key
        item["slot_index"] = float(slot_index)
        if self.v227_warmup_phase:
            item["origin"] = "warmup"
            item["warmup_protected"] = bool(self.v227_protect_warmup_experts)
            self.v227_warmup_experts_created += 1
        else:
            item["origin"] = "online"
            item["warmup_protected"] = False
        if self.v232_copy_nearest_coeffs_enabled and not self.v227_warmup_phase:
            bank = self.v15_stage_banks.get(key, [])
            candidates = [slot for slot in bank if torch.is_tensor(slot.get("prototype")) and isinstance(slot.get("coeffs"), dict)]
            if candidates:
                proto_for_match = torch.nn.functional.normalize(item["prototype"].to(self.device).float(), dim=0)
                nearest = max(
                    candidates,
                    key=lambda slot: float(torch.dot(proto_for_match, torch.nn.functional.normalize(slot["prototype"].to(self.device).float(), dim=0)).detach().cpu()),
                )
                blend = max(0.0, min(1.0, self.v232_new_coeff_blend))
                source_coeffs = nearest.get("coeffs", {})
                current_coeffs = item.get("coeffs", {})
                merged_coeffs: dict[str, float] = {}
                for coeff_key in set(source_coeffs) | set(current_coeffs):
                    source_value = float(source_coeffs.get(coeff_key, current_coeffs.get(coeff_key, 0.0)))
                    current_value = float(current_coeffs.get(coeff_key, source_value))
                    merged_coeffs[coeff_key] = (1.0 - blend) * source_value + blend * current_value
                item["coeffs"] = merged_coeffs
                item["coeff_copy_source_origin"] = str(nearest.get("origin", "unknown"))
                item["coeff_copy_source_slot"] = float(nearest.get("slot_index", -1.0))
                self.v232_coeff_copies += 1
        return item

    def _replace_idx_for_stage_bank(self, bank: list[dict[str, Any]], quality: float) -> int | None:
        if not bank:
            return None
        total_calls = sum(float(slot.get("router_calls", slot.get("calls", 0.0))) for slot in bank)

        def value(item: dict[str, Any]) -> float:
            usage = float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0)
            return usage + 0.1 * float(item.get("reliability", 0.0))

        eligible_indices: list[int] = []
        blocked_warmup = 0
        for idx, candidate in enumerate(bank):
            candidate_age = self.step - int(candidate.get("age", self.step))
            age_ok = self.v4_replace_min_age <= 0 or candidate_age >= self.v4_replace_min_age
            quality_gap = max(self.v4_replace_quality_gap, self.v99_replace_quality_gap)
            is_warmup = str(candidate.get("origin", "")) == "warmup" or bool(candidate.get("warmup_protected", False))
            if self.v227_protect_warmup_experts and is_warmup:
                quality_gap = max(quality_gap, self.v227_warmup_replace_quality_gap)
            quality_ok = quality_gap <= 0 or quality - float(candidate.get("reliability", 0.0)) >= quality_gap
            frozen_ok = self.v4_freeze_initial_experts <= 0 or int(candidate.get("age", self.step)) > self.v4_freeze_initial_experts
            calls_ok = float(candidate.get("router_calls", candidate.get("calls", 0.0))) >= float(self.v4_replace_min_calls)
            if calls_ok and age_ok and quality_ok and frozen_ok:
                eligible_indices.append(idx)
            elif self.v227_protect_warmup_experts and is_warmup and not quality_ok:
                blocked_warmup += 1
        self.v227_warmup_replace_blocked += blocked_warmup
        if not eligible_indices:
            return None
        return min(eligible_indices, key=lambda idx: value(bank[idx]))

    def _insert_stage_expert(self, key: str, bank: list[dict[str, Any]], q: torch.Tensor, quality: float, max_experts: int) -> tuple[int, int]:
        if not self._warmup_growth_allowed(bank, max_experts):
            return 0, 0
        if len(bank) < max_experts:
            bank.append(self._new_stage_expert_item(key, q, quality, len(bank)))
            return 1, 0
        replace_idx = self._replace_idx_for_stage_bank(bank, quality)
        if replace_idx is None:
            return 0, 0
        bank[replace_idx] = self._new_stage_expert_item(key, q, quality, replace_idx)
        return 1, 1

    def _force_replace_stage_expert(
        self,
        key: str,
        bank: list[dict[str, Any]],
        q: torch.Tensor,
        quality: float,
        max_experts: int,
    ) -> tuple[int, int]:
        if not self.v288_candidate_force_replace_enabled:
            return 0, 0
        if len(bank) < max_experts:
            return self._insert_stage_expert(key, bank, q, quality, max_experts)
        if self.v288_candidate_force_max_replacements > 0 and self.v288_candidate_force_replaced >= self.v288_candidate_force_max_replacements:
            self.v288_candidate_force_no_slot += 1
            return 0, 0

        total_calls = sum(float(slot.get("router_calls", slot.get("calls", 0.0))) for slot in bank)

        def score(idx: int) -> tuple[int, float, float]:
            slot = bank[idx]
            is_warmup = str(slot.get("origin", "")) == "warmup" or bool(slot.get("warmup_protected", False))
            usage = float(slot.get("router_calls", slot.get("calls", 0.0))) / max(total_calls, 1.0)
            reliability = float(slot.get("reliability", 0.0))
            return (1 if is_warmup else 0, usage + 0.1 * reliability, reliability)

        replace_idx = min(range(len(bank)), key=score)
        candidate_reliability = float(bank[replace_idx].get("reliability", 0.0))
        if self.v288_candidate_force_quality_gap > 0 and quality - candidate_reliability < self.v288_candidate_force_quality_gap:
            self.v288_candidate_force_no_slot += 1
            return 0, 0
        bank[replace_idx] = self._new_stage_expert_item(key, q, quality, replace_idx)
        self.v288_candidate_force_replaced += 1
        return 1, 1

    def _candidate_stage_expert(
        self,
        key: str,
        bank: list[dict[str, Any]],
        q: torch.Tensor,
        quality: float,
        max_experts: int,
    ) -> tuple[int, int]:
        if self.v116_quality_write_gate_enabled and quality < self.v116_write_min_quality:
            self.v116_write_skipped_quality += 1
            return 0, 0
        if self.v233_online_candidates_only and self.v227_warmup_phase:
            self.v233_warmup_candidate_suppressed += 1
            return 0, 0
        if self.v236_candidate_pool_online_only and self.v227_warmup_phase:
            created, replaced = self._insert_stage_expert(key, bank, q, quality, max_experts)
            self.v236_warmup_direct_inserted += created
            return created, replaced
        if not self.v99_candidate_pool_enabled:
            return self._insert_stage_expert(key, bank, q, quality, max_experts)
        if self.v99_max_activations > 0 and self.v99_candidate_promoted >= self.v99_max_activations:
            self.v288_candidate_fail_max_activations += 1
            return 0, 0
        if quality < self.v99_candidate_activation_quality:
            self.v288_candidate_fail_quality += 1
            return 0, 0
        q = torch.nn.functional.normalize(q.to(self.device).float(), dim=0)
        pool = self.v99_candidate_pools.setdefault(key, [])
        self.v99_candidate_seen += 1
        match: dict[str, Any] | None = None
        if pool:
            sims = []
            for item in pool:
                proto = item.get("prototype")
                if torch.is_tensor(proto):
                    sims.append(torch.dot(q, proto.to(self.device).float()))
                else:
                    sims.append(torch.tensor(-1.0, device=self.device))
            best_idx = int(torch.stack(sims).argmax().item())
            if float(sims[best_idx].detach().cpu()) >= self.v99_candidate_match_tau:
                match = pool[best_idx]
        if match is None:
            match = {"prototype": q.detach().clone(), "quality": float(quality), "hits": 1.0, "created_step": self.step}
            pool.append(match)
        else:
            m = max(0.0, min(1.0, self.v99_candidate_quality_momentum))
            proto = match["prototype"].to(self.device).float()
            match["prototype"] = torch.nn.functional.normalize((1.0 - m) * proto + m * q.detach(), dim=0)
            match["quality"] = (1.0 - m) * float(match.get("quality", quality)) + m * float(quality)
            match["hits"] = float(match.get("hits", 0.0)) + 1.0
        if float(match.get("hits", 0.0)) < self.v99_candidate_min_hits:
            self.v288_candidate_fail_min_hits += 1
            return 0, 0
        created, replaced = self._insert_stage_expert(key, bank, match["prototype"].to(self.device), float(match.get("quality", quality)), max_experts)
        if not created:
            self.v288_candidate_insert_blocked += 1
            created, replaced = self._force_replace_stage_expert(
                key,
                bank,
                match["prototype"].to(self.device),
                float(match.get("quality", quality)),
                max_experts,
            )
        if created:
            self.v99_candidate_promoted += 1
            self.v99_candidate_replaced += replaced
            self.v99_candidate_pools[key] = [item for item in pool if item is not match]
        return created, replaced

    def _current_router_topk(self) -> int:
        topk = int(self.v4_router_topk)
        if (
            self.v254_quality_router_topk_enabled
            and float(getattr(self, "v20_runtime_density_quality", 1.0)) <= self.v254_quality_router_topk_thr
        ):
            topk = max(topk, int(self.v254_quality_router_topk))
        if self.v254_quality_router_topk_enabled:
            self.v254_dynamic_topk_sum += float(topk)
            self.v254_dynamic_topk_count += 1
        return topk

    def _warmup_growth_allowed(self, bank: list[dict[str, Any]], max_experts: int) -> bool:
        if not self.v227_warmup_phase or self.v281_warmup_extra_cap <= 0:
            return True
        if len(bank) <= 0 or len(bank) >= max_experts:
            return True
        if self.v227_warmup_experts_created < self.v281_warmup_extra_cap:
            return True
        self.v281_warmup_extra_skipped += 1
        return False

    def _upsert_stage_bank(self, key: str, bank: list[dict[str, Any]], q: torch.Tensor, quality: float, max_experts: int) -> tuple[torch.Tensor, int, int]:
        q = torch.nn.functional.normalize(q.to(self.device).float(), dim=0)
        for item in bank:
            if torch.is_tensor(item.get("prototype")) and item["prototype"].device != q.device:
                item["prototype"] = item["prototype"].to(q.device)
        if self._v441_stage_bank_frozen() or self._paper_route_read_only:
            if not bank:
                return torch.zeros(0, dtype=torch.float32, device=self.device), 0, 0
            sims = torch.stack([torch.dot(q, item["prototype"]) for item in bank])
            if self.v441_uniform_static_alpha_enabled:
                alpha = torch.full_like(sims, 1.0 / max(int(sims.numel()), 1))
            else:
                alpha = torch.softmax(sims / max(self.v4_temperature, 1e-4), dim=0)
                router_topk = self._current_router_topk()
                if router_topk > 0 and alpha.numel() > router_topk:
                    top_values, top_indices = torch.topk(alpha, min(router_topk, alpha.numel()))
                    masked = torch.zeros_like(alpha)
                    masked[top_indices] = top_values
                    alpha = masked / masked.sum().clamp_min(1e-6)
            return alpha, 0, 0
        created = 0
        replaced = 0
        if not bank:
            if self.v116_quality_write_gate_enabled and quality < self.v116_write_min_quality:
                self.v116_write_skipped_empty_bank += 1
                return torch.zeros(0, dtype=torch.float32, device=self.device), created, replaced
            item = self._new_stage_expert_item(key, q, max(quality, 0.25), 0)
            bank.append(item)
            created = 1
        if (
            self.v48_prefill_enabled
            and self.step <= max(0, self.v48_prefill_steps)
            and self.step % self.v48_prefill_interval == 0
            and quality >= self.v48_prefill_quality_floor
            and len(bank) < max_experts
        ):
            c, r = self._candidate_stage_expert(key, bank, q, max(quality, 0.25), max_experts)
            created += c
            replaced += r
            self.v48_prefill_created += c
        if (
            self.v67_online_expand_enabled
            and self.v67_online_expand_until > 0
            and 0 < self.step <= self.v67_online_expand_until
            and self.step % self.v67_online_expand_interval == 0
            and quality >= self.v67_online_expand_quality_floor
            and len(bank) < max_experts
        ):
            c, r = self._candidate_stage_expert(key, bank, q, max(quality, 0.25), max_experts)
            created += c
            replaced += r
            self.v67_online_expand_created += c
        if (
            self.v237_periodic_online_candidate_enabled
            and not self.v227_warmup_phase
            and self.step > 0
            and self.step % self.v237_periodic_candidate_interval == 0
            and (self.v237_periodic_candidate_until <= 0 or self.step <= self.v237_periodic_candidate_until)
            and quality >= self.v237_periodic_candidate_quality_floor
        ):
            c, r = self._candidate_stage_expert(key, bank, q, quality, max_experts)
            created += c
            replaced += r
            self.v237_periodic_candidate_calls += 1
        sims = torch.stack([torch.dot(q, item["prototype"]) for item in bank])
        effective_tau = self.v48_creation_tau if self.v48_creation_tau > 0 else self.v4_tau_new
        if float(sims.max()) < effective_tau and quality >= self.v4_min_quality:
            if len(bank) < max_experts:
                c, r = self._candidate_stage_expert(key, bank, q, quality, max_experts)
                created += c
                replaced += r
            else:
                c, r = self._candidate_stage_expert(key, bank, q, quality, max_experts)
                created += c
                replaced += r
        elif (
            self.v48_low_usage_replace_enabled
            and self.step >= self.v48_low_usage_replace_after > 0
            and len(bank) >= max_experts
            and quality >= self.v4_min_quality
            and (self.v74_low_usage_replace_max <= 0 or self.v48_low_usage_replaced < self.v74_low_usage_replace_max)
        ):
            total_calls = sum(float(slot.get("router_calls", slot.get("calls", 0.0))) for slot in bank)
            if total_calls > 0:
                replace_idx = min(
                    range(len(bank)),
                    key=lambda idx: float(bank[idx].get("router_calls", bank[idx].get("calls", 0.0))) / max(total_calls, 1.0),
                )
                usage_ratio = float(bank[replace_idx].get("router_calls", bank[replace_idx].get("calls", 0.0))) / max(total_calls, 1.0)
                if usage_ratio <= self.v48_low_usage_ratio:
                    bank[replace_idx] = self._new_stage_expert_item(key, q, quality, replace_idx)
                    replaced = 1
                    self.v48_low_usage_replaced += 1
        sims = torch.stack([torch.dot(q, item["prototype"]) for item in bank])
        alpha = torch.softmax(sims / max(self.v4_temperature, 1e-4), dim=0)
        if self.v441_uniform_static_alpha_enabled:
            alpha = torch.full_like(alpha, 1.0 / max(int(alpha.numel()), 1))
            return alpha, created, replaced
        router_topk = self._current_router_topk()
        if router_topk > 0 and alpha.numel() > router_topk:
            top_values, top_indices = torch.topk(alpha, min(router_topk, alpha.numel()))
            masked = torch.zeros_like(alpha)
            masked[top_indices] = top_values
            alpha = masked / masked.sum().clamp_min(1e-6)
        for item, weight in zip(bank, alpha):
            w = float(weight.item())
            item["calls"] = float(item.get("calls", 0.0)) + w
            item["last_used_step"] = self.step
            item["reliability"] = 0.9 * float(item.get("reliability", quality)) + 0.1 * quality
        return alpha, created, replaced

    def _stage_feedback_prior_logits(self, q: torch.Tensor, bank: list[dict[str, Any]], n: int) -> torch.Tensor:
        if n <= 0:
            return torch.zeros(0, device=self.device)
        q = torch.nn.functional.normalize(q.to(self.device).float(), dim=0)
        total_calls = sum(float(item.get("router_calls", item.get("calls", 0.0))) for item in bank[:n])
        logits = []
        for item in bank[:n]:
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(self.device).float()
                if proto.numel() < q.numel():
                    proto = torch.cat((proto, torch.zeros(q.numel() - proto.numel(), device=self.device)))
                elif proto.numel() > q.numel():
                    proto = proto[: q.numel()]
                proto = torch.nn.functional.normalize(proto, dim=0)
                similarity = torch.dot(q, proto).clamp(-1.0, 1.0)
            else:
                similarity = torch.zeros((), dtype=torch.float32, device=self.device)
            reliability = torch.tensor(float(item.get("reliability", 0.5)), dtype=torch.float32, device=self.device)
            last_weight = torch.tensor(float(item.get("router_last_weight", 0.0)), dtype=torch.float32, device=self.device)
            usage_ratio = torch.tensor(
                float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0),
                dtype=torch.float32,
                device=self.device,
            )
            age = torch.tensor(
                min(float(self.step - int(item.get("age", self.step))) / 500.0, 1.0),
                dtype=torch.float32,
                device=self.device,
            )
            feedback_credit = torch.tensor(float(item.get("feedback_credit", 0.0)), dtype=torch.float32, device=self.device)
            logit = (
                self.v23_prior_similarity_weight * similarity / max(self.v23_prior_temperature, 1e-4)
                + self.v23_prior_reliability_weight * (reliability - 0.5)
                + self.v99_prior_similarity_reliability_weight * similarity * reliability
                + self.v23_prior_last_weight * last_weight
                + self.v441_prior_credit_weight * feedback_credit
                - self.v23_prior_usage_penalty * usage_ratio
                - self.v23_prior_age_weight * age
            )
            logits.append(logit)
        stacked = torch.stack(logits)
        self.v23_last_prior_gap = float((stacked.max() - stacked.min()).detach().cpu()) if stacked.numel() > 1 else 0.0
        return stacked

    def _stage_router_alpha_for_bank(self, key: str, q: torch.Tensor, base_alpha: torch.Tensor, bank: list[dict[str, Any]]) -> torch.Tensor:
        n = min(len(bank), int(base_alpha.numel()))
        if n <= 0:
            return torch.zeros(0, device=self.device)
        if self.v441_uniform_static_alpha_enabled:
            return torch.full((n,), 1.0 / max(n, 1), dtype=torch.float32, device=self.device)
        learned_logits = torch.stack(
            [self.v14_stage_expert_routers[key](self._expert_pair_input_for_bank(q, item, bank)).squeeze() for item in bank[:n]]
        )
        if self.v23_feedback_prior_enabled:
            learned_logits = learned_logits + self._stage_feedback_prior_logits(q, bank, n)
        learned_alpha = torch.softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
        base = base_alpha[:n].to(self.device).float()
        base = base / base.sum().clamp_min(1e-6)
        blend = max(0.0, min(1.0, self.v14_router_blend))
        alpha = (1.0 - blend) * base + blend * learned_alpha
        alpha = alpha / alpha.sum().clamp_min(1e-6)
        if self.v445_selective_static_anchor_enabled and alpha.numel() > 0:
            uniform_weight = 1.0 / max(int(alpha.numel()), 1)
            confidence = float(alpha.max().detach().cpu())
            concentration = (confidence - uniform_weight) / max(1.0 - uniform_weight, 1e-6)
            route_quality = float(getattr(self, "v445_last_route_quality", 0.0))
            quality_trust = max(0.0, min(1.0, route_quality / max(self.v445_selective_static_quality_thr, 1e-6)))
            route_trust = max(0.0, min(1.0, concentration / max(self.v445_selective_static_trust_thr, 1e-6)))
            dynamic_trust = min(quality_trust, route_trust)
            static_weight = max(0.0, min(1.0, self.v445_selective_static_strength)) * (1.0 - dynamic_trust)
            if self.v448_stage_static_anchor_enabled:
                stage_strength = max(0.0, min(1.0, float(self.v448_stage_static_strength.get(key, 1.0))))
                static_weight *= stage_strength
                self.v448_stage_static_strength_sum += stage_strength
                self.v448_stage_static_strength_count += 1
            static_alpha = torch.full_like(alpha, uniform_weight)
            alpha = (1.0 - static_weight) * alpha + static_weight * static_alpha
            alpha = alpha / alpha.sum().clamp_min(1e-6)
            self.v445_selective_static_weight_sum += static_weight
            self.v445_selective_static_trust_sum += dynamic_trust
            self.v445_selective_static_quality_sum += route_quality
            self.v445_selective_static_count += 1
        if self.v440_router_guard_enabled and alpha.numel() > 0:
            confidence = float(alpha.max().detach().cpu())
            uniform_weight = 1.0 / max(int(alpha.numel()), 1)
            # Compare router confidence against the uniform mixture so the
            # guard remains calibrated when stage banks use different sizes.
            concentration = (confidence - uniform_weight) / max(1.0 - uniform_weight, 1e-6)
            denom = max(self.v440_router_trust_cap - self.v440_router_trust_floor, 1e-6)
            trust = max(0.0, min(1.0, (concentration - self.v440_router_trust_floor) / denom))
            fallback = max(0.0, min(1.0, self.v440_router_uniform_fallback)) * (1.0 - trust)
            uniform = torch.full_like(alpha, uniform_weight)
            fallback_alpha = uniform
            if self.v442_prototype_guard_fallback_enabled:
                prototype_weight = max(0.0, min(1.0, self.v442_prototype_guard_weight))
                fallback_alpha = prototype_weight * base + (1.0 - prototype_weight) * uniform
            alpha = (1.0 - fallback) * alpha + fallback * fallback_alpha
            alpha = alpha / alpha.sum().clamp_min(1e-6)
            guarded_topk = self.v440_router_confident_topk if trust >= 0.5 else self.v440_router_uncertain_topk
            if guarded_topk > 0 and alpha.numel() > guarded_topk:
                top_values, top_indices = torch.topk(alpha, min(guarded_topk, alpha.numel()))
                masked = torch.zeros_like(alpha)
                masked[top_indices] = top_values
                alpha = masked / masked.sum().clamp_min(1e-6)
            self.v440_router_guard_trust_sum += trust
            self.v440_router_guard_topk_sum += float(guarded_topk)
            self.v440_router_guard_count += 1
            return alpha
        router_topk = self._current_router_topk()
        if router_topk > 0 and alpha.numel() > router_topk:
            top_values, top_indices = torch.topk(alpha, min(router_topk, alpha.numel()))
            masked = torch.zeros_like(alpha)
            masked[top_indices] = top_values
            alpha = masked / masked.sum().clamp_min(1e-6)
        return alpha

    def _apply_stage_expert_feedback(
        self,
        key: str,
        q: torch.Tensor,
        alpha: torch.Tensor,
        quality: float,
        *,
        count_usage: bool = True,
        momentum: float = 0.05,
    ) -> None:
        bank = self.v15_stage_banks.get(key, [])
        if not bank or alpha.numel() == 0:
            return
        q = torch.nn.functional.normalize(q.to(self.device).float(), dim=0).detach()
        n = min(len(bank), int(alpha.numel()))
        weights = alpha[:n].detach().to(self.device).float()
        weights = weights / weights.sum().clamp_min(1e-6)
        for item, weight in zip(bank[:n], weights):
            w = float(weight.item())
            if w <= 1e-8:
                continue
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(self.device).float()
                if proto.numel() == q.numel():
                    item["prototype"] = torch.nn.functional.normalize((1.0 - momentum * w) * proto + momentum * w * q, dim=0)
            if count_usage:
                item["router_calls"] = float(item.get("router_calls", item.get("calls", 0.0))) + w
                item["update_count"] = float(item.get("update_count", 0.0)) + w
            item["router_last_weight"] = w
            item["reliability"] = (1.0 - momentum * w) * float(item.get("reliability", quality)) + momentum * w * float(quality)
            item["key_version"] = float(self.step)

    @staticmethod
    def _mean_score_for_feedback(pred: dict[str, torch.Tensor]) -> float:
        scores = pred.get("scores")
        if not torch.is_tensor(scores) or scores.numel() == 0:
            return 0.0
        return float(scores.detach().float().mean().cpu())

    def _v442_teacher_consistency(self, base_pred: dict[str, torch.Tensor], pred: dict[str, torch.Tensor]) -> dict[str, float]:
        if not self.v442_teacher_consistency_feedback_enabled:
            return {
                "stream_v442_teacher_consistency_feedback": 0.0,
                "v442_teacher_match_ratio": 0.0,
                "v442_teacher_mean_iou": 0.0,
                "v442_teacher_consistency": 0.0,
            }
        base_boxes = base_pred.get("boxes", torch.empty(0, 4)).detach().float()
        base_labels = base_pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long()
        pred_boxes = pred.get("boxes", torch.empty(0, 4)).detach().float()
        pred_labels = pred.get("labels", torch.empty(0, dtype=torch.long)).detach().long()
        if base_boxes.numel() == 0 or pred_boxes.numel() == 0:
            return {
                "stream_v442_teacher_consistency_feedback": 1.0,
                "v442_teacher_match_ratio": 0.0,
                "v442_teacher_mean_iou": 0.0,
                "v442_teacher_consistency": 0.0,
            }
        ious = _pairwise_xyxy_iou(base_boxes, pred_boxes)
        label_match = base_labels[:, None] == pred_labels[None, :]
        ious = torch.where(label_match, ious, torch.zeros_like(ious))
        best_iou = ious.max(dim=1).values
        matched = best_iou >= self.v442_teacher_match_iou
        match_ratio = float(matched.float().mean().cpu())
        mean_iou = float(best_iou[matched].mean().cpu()) if bool(matched.any()) else 0.0
        consistency = 0.5 * match_ratio + 0.5 * mean_iou
        return {
            "stream_v442_teacher_consistency_feedback": 1.0,
            "v442_teacher_match_ratio": match_ratio,
            "v442_teacher_mean_iou": mean_iou,
            "v442_teacher_consistency": consistency,
        }

    def _adapted_quality_feedback(self, base_pred: dict[str, torch.Tensor], pred: dict[str, torch.Tensor]) -> tuple[float, dict[str, float]]:
        base_count = float(base_pred.get("scores", torch.empty(0)).numel())
        adapted_count = float(pred.get("scores", torch.empty(0)).numel())
        base_score = self._mean_score_for_feedback(base_pred)
        adapted_score = self._mean_score_for_feedback(pred)
        count_stability = math.exp(-abs(math.log((adapted_count + 1.0) / (base_count + 1.0))))
        score_gain = max(-0.2, min(0.2, adapted_score - base_score))
        teacher_diag = self._v442_teacher_consistency(base_pred, pred)
        teacher_bonus = self.v442_teacher_consistency_weight * (float(teacher_diag["v442_teacher_consistency"]) - 0.5)
        quality = (
            self.v63_quality_score_weight * adapted_score
            + self.v63_quality_count_weight * count_stability
            + self.v63_quality_gain_weight * (0.5 + 2.0 * score_gain)
            + teacher_bonus
        )
        quality = max(self.v63_quality_floor, min(self.v63_quality_cap, quality))
        return quality, {
            "v63_post_feedback_quality": float(quality),
            "v63_post_feedback_base_score": float(base_score),
            "v63_post_feedback_adapted_score": float(adapted_score),
            "v63_post_feedback_count_stability": float(count_stability),
            **teacher_diag,
        }

    def _v270_router_target_for_bank(self, key: str, q: torch.Tensor, bank: list[dict[str, Any]], n: int) -> torch.Tensor:
        q = torch.nn.functional.normalize(q.detach().to(self.device).float(), dim=0)
        total_calls = sum(float(item.get("router_calls", item.get("calls", 0.0))) for item in bank[:n])
        if self.v451_router_quality_contrast_enabled and n > 1:
            sims: list[torch.Tensor] = []
            reliabilities: list[torch.Tensor] = []
            last_weights: list[torch.Tensor] = []
            usages: list[torch.Tensor] = []
            ages: list[torch.Tensor] = []
            credits: list[torch.Tensor] = []
            for item in bank[:n]:
                proto = item.get("prototype")
                if torch.is_tensor(proto):
                    proto = proto.to(self.device).float()
                    if proto.numel() < q.numel():
                        proto = torch.cat((proto, torch.zeros(q.numel() - proto.numel(), device=self.device)))
                    elif proto.numel() > q.numel():
                        proto = proto[: q.numel()]
                    sims.append(torch.dot(q, torch.nn.functional.normalize(proto, dim=0)).clamp(-1.0, 1.0))
                else:
                    sims.append(torch.zeros((), dtype=torch.float32, device=self.device))
                reliabilities.append(torch.tensor(float(item.get("reliability", 0.5)), dtype=torch.float32, device=self.device))
                last_weights.append(torch.tensor(float(item.get("router_last_weight", 0.0)), dtype=torch.float32, device=self.device))
                usages.append(
                    torch.tensor(
                        float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0),
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                ages.append(
                    torch.tensor(
                        min(float(self.step - int(item.get("age", self.step))) / 500.0, 1.0),
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                credits.append(torch.tensor(float(item.get("feedback_credit", 0.0)), dtype=torch.float32, device=self.device))

            def _contrast(values: list[torch.Tensor]) -> torch.Tensor:
                stacked = torch.stack(values)
                std = stacked.std(unbiased=False)
                if float(std.detach().cpu()) < 1e-6:
                    return stacked - stacked.mean()
                return (stacked - stacked.mean()) / std.clamp_min(1e-6)

            logits = (
                self.v451_target_similarity_weight * _contrast(sims)
                + self.v451_target_reliability_weight * _contrast(reliabilities)
                + self.v451_target_credit_weight * _contrast(credits)
                + self.v451_target_last_weight * _contrast(last_weights)
                - self.v451_target_usage_penalty * _contrast(usages)
                - self.v451_target_age_penalty * _contrast(ages)
            )
            target = torch.softmax(logits / max(self.v451_target_temperature, 1e-4), dim=0)
            top_boost = max(0.0, min(1.0, self.v451_target_top_boost))
            if top_boost > 0.0:
                one_hot = torch.zeros_like(target)
                one_hot[int(torch.argmax(logits).detach().cpu())] = 1.0
                target = (1.0 - top_boost) * target + top_boost * one_hot
            uniform_mix = max(0.0, min(1.0, self.v451_target_uniform_mix))
            if uniform_mix > 0.0:
                target = (1.0 - uniform_mix) * target + uniform_mix * torch.full_like(target, 1.0 / max(n, 1))
            return target / target.sum().clamp_min(1e-6)

        logits: list[torch.Tensor] = []
        for item in bank[:n]:
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(self.device).float()
                if proto.numel() < q.numel():
                    proto = torch.cat((proto, torch.zeros(q.numel() - proto.numel(), device=self.device)))
                elif proto.numel() > q.numel():
                    proto = proto[: q.numel()]
                similarity = torch.dot(q, torch.nn.functional.normalize(proto, dim=0)).clamp(-1.0, 1.0)
            else:
                similarity = torch.zeros((), dtype=torch.float32, device=self.device)
            reliability = torch.tensor(float(item.get("reliability", 0.5)), dtype=torch.float32, device=self.device)
            last_weight = torch.tensor(float(item.get("router_last_weight", 0.0)), dtype=torch.float32, device=self.device)
            usage = torch.tensor(
                float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0),
                dtype=torch.float32,
                device=self.device,
            )
            age = torch.tensor(
                min(float(self.step - int(item.get("age", self.step))) / 500.0, 1.0),
                dtype=torch.float32,
                device=self.device,
            )
            feedback_credit = torch.tensor(float(item.get("feedback_credit", 0.0)), dtype=torch.float32, device=self.device)
            logits.append(
                self.v441_target_similarity_weight * similarity / max(self.v270_online_router_target_temperature, 1e-4)
                + self.v441_target_reliability_weight * (reliability - 0.5)
                + self.v441_target_last_weight * last_weight
                + self.v441_target_credit_weight * feedback_credit
                - self.v441_target_usage_penalty * usage
                - self.v441_target_age_penalty * age
            )
        return torch.softmax(torch.stack(logits), dim=0)

    def _v449_router_warmup_update(self, quality: float | None = None) -> dict[str, float]:
        if not self.v449_router_warmup_enabled or self.v449_router_warmup_optimizer is None:
            return {"stream_v449_router_warmup": 0.0}
        if self._v441_stage_bank_frozen():
            return {"stream_v449_router_warmup": 1.0, "v449_router_warmup_skipped": 1.0}
        if self.v449_router_warmup_max_steps > 0 and self.v449_router_warmup_steps >= self.v449_router_warmup_max_steps:
            self.v449_router_warmup_skipped += 1
            return {
                "stream_v449_router_warmup": 1.0,
                "v449_router_warmup_skipped": 1.0,
                "v449_router_warmup_steps": float(self.v449_router_warmup_steps),
                "v449_router_warmup_total_skipped": float(self.v449_router_warmup_skipped),
            }
        if quality is not None and quality < self.v449_router_warmup_min_quality:
            self.v449_router_warmup_skipped += 1
            return {
                "stream_v449_router_warmup": 1.0,
                "v449_router_warmup_skipped": 1.0,
                "v449_router_warmup_quality": float(quality),
                "v449_router_warmup_steps": float(self.v449_router_warmup_steps),
                "v449_router_warmup_total_skipped": float(self.v449_router_warmup_skipped),
            }

        losses: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        max_weights: list[torch.Tensor] = []
        with torch.enable_grad():
            for key in self.V13_FEATURE_KEYS:
                bank = self.v15_stage_banks.get(key, [])
                q = self.v15_last_stage_q.get(key)
                if not bank or not torch.is_tensor(q):
                    continue
                n = min(len(bank), int(self.v15_stage_max_experts.get(key, len(bank))))
                if n <= 1:
                    continue
                learned_logits = torch.stack(
                    [
                        self.v14_stage_expert_routers[key](self._expert_pair_input_for_bank(q.detach(), item, bank)).squeeze()
                        for item in bank[:n]
                    ]
                )
                log_alpha = torch.log_softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
                target = self._v270_router_target_for_bank(key, q, bank, n).detach()
                if abs(self.v449_router_warmup_target_temperature - 1.0) > 1e-6:
                    target = torch.softmax(
                        target.clamp_min(1e-8).log() / max(self.v449_router_warmup_target_temperature, 1e-4),
                        dim=0,
                    )
                nearest_boost = max(0.0, min(1.0, self.v450_router_target_nearest_boost))
                if nearest_boost > 0.0 and target.numel() > 1:
                    nearest = int(torch.argmax(target).detach().cpu())
                    one_hot = torch.zeros_like(target)
                    one_hot[nearest] = 1.0
                    target = (1.0 - nearest_boost) * target + nearest_boost * one_hot
                    target = target / target.sum().clamp_min(1e-6)
                alpha = torch.softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
                entropy = -(alpha * alpha.clamp_min(1e-8).log()).sum()
                losses.append(torch.nn.functional.kl_div(log_alpha, target, reduction="sum"))
                entropies.append((entropy - self.v449_router_warmup_target_entropy) ** 2)
                max_weights.append(alpha.max())

            if not losses:
                self.v449_router_warmup_skipped += 1
                return {
                    "stream_v449_router_warmup": 1.0,
                    "v449_router_warmup_skipped": 1.0,
                    "v449_router_warmup_quality": float(quality) if quality is not None else 0.0,
                    "v449_router_warmup_steps": float(self.v449_router_warmup_steps),
                    "v449_router_warmup_total_skipped": float(self.v449_router_warmup_skipped),
                }

            loss = torch.stack(losses).mean()
            entropy_loss = torch.stack(entropies).mean() if entropies else torch.zeros_like(loss)
            loss = loss + self.v449_router_warmup_entropy_weight * entropy_loss
            self.v449_router_warmup_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            params: list[nn.Parameter] = []
            params.extend([p for p in self.v14_stage_expert_routers.parameters() if p.requires_grad])
            params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
            grad_norm = torch.nn.utils.clip_grad_norm_(params, self.v449_router_warmup_grad_clip)
            self.v449_router_warmup_optimizer.step()
            self.v449_router_warmup_steps += 1

        return {
            "stream_v449_router_warmup": 1.0,
            "v449_router_warmup_skipped": 0.0,
            "v449_router_warmup_loss": float(loss.detach().cpu()),
            "v449_router_warmup_entropy_loss": float(entropy_loss.detach().cpu()),
            "v449_router_warmup_grad_norm": float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm),
            "v449_router_warmup_quality": float(quality) if quality is not None else 0.0,
            "v449_router_warmup_max_weight": float(torch.stack(max_weights).mean().detach().cpu()) if max_weights else 0.0,
            "v449_router_warmup_steps": float(self.v449_router_warmup_steps),
            "v449_router_warmup_total_skipped": float(self.v449_router_warmup_skipped),
        }

    def _v441_update_feedback_credit(self, feedback_diag: dict[str, float]) -> dict[str, float]:
        if not self.v441_feedback_credit_enabled:
            return {"stream_v441_feedback_credit": 0.0}
        score_gain = float(feedback_diag.get("v63_post_feedback_adapted_score", 0.0)) - float(
            feedback_diag.get("v63_post_feedback_base_score", 0.0)
        )
        count_stability = float(feedback_diag.get("v63_post_feedback_count_stability", 1.0))
        teacher_bonus = self.v442_teacher_consistency_weight * (
            float(feedback_diag.get("v442_teacher_consistency", 0.5)) - 0.5
        )
        reward = math.tanh(
            self.v441_credit_reward_scale * (score_gain + 0.02 * (count_stability - 1.0) + teacher_bonus)
        )
        momentum = max(0.0, min(1.0, self.v441_credit_momentum))
        clip = max(1e-6, self.v441_credit_clip)
        credit_values: list[float] = []
        for key, alpha in self.v14_stage_router_alpha.items():
            bank = self.v15_stage_banks.get(key, [])
            if not bank or not torch.is_tensor(alpha) or alpha.numel() == 0:
                continue
            n = min(len(bank), int(alpha.numel()))
            weights = alpha[:n].detach().float()
            weights = weights / weights.sum().clamp_min(1e-6)
            uniform = 1.0 / max(n, 1)
            for item, weight in zip(bank[:n], weights):
                old_credit = float(item.get("feedback_credit", 0.0))
                target_credit = reward * (float(weight.item()) - uniform)
                new_credit = (1.0 - momentum) * old_credit + momentum * target_credit
                item["feedback_credit"] = max(-clip, min(clip, new_credit))
                credit_values.append(float(item["feedback_credit"]))
        self.v441_credit_update_count += 1
        self.v441_credit_reward_sum += reward
        return {
            "stream_v441_feedback_credit": 1.0,
            "v441_credit_reward": float(reward),
            "v441_credit_mean": float(sum(credit_values) / max(len(credit_values), 1)),
            "v441_credit_abs_mean": float(sum(abs(value) for value in credit_values) / max(len(credit_values), 1)),
            "v441_credit_updates": float(self.v441_credit_update_count),
        }

    def _v270_online_router_update(
        self,
        base_pred: dict[str, torch.Tensor],
        pred: dict[str, torch.Tensor],
        feedback_diag: dict[str, float],
    ) -> dict[str, float]:
        if self._v441_stage_bank_frozen() or not self.v270_online_router_train_enabled or self.v270_online_router_optimizer is None:
            return {"stream_v270_online_router_train": 0.0}
        if self.step % self.v270_online_router_update_every != 0:
            self.v270_online_router_skipped += 1
            return {
                "stream_v270_online_router_train": 1.0,
                "v270_router_update_skipped": 1.0,
                "v270_router_steps": float(self.v270_online_router_steps),
                "v270_router_skipped": float(self.v270_online_router_skipped),
            }
        quality = float(feedback_diag.get("v63_post_feedback_quality", self._prediction_quality(pred.get("scores", torch.empty(0)))))
        if quality < self.v270_online_router_min_quality:
            self.v270_online_router_skipped += 1
            return {
                "stream_v270_online_router_train": 1.0,
                "v270_router_update_skipped": 1.0,
                "v270_router_quality": quality,
                "v270_router_steps": float(self.v270_online_router_steps),
                "v270_router_skipped": float(self.v270_online_router_skipped),
            }

        losses: list[torch.Tensor] = []
        policy_losses: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        reward = float(feedback_diag.get("v63_post_feedback_adapted_score", self._mean_score_for_feedback(pred))) - float(
            feedback_diag.get("v63_post_feedback_base_score", self._mean_score_for_feedback(base_pred))
        )
        policy_reward = math.tanh(reward * self.v270_online_router_reward_scale)
        with torch.enable_grad():
            for key in self.V13_FEATURE_KEYS:
                bank = self.v15_stage_banks.get(key, [])
                q = self.v15_last_stage_q.get(key)
                if not bank or not torch.is_tensor(q):
                    continue
                n = min(len(bank), int(self.v15_stage_max_experts.get(key, len(bank))))
                if n <= 1:
                    continue
                learned_logits = torch.stack(
                    [
                        self.v14_stage_expert_routers[key](self._expert_pair_input_for_bank(q.detach(), item, bank)).squeeze()
                        for item in bank[:n]
                    ]
                )
                log_alpha = torch.log_softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
                target = self._v270_router_target_for_bank(key, q, bank, n).detach()
                stage_alpha = torch.softmax(learned_logits / max(self.v4_temperature, 1e-4), dim=0)
                entropy = -(stage_alpha * stage_alpha.clamp_min(1e-8).log()).sum()
                losses.append(torch.nn.functional.kl_div(log_alpha, target, reduction="sum"))
                if self.v270_online_router_policy_weight > 0.0 and abs(policy_reward) > 1e-6:
                    current_policy_ce = -(stage_alpha.detach() * log_alpha).sum()
                    policy_losses.append(policy_reward * current_policy_ce)
                entropies.append((entropy - self.v270_online_router_target_entropy) ** 2)
            if not losses:
                self.v270_online_router_skipped += 1
                return {
                    "stream_v270_online_router_train": 1.0,
                    "v270_router_update_skipped": 1.0,
                    "v270_router_quality": quality,
                    "v270_router_steps": float(self.v270_online_router_steps),
                    "v270_router_skipped": float(self.v270_online_router_skipped),
                }
            loss = torch.stack(losses).mean()
            policy_loss = torch.zeros((), dtype=loss.dtype, device=loss.device)
            if policy_losses:
                policy_loss = torch.stack(policy_losses).mean()
                loss = loss + self.v270_online_router_policy_weight * policy_loss
            if entropies:
                loss = loss + self.v270_online_router_entropy_weight * torch.stack(entropies).mean()
            if abs(reward) > 1e-8:
                loss = loss * max(0.2, 1.0 - self.v270_online_router_reward_weight * max(-1.0, min(1.0, reward)))
            self.v270_online_router_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            params = []
            params.extend([p for p in self.v14_stage_expert_routers.parameters() if p.requires_grad])
            params.extend([p for p in self.v13_stage_router.parameters() if p.requires_grad])
            grad_norm = torch.nn.utils.clip_grad_norm_(params, self.v270_online_router_grad_clip)
            self.v270_online_router_optimizer.step()
            self.v270_online_router_steps += 1
        return {
            "stream_v270_online_router_train": 1.0,
            "v270_router_update_skipped": 0.0,
            "v270_router_loss": float(loss.detach().cpu()),
            "v270_router_grad_norm": float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm),
            "v270_router_quality": quality,
            "v270_router_reward": float(reward),
            "v270_router_policy_reward": float(policy_reward),
            "v270_router_policy_loss": float(policy_loss.detach().cpu()),
            "v270_router_steps": float(self.v270_online_router_steps),
            "v270_router_skipped": float(self.v270_online_router_skipped),
        }

    def _apply_post_adapt_stage_feedback(self, base_pred: dict[str, torch.Tensor], pred: dict[str, torch.Tensor]) -> dict[str, float]:
        pending = self._paper_pending_bank_update
        self._paper_pending_bank_update = None
        if pending is not None and not self._v441_stage_bank_frozen():
            stage_queries, source_quality = pending
            for key, q in stage_queries.items():
                bank = self.v15_stage_banks.setdefault(key, [])
                max_experts = max(1, int(self.v15_stage_max_experts.get(key, 5)))
                self._upsert_stage_bank(key, bank, q, source_quality, max_experts)
        if not self.v63_quality_feedback_enabled or self._v441_stage_bank_frozen():
            return {"stream_v63_quality_feedback": 0.0}
        quality, diag = self._adapted_quality_feedback(base_pred, pred)
        for key, alpha in self.v14_stage_router_alpha.items():
            q = self.v15_last_stage_q.get(key)
            if torch.is_tensor(q) and torch.is_tensor(alpha) and alpha.numel() > 0:
                self._apply_stage_expert_feedback(
                    key,
                    q,
                    alpha,
                    quality,
                    count_usage=False,
                    momentum=max(0.0, self.v63_post_feedback_momentum),
                )
        credit_diag = self._v441_update_feedback_credit(diag)
        return {"stream_v63_quality_feedback": 1.0, **diag, **credit_diag}

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:  # type: ignore[override]
        defer_write = self.paper_test_then_update and not self.v227_warmup_phase
        self._paper_route_read_only = defer_write
        q = self._v13_router_input(z)
        self.v13_last_route_q = q.detach()
        self.v445_last_route_quality = float(quality)
        self.v13_last_stage_gates = {key: torch.ones((), device=self.device) for key in self.V13_FEATURE_KEYS}
        stage_alphas: dict[str, torch.Tensor] = {}
        self.v14_stage_router_anchor_alpha = {}
        created = 0
        replaced = 0
        for key in self.V13_FEATURE_KEYS:
            bank = self.v15_stage_banks.setdefault(key, [])
            max_experts = max(1, int(self.v15_stage_max_experts.get(key, 2)))
            stage_q = self._stage_query(key, q)
            self.v15_last_stage_q[key] = stage_q.detach()
            if (
                bank
                and len(bank) < min(self.v15_stage_min_experts, max_experts)
                and quality >= self.v4_min_quality
                and self._warmup_growth_allowed(bank, max_experts)
                and not defer_write
            ):
                item = self._new_stage_expert_item(key, stage_q, quality, len(bank))
                bank.append(item)
                created += 1
            base_alpha, c, r = self._upsert_stage_bank(key, bank, stage_q, quality, max_experts)
            created += c
            replaced += r
            if torch.is_tensor(base_alpha) and base_alpha.numel() > 0:
                anchor = base_alpha.to(self.device).float()
                anchor = anchor / anchor.sum().clamp_min(1e-6)
                self.v14_stage_router_anchor_alpha[key] = anchor.detach()
            stage_alpha = self._stage_router_alpha_for_bank(key, stage_q, base_alpha, bank)
            stage_alphas[key] = stage_alpha
            if not self._v441_stage_bank_frozen() and not defer_write:
                self._apply_stage_expert_feedback(key, stage_q, stage_alpha, quality)

        self.v14_stage_router_alpha = stage_alphas
        non_empty = [alpha for alpha in stage_alphas.values() if alpha.numel()]
        if non_empty:
            max_len = max(int(alpha.numel()) for alpha in non_empty)
            padded = []
            for alpha in non_empty:
                if alpha.numel() < max_len:
                    alpha = torch.cat((alpha, torch.zeros(max_len - alpha.numel(), device=self.device)))
                padded.append(alpha)
            alpha_mean = torch.stack(padded).mean(dim=0)
            alpha_mean = alpha_mean / alpha_mean.sum().clamp_min(1e-6)
        else:
            alpha_mean = torch.zeros(0, device=self.device)

        stage_raw = self.v13_stage_router(q)
        for key, raw in zip(self.V13_FEATURE_KEYS, stage_raw):
            self.v13_last_stage_gates[key] = (1.0 + self.v13_stage_gate_strength * torch.tanh(raw)).clamp(0.6, 1.4)

        self.v4_cumulative_created += created
        self.v4_cumulative_replaced += replaced

        def _entropy(alpha: torch.Tensor) -> float:
            return float(-(alpha * alpha.clamp_min(1e-8).log()).sum().detach().cpu()) if alpha.numel() else 0.0

        stage_max_values = [
            float(alpha.max().detach().cpu())
            for alpha in stage_alphas.values()
            if torch.is_tensor(alpha) and alpha.numel()
        ]
        stage_conf_mean = sum(stage_max_values) / max(len(stage_max_values), 1)
        stage_conf_max = max(stage_max_values, default=0.0)
        mean_alpha_conf = float(alpha_mean.max().detach().cpu()) if alpha_mean.numel() else 0.0
        if self.v15_conf_mode == "stage_max":
            fused_conf = stage_conf_max
        elif self.v15_conf_mode == "stage_mean_max":
            fused_conf = stage_conf_mean
        else:
            fused_conf = mean_alpha_conf
        fused_conf = min(max(float(fused_conf) * self.v15_conf_gain, self.v15_conf_floor), self.v15_conf_cap)

        diag = {
            "stream_v15_module_expert_banks": 1.0,
            "stream_v14_stage_specific_router": 1.0,
            "v14_router_blend": float(max(0.0, min(1.0, self.v14_router_blend))),
            "v14_router_depth": float(getattr(self, "v14_router_depth", 1)),
            "v13_router_source_image": 1.0 if self.v13_router_source.lower() == "image" else 0.0,
            "v13_router_source_hybrid": 1.0 if self.v13_router_source.lower() == "hybrid" else 0.0,
            "v13_router_source_prompt": 1.0 if "prompt" in self.v13_router_source.lower() else 0.0,
            "v13_router_depth": float(self.v13_router_depth),
            "global_active_experts": float(self._total_active_experts()),
            "local_active_experts": 0.0,
            "total_active_experts": float(self._total_active_experts()),
            "cumulative_created_experts": float(self.v4_cumulative_created),
            "cumulative_replaced_experts": float(self.v4_cumulative_replaced),
            "fused_router_conf": float(fused_conf),
            "v15_conf_mode_stage_mean_max": 1.0 if self.v15_conf_mode == "stage_mean_max" else 0.0,
            "v15_stage_conf_mean": float(stage_conf_mean),
            "v15_stage_conf_max": float(stage_conf_max),
            "v15_mean_alpha_conf": float(mean_alpha_conf),
            "v15_conf_gain": float(self.v15_conf_gain),
            "v15_conf_floor": float(self.v15_conf_floor),
            "v23_feedback_prior_enabled": 1.0 if self.v23_feedback_prior_enabled else 0.0,
            "v23_prior_gap": float(self.v23_last_prior_gap),
            "v23_prototype_jitter": float(self.v23_prototype_jitter),
            "stream_v48_prefill_enabled": 1.0 if self.v48_prefill_enabled else 0.0,
            "v48_prefill_created": float(self.v48_prefill_created),
            "v48_low_usage_replaced": float(self.v48_low_usage_replaced),
            "v74_low_usage_replace_max": float(self.v74_low_usage_replace_max),
            "v48_creation_tau": float(self.v48_creation_tau if self.v48_creation_tau > 0 else self.v4_tau_new),
            "stream_v67_online_expand_enabled": 1.0 if self.v67_online_expand_enabled else 0.0,
            "v67_online_expand_created": float(self.v67_online_expand_created),
            "stream_v99_candidate_pool_enabled": 1.0 if self.v99_candidate_pool_enabled else 0.0,
            "v99_candidate_seen": float(self.v99_candidate_seen),
            "v99_candidate_promoted": float(self.v99_candidate_promoted),
            "v99_candidate_replaced": float(self.v99_candidate_replaced),
            "v99_candidate_pool_size": float(sum(len(pool) for pool in self.v99_candidate_pools.values())),
            "stream_v288_candidate_force_replace": 1.0 if self.v288_candidate_force_replace_enabled else 0.0,
            "v288_candidate_fail_quality": float(self.v288_candidate_fail_quality),
            "v288_candidate_fail_min_hits": float(self.v288_candidate_fail_min_hits),
            "v288_candidate_fail_max_activations": float(self.v288_candidate_fail_max_activations),
            "v288_candidate_insert_blocked": float(self.v288_candidate_insert_blocked),
            "v288_candidate_force_replaced": float(self.v288_candidate_force_replaced),
            "v288_candidate_force_no_slot": float(self.v288_candidate_force_no_slot),
            "stream_v116_quality_write_gate_enabled": 1.0 if self.v116_quality_write_gate_enabled else 0.0,
            "v116_write_min_quality": float(self.v116_write_min_quality),
            "v116_write_skipped_quality": float(self.v116_write_skipped_quality),
            "v116_write_skipped_empty_bank": float(self.v116_write_skipped_empty_bank),
            "stream_v227_protect_warmup_experts": 1.0 if self.v227_protect_warmup_experts else 0.0,
            "v227_warmup_replace_quality_gap": float(self.v227_warmup_replace_quality_gap),
            "v227_warmup_experts_created": float(self.v227_warmup_experts_created),
            "v227_checkpoint_experts_loaded": float(self.v227_checkpoint_experts_loaded),
            "v227_warmup_replace_blocked": float(self.v227_warmup_replace_blocked),
            "v281_warmup_extra_cap": float(self.v281_warmup_extra_cap),
            "v281_warmup_extra_skipped": float(self.v281_warmup_extra_skipped),
            "v227_warmup_active_experts": float(
                sum(
                    1
                    for bank in self.v15_stage_banks.values()
                    for item in bank
                    if str(item.get("origin", "")).startswith("warmup") or bool(item.get("warmup_protected", False))
                )
            ),
            "stream_v232_copy_nearest_coeffs": 1.0 if self.v232_copy_nearest_coeffs_enabled else 0.0,
            "v232_new_coeff_blend": float(self.v232_new_coeff_blend),
            "v232_coeff_copies": float(self.v232_coeff_copies),
            "stream_v233_online_candidates_only": 1.0 if self.v233_online_candidates_only else 0.0,
            "v233_warmup_candidate_suppressed": float(self.v233_warmup_candidate_suppressed),
            "stream_v236_candidate_pool_online_only": 1.0 if self.v236_candidate_pool_online_only else 0.0,
            "v236_warmup_direct_inserted": float(self.v236_warmup_direct_inserted),
            "stream_v237_periodic_online_candidate": 1.0 if self.v237_periodic_online_candidate_enabled else 0.0,
            "v237_periodic_candidate_calls": float(self.v237_periodic_candidate_calls),
            "stream_v254_quality_router_topk_enabled": 1.0 if self.v254_quality_router_topk_enabled else 0.0,
            "v254_dynamic_topk": float(self.v254_dynamic_topk_sum / max(self.v254_dynamic_topk_count, 1)),
            "stream_v440_router_guard": 1.0 if self.v440_router_guard_enabled else 0.0,
            "v440_router_guard_trust": float(self.v440_router_guard_trust_sum / max(self.v440_router_guard_count, 1)),
            "v440_router_guard_topk": float(self.v440_router_guard_topk_sum / max(self.v440_router_guard_count, 1)),
            "stream_v441_uniform_static_alpha": 1.0 if self.v441_uniform_static_alpha_enabled else 0.0,
            "stream_v441_freeze_stage_bank": 1.0 if self._v441_stage_bank_frozen() else 0.0,
            "stream_v441_feedback_credit": 1.0 if self.v441_feedback_credit_enabled else 0.0,
            "v441_credit_reward": float(self.v441_credit_reward_sum / max(self.v441_credit_update_count, 1)),
            "v441_credit_updates": float(self.v441_credit_update_count),
            "stream_v442_teacher_consistency_feedback": 1.0 if self.v442_teacher_consistency_feedback_enabled else 0.0,
            "stream_v442_prototype_guard_fallback": 1.0 if self.v442_prototype_guard_fallback_enabled else 0.0,
            "stream_v445_selective_static_anchor": 1.0 if self.v445_selective_static_anchor_enabled else 0.0,
            "stream_v448_stage_static_anchor": 1.0 if self.v448_stage_static_anchor_enabled else 0.0,
            "v448_stage_static_strength": float(
                self.v448_stage_static_strength_sum / max(self.v448_stage_static_strength_count, 1)
            ),
            "stream_v449_router_warmup": 1.0 if self.v449_router_warmup_enabled else 0.0,
            "v449_router_warmup_steps": float(self.v449_router_warmup_steps),
            "v449_router_warmup_total_skipped": float(self.v449_router_warmup_skipped),
            "v445_selective_static_weight": float(
                self.v445_selective_static_weight_sum / max(self.v445_selective_static_count, 1)
            ),
            "v445_selective_static_trust": float(
                self.v445_selective_static_trust_sum / max(self.v445_selective_static_count, 1)
            ),
            "v445_selective_static_quality": float(
                self.v445_selective_static_quality_sum / max(self.v445_selective_static_count, 1)
            ),
            "router_entropy": _entropy(alpha_mean),
            "router_effective_experts": float(1.0 / alpha_mean.square().sum().clamp_min(1e-6).detach().cpu()) if alpha_mean.numel() else 0.0,
            "v15_encoder_active_experts": float(len(self.v15_stage_banks.get("encoder", []))),
            "v15_decoder_active_experts": float(len(self.v15_stage_banks.get("decoder", []))),
            "v15_class_active_experts": float(len(self.v15_stage_banks.get("class", []))),
            "v15_box_active_experts": float(len(self.v15_stage_banks.get("box", []))),
            "v14_alpha_encoder_entropy": _entropy(stage_alphas.get("encoder", torch.zeros(0, device=self.device))),
            "v14_alpha_decoder_entropy": _entropy(stage_alphas.get("decoder", torch.zeros(0, device=self.device))),
            "v14_alpha_class_entropy": _entropy(stage_alphas.get("class", torch.zeros(0, device=self.device))),
            "v14_alpha_box_entropy": _entropy(stage_alphas.get("box", torch.zeros(0, device=self.device))),
            "v14_alpha_encoder_max": float(stage_alphas.get("encoder", torch.zeros(0, device=self.device)).max().detach().cpu()) if stage_alphas.get("encoder", torch.zeros(0, device=self.device)).numel() else 0.0,
            "v14_alpha_decoder_max": float(stage_alphas.get("decoder", torch.zeros(0, device=self.device)).max().detach().cpu()) if stage_alphas.get("decoder", torch.zeros(0, device=self.device)).numel() else 0.0,
            "v14_alpha_class_max": float(stage_alphas.get("class", torch.zeros(0, device=self.device)).max().detach().cpu()) if stage_alphas.get("class", torch.zeros(0, device=self.device)).numel() else 0.0,
            "v14_alpha_box_max": float(stage_alphas.get("box", torch.zeros(0, device=self.device)).max().detach().cpu()) if stage_alphas.get("box", torch.zeros(0, device=self.device)).numel() else 0.0,
            "scene_factor": 1.0,
        }
        if all(alpha.numel() for alpha in stage_alphas.values()):
            max_len = max(int(alpha.numel()) for alpha in stage_alphas.values())

            def _pad_alpha(alpha: torch.Tensor) -> torch.Tensor:
                alpha = alpha.to(self.device).float()
                if alpha.numel() < max_len:
                    alpha = torch.cat((alpha, torch.zeros(max_len - alpha.numel(), device=self.device)))
                return alpha

            encoder_alpha = _pad_alpha(stage_alphas["encoder"])
            decoder_alpha = _pad_alpha(stage_alphas["decoder"])
            class_alpha = _pad_alpha(stage_alphas["class"])
            box_alpha = _pad_alpha(stage_alphas["box"])
            diag["v14_stage_alpha_l1_gap"] = float(
                (
                    (encoder_alpha - decoder_alpha).abs().mean()
                    + (class_alpha - box_alpha).abs().mean()
                ).detach().cpu()
            )
        else:
            diag["v14_stage_alpha_l1_gap"] = 0.0
        self.v4_last_router_strength = float(diag["fused_router_conf"])
        if defer_write:
            self._paper_pending_bank_update = ({key: value.detach().clone()
                                                for key, value in self.v15_last_stage_q.items()
                                                if torch.is_tensor(value)}, float(quality))
        self._paper_route_read_only = False
        return alpha_mean, created, replaced, diag

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        out: dict[str, torch.Tensor] = {}
        for key in self.V13_FEATURE_KEYS:
            bank = self.v15_stage_banks.get(key, [])
            stage_alpha = self.v14_stage_router_alpha.get(key)
            if not bank or not torch.is_tensor(stage_alpha) or stage_alpha.numel() == 0:
                out[key] = torch.zeros((), dtype=torch.float32, device=self.device)
                continue
            n = min(len(bank), int(stage_alpha.numel()))
            weights = stage_alpha[:n].to(self.device).float()
            weights = weights / weights.sum().clamp_min(1e-6)
            value = torch.zeros((), dtype=torch.float32, device=self.device)
            for weight, item in zip(weights, bank[:n]):
                coeffs = item.get("coeffs") or {}
                value = value + weight * float(coeffs.get(key, 0.0))
            gate = self.v13_last_stage_gates.get(key)
            if torch.is_tensor(gate):
                value = value * gate.to(self.device)
            out[key] = value
        return out

    def stream_v6_state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        state = super().stream_v6_state_dict()
        state["v15_stage_banks"] = self.v15_stage_banks
        return state

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:  # type: ignore[override]
        result = super().load_stream_v6_state_dict(payload)
        state = payload.get("stream_v6_state", payload)
        if "v15_stage_banks" in state:
            loaded_banks = {}
            for key, value in state["v15_stage_banks"].items():
                bank = self._bank_to_device(value)
                max_experts = max(1, int(self.v15_stage_max_experts.get(key, len(bank) or 1)))
                if len(bank) > max_experts:
                    bank = sorted(
                        bank,
                        key=lambda item: (
                            float(item.get("router_calls", item.get("calls", 0.0))),
                            float(item.get("reliability", 0.0)),
                            float(item.get("update_count", 0.0)),
                        ),
                        reverse=True,
                    )[:max_experts]
                for item in bank:
                    if "origin" not in item:
                        item["origin"] = "warmup_checkpoint"
                    if self.v227_protect_warmup_experts:
                        item["warmup_protected"] = True
                    self.v227_checkpoint_experts_loaded += 1
                loaded_banks[key] = bank
            self.v15_stage_banks = loaded_banks
        return result


class HFRTDetrV2StreamV446(HFRTDetrV2StreamV15):
    """stream_v446: single-pass stage routing.

    The historical v444/v15 path first runs the frozen detector to collect
    pre-FFN feedback and then runs a second adapted forward. This variant
    computes the stage router inside the FFN hook from the current module input,
    so the same forward both observes feedback and applies the stage expert.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        super().__init__(model_id, device, args)
        self.v446_singlepass_quality = float(getattr(args, "stream_v446_singlepass_quality", 0.50))
        self.v446_initial_route_conf = float(getattr(args, "stream_v446_initial_route_conf", 0.34))
        self.v446_feedback_momentum = float(getattr(args, "stream_v446_feedback_momentum", 0.03))
        self.v446_image_query_blend = float(getattr(args, "stream_v446_image_query_blend", 0.0))
        self.v446_singlepass_active = False
        self.v446_stage_initialized: set[str] = set()
        self.v446_created = 0
        self.v446_replaced = 0
        self.v446_route_calls = 0

    def _v446_stage_query_from_input(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.detach().float()
        stats = torch.stack((x.mean(), x.std(unbiased=False), x.abs().mean(), x.abs().amax())).to(self.device)
        feat = torch.zeros(16, dtype=torch.float32, device=self.device)
        stage_index = {name: idx for idx, name in enumerate(self.V13_FEATURE_KEYS)}.get(key, 0)
        feat[stage_index * 4 : stage_index * 4 + 4] = stats
        feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        feat = feat / feat.abs().amax().clamp_min(1.0)
        feat = torch.nn.functional.normalize(feat, dim=0)
        blend = max(0.0, min(1.0, self.v446_image_query_blend))
        if blend > 0.0:
            image_q = self._stage_query(key, self._v13_image_embedding())
            feat = torch.nn.functional.normalize((1.0 - blend) * feat + blend * image_q, dim=0)
        return feat

    def _v446_update_route_conf(self) -> None:
        max_values = [
            float(alpha.max().detach().cpu())
            for alpha in self.v14_stage_router_alpha.values()
            if torch.is_tensor(alpha) and alpha.numel()
        ]
        if max_values:
            self.v5_route_conf = max(
                1e-6,
                min(1.0, sum(max_values) / max(len(max_values), 1)),
            )

    def _v446_ensure_stage_route(self, key: str, tensor: torch.Tensor) -> None:
        if not self.v446_singlepass_active or key not in self.V13_FEATURE_KEYS:
            return
        if key in self.v446_stage_initialized:
            return
        q = self._v446_stage_query_from_input(key, tensor)
        self.v15_last_stage_q[key] = q.detach()
        bank = self.v15_stage_banks.setdefault(key, [])
        max_experts = max(1, int(self.v15_stage_max_experts.get(key, 2)))
        base_alpha, created, replaced = self._upsert_stage_bank(
            key,
            bank,
            q,
            self.v446_singlepass_quality,
            max_experts,
        )
        stage_alpha = self._stage_router_alpha_for_bank(key, q, base_alpha, bank)
        self.v14_stage_router_alpha[key] = stage_alpha
        if torch.is_tensor(base_alpha) and base_alpha.numel():
            anchor = base_alpha.to(self.device).float()
            self.v14_stage_router_anchor_alpha[key] = (anchor / anchor.sum().clamp_min(1e-6)).detach()
        if stage_alpha.numel() and not self._v441_stage_bank_frozen():
            self._apply_stage_expert_feedback(
                key,
                q,
                stage_alpha,
                self.v446_singlepass_quality,
                momentum=max(0.0, self.v446_feedback_momentum),
            )
        stage_raw = self.v13_stage_router(q)
        for stage_key, raw in zip(self.V13_FEATURE_KEYS, stage_raw):
            self.v13_last_stage_gates[stage_key] = (1.0 + self.v13_stage_gate_strength * torch.tanh(raw)).clamp(0.6, 1.4)
        self.v446_created += created
        self.v446_replaced += replaced
        self.v446_route_calls += 1
        self.v446_stage_initialized.add(key)
        self._v446_update_route_conf()

    def _linear_delta_hook(self, module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor, kind: str) -> torch.Tensor:
        if self.v446_singlepass_active and inputs and torch.is_tensor(inputs[0]):
            self._v446_ensure_stage_route(kind, inputs[0])
        return super()._linear_delta_hook(module, inputs, output, kind)

    def _v446_route_override(self) -> tuple[torch.Tensor, int, int, dict[str, float]]:
        stage_alphas = {
            key: alpha
            for key, alpha in self.v14_stage_router_alpha.items()
            if torch.is_tensor(alpha) and alpha.numel()
        }
        if stage_alphas:
            max_len = max(int(alpha.numel()) for alpha in stage_alphas.values())
            padded = []
            for alpha in stage_alphas.values():
                alpha = alpha.to(self.device).float()
                if alpha.numel() < max_len:
                    alpha = torch.cat((alpha, torch.zeros(max_len - alpha.numel(), device=self.device)))
                padded.append(alpha / alpha.sum().clamp_min(1e-6))
            alpha_mean = torch.stack(padded).mean(dim=0)
            alpha_mean = alpha_mean / alpha_mean.sum().clamp_min(1e-6)
        else:
            alpha_mean = torch.zeros(0, dtype=torch.float32, device=self.device)

        def _entropy(alpha: torch.Tensor) -> float:
            return float(-(alpha * alpha.clamp_min(1e-8).log()).sum().detach().cpu()) if alpha.numel() else 0.0

        diag = {
            "stream_v446_singlepass_router": 1.0,
            "stream_v15_module_expert_banks": 1.0,
            "stream_v14_stage_specific_router": 1.0,
            "v446_singlepass_route_calls": float(self.v446_route_calls),
            "v446_singlepass_initial_route_conf": float(self.v446_initial_route_conf),
            "v446_singlepass_quality": float(self.v446_singlepass_quality),
            "v446_image_query_blend": float(self.v446_image_query_blend),
            "v446_stage_initialized": float(len(self.v446_stage_initialized)),
            "global_active_experts": float(self._total_active_experts()),
            "local_active_experts": 0.0,
            "total_active_experts": float(self._total_active_experts()),
            "cumulative_created_experts": float(self.v4_cumulative_created + self.v446_created),
            "cumulative_replaced_experts": float(self.v4_cumulative_replaced + self.v446_replaced),
            "fused_router_conf": float(alpha_mean.max().detach().cpu()) if alpha_mean.numel() else float(self.v5_route_conf),
            "router_entropy": _entropy(alpha_mean),
            "router_effective_experts": float(1.0 / alpha_mean.square().sum().clamp_min(1e-6).detach().cpu()) if alpha_mean.numel() else 0.0,
            "v15_encoder_active_experts": float(len(self.v15_stage_banks.get("encoder", []))),
            "v15_decoder_active_experts": float(len(self.v15_stage_banks.get("decoder", []))),
            "v15_class_active_experts": float(len(self.v15_stage_banks.get("class", []))),
            "v15_box_active_experts": float(len(self.v15_stage_banks.get("box", []))),
            "stream_v99_candidate_pool_enabled": 1.0 if self.v99_candidate_pool_enabled else 0.0,
            "v99_candidate_seen": float(self.v99_candidate_seen),
            "v99_candidate_promoted": float(self.v99_candidate_promoted),
            "v99_candidate_replaced": float(self.v99_candidate_replaced),
            "v99_candidate_pool_size": float(sum(len(pool) for pool in self.v99_candidate_pools.values())),
            "stream_v288_candidate_force_replace": 1.0 if self.v288_candidate_force_replace_enabled else 0.0,
            "v288_candidate_fail_quality": float(self.v288_candidate_fail_quality),
            "v288_candidate_fail_min_hits": float(self.v288_candidate_fail_min_hits),
            "v288_candidate_fail_max_activations": float(self.v288_candidate_fail_max_activations),
            "v288_candidate_insert_blocked": float(self.v288_candidate_insert_blocked),
            "v288_candidate_force_replaced": float(self.v288_candidate_force_replaced),
            "v288_candidate_force_no_slot": float(self.v288_candidate_force_no_slot),
            "stream_v116_quality_write_gate_enabled": 1.0 if self.v116_quality_write_gate_enabled else 0.0,
            "v116_write_min_quality": float(self.v116_write_min_quality),
            "v116_write_skipped_quality": float(self.v116_write_skipped_quality),
            "v116_write_skipped_empty_bank": float(self.v116_write_skipped_empty_bank),
            "stream_v227_protect_warmup_experts": 1.0 if self.v227_protect_warmup_experts else 0.0,
            "v227_warmup_replace_quality_gap": float(self.v227_warmup_replace_quality_gap),
            "v227_warmup_replace_blocked": float(self.v227_warmup_replace_blocked),
            "v227_warmup_active_experts": float(
                sum(
                    1
                    for stage_bank in self.v15_stage_banks.values()
                    for item in stage_bank
                    if str(item.get("origin", "")).startswith("warmup") or bool(item.get("warmup_protected", False))
                )
            ),
            "stream_v237_periodic_online_candidate": 1.0 if self.v237_periodic_online_candidate_enabled else 0.0,
            "v237_periodic_candidate_calls": float(self.v237_periodic_candidate_calls),
            "scene_factor": 1.0,
        }
        for key in self.V13_FEATURE_KEYS:
            alpha = self.v14_stage_router_alpha.get(key, torch.zeros(0, device=self.device))
            diag[f"v14_alpha_{key}_entropy"] = _entropy(alpha)
            diag[f"v14_alpha_{key}_max"] = float(alpha.max().detach().cpu()) if torch.is_tensor(alpha) and alpha.numel() else 0.0
        return alpha_mean, self.v446_created, self.v446_replaced, diag

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:  # type: ignore[override]
        self.step += 1
        self._reset_v5_diag()
        self._reset_v6_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        self.v13_last_image_vector = self._compute_v13_image_vector(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        self.v14_stage_router_alpha = {key: torch.zeros(0, device=self.device) for key in self.V13_FEATURE_KEYS}
        self.v14_stage_router_anchor_alpha = {}
        self.v13_last_stage_gates = {key: torch.ones((), device=self.device) for key in self.V13_FEATURE_KEYS}
        self.v446_stage_initialized = set()
        self.v446_created = 0
        self.v446_replaced = 0
        self.v446_route_calls = 0
        self.v5_route_conf = max(1e-6, min(1.0, self.v446_initial_route_conf))
        self.v5_scene_factor = 1.0

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        self.v446_singlepass_active = True
        outputs = self.model(**inputs)
        self.v446_singlepass_active = False
        self.v6_hooks_enabled = False

        base_pred = self._postprocess_and_map(outputs, width, height, threshold)
        self._set_v20_v6_runtime(base_pred["scores"])
        route_override = self._v446_route_override()
        self.v6_router_alpha = route_override[0].detach()
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", self.v5_route_conf))
        self.v5_scene_factor = 1.0

        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        post_feedback_diag = self._apply_post_adapt_stage_feedback(base_pred, pred)
        online_router_diag = self._v270_online_router_update(base_pred, pred, post_feedback_diag)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **self.v5_diag,
            **self.v6_diag,
            **post_feedback_diag,
            **online_router_diag,
            "stream_v446_singlepass_router": 1.0,
            "stream_v6_eftp_mlp_weight_delta": 1.0,
            "v20_runtime_trainable_delta_scale": self.v20_runtime_trainable_delta_scale,
            "v20_runtime_box_weight_scale": self.v20_runtime_box_weight_scale,
        }
        return pred


class HFRTDetrV2StreamV447(HFRTDetrV2StreamV446):
    """stream_v447: single-pass routing plus low-frequency online router update."""

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        setattr(args, "stream_v270_online_router_train_enabled", True)
        if not hasattr(args, "stream_v270_online_router_lr") or float(args.stream_v270_online_router_lr) == 1e-6:
            setattr(args, "stream_v270_online_router_lr", 5e-7)
        if not hasattr(args, "stream_v270_online_router_update_every") or int(args.stream_v270_online_router_update_every) == 5:
            setattr(args, "stream_v270_online_router_update_every", 8)
        if not hasattr(args, "stream_v270_online_router_min_quality") or float(args.stream_v270_online_router_min_quality) == 0.20:
            setattr(args, "stream_v270_online_router_min_quality", 0.28)
        super().__init__(model_id, device, args)


class HFRTDetrV2StreamV7(HFRTDetrV2StreamV6):
    """stream_v7: stream_v6 plus stage-aware feedback router calibration.

    The current image uses a fixed router mixture. After prediction, detection
    quality proxies update each routed expert's encoder/decoder/class/box
    reliability, so the next image receives a calibrated stage-wise mixture.
    """

    STAGE_KEYS = ("encoder", "decoder", "class", "box")

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        self.v7_feedback_enabled = bool(getattr(args, "stream_v7_feedback_enabled", True))
        self.v7_feedback_strength = float(getattr(args, "stream_v7_feedback_strength", 0.35))
        self.v7_feedback_momentum = float(getattr(args, "stream_v7_feedback_momentum", 0.85))
        self.v7_feedback_min = float(getattr(args, "stream_v7_feedback_min", 0.55))
        self.v7_feedback_max = float(getattr(args, "stream_v7_feedback_max", 1.45))
        self.v7_count_target = float(getattr(args, "stream_v7_count_target", 1.25))
        self.v7_count_penalty = float(getattr(args, "stream_v7_count_penalty", 0.20))
        self.v7_score_gain = float(getattr(args, "stream_v7_score_gain", 1.0))
        self.v7_encoder_feedback_gain = float(getattr(args, "stream_v7_encoder_feedback_gain", 0.8))
        self.v7_decoder_feedback_gain = float(getattr(args, "stream_v7_decoder_feedback_gain", 1.0))
        self.v7_class_feedback_gain = float(getattr(args, "stream_v7_class_feedback_gain", 1.1))
        self.v7_box_feedback_gain = float(getattr(args, "stream_v7_box_feedback_gain", 1.0))
        self.v7_threshold_feedback_enabled = bool(getattr(args, "stream_v7_threshold_feedback_enabled", True))
        self.v7_threshold_feedback_strength = float(getattr(args, "stream_v7_threshold_feedback_strength", 0.08))
        self.v7_threshold_feedback_momentum = float(getattr(args, "stream_v7_threshold_feedback_momentum", 0.90))
        self.v7_threshold_feedback_min = float(getattr(args, "stream_v7_threshold_feedback_min", 0.96))
        self.v7_threshold_feedback_max = float(getattr(args, "stream_v7_threshold_feedback_max", 1.08))
        self.v7_scene_threshold_feedback: dict[str, float] = {}
        self.v7_last_feedback = {
            "router_feedback_reward": 0.0,
            "router_feedback_count_penalty": 0.0,
            "router_feedback_quality_delta": 0.0,
            "encoder_feedback_mean": 1.0,
            "decoder_feedback_mean": 1.0,
            "class_feedback_mean": 1.0,
            "box_feedback_mean": 1.0,
        }
        super().__init__(model_id, device, args)

    def _v7_scene_threshold_multiplier(self) -> float:
        if not self.v7_threshold_feedback_enabled:
            return 1.0
        return float(self.v7_scene_threshold_feedback.get(str(self.v4_current_scene), 1.0))

    def _new_expert_item(self, z: torch.Tensor, quality: float) -> dict[str, Any]:
        item = super()._new_expert_item(z, quality)
        item["stage_feedback"] = {key: 1.0 for key in self.STAGE_KEYS}
        item["feedback_score"] = 0.0
        return item

    def _ensure_stage_feedback(self, item: dict[str, Any]) -> dict[str, float]:
        feedback = item.get("stage_feedback")
        if not isinstance(feedback, dict):
            feedback = {}
        for key in self.STAGE_KEYS:
            feedback[key] = float(feedback.get(key, 1.0))
        item["stage_feedback"] = feedback
        item.setdefault("feedback_score", 0.0)
        return feedback

    def _routed_items(self, alpha: torch.Tensor) -> list[tuple[dict[str, Any], float]]:
        items = list(self.global_bank) + list(self.local_banks.get(self.v4_current_scene, []))
        if not items or alpha.numel() == 0:
            return []
        n = min(len(items), int(alpha.numel()))
        weights = alpha[:n].float()
        weights = weights / weights.sum().clamp_min(1e-6)
        return [(item, float(weight.item())) for item, weight in zip(items[:n], weights)]

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, float]:
        routed = self._routed_items(alpha)
        if not routed:
            return {key: 0.0 for key in self.STAGE_KEYS}
        out = {key: 0.0 for key in self.STAGE_KEYS}
        for item, weight in routed:
            coeffs = item.get("coeffs") or {}
            feedback = self._ensure_stage_feedback(item)
            for key in out:
                out[key] += weight * float(coeffs.get(key, 0.0)) * float(feedback.get(key, 1.0))
        return out

    def _stage_feedback_gains(self) -> dict[str, float]:
        return {
            "encoder": self.v7_encoder_feedback_gain,
            "decoder": self.v7_decoder_feedback_gain,
            "class": self.v7_class_feedback_gain,
            "box": self.v7_box_feedback_gain,
        }

    def _stage_activity(self) -> dict[str, float]:
        values = {
            "encoder": float(self.v6_diag.get("v6_encoder_weight_delta_norm", 0.0)),
            "decoder": float(self.v6_diag.get("v6_decoder_weight_delta_norm", 0.0)),
            "class": float(self.v6_diag.get("v6_class_weight_delta_norm", 0.0)),
            "box": float(self.v6_diag.get("v6_box_weight_delta_norm", 0.0)),
        }
        total = sum(max(value, 0.0) for value in values.values())
        if total <= 1e-8:
            return {key: 1.0 for key in self.STAGE_KEYS}
        return {key: 0.5 + 0.5 * max(value, 0.0) / total for key, value in values.items()}

    @staticmethod
    def _top_score_quality(scores: torch.Tensor, limit: int = 20) -> float:
        if scores.numel() == 0:
            return 0.0
        k = min(int(limit), int(scores.numel()))
        return float(scores.float().topk(k).values.mean().item())

    def _update_router_feedback(
        self,
        alpha: torch.Tensor,
        base_pred: dict[str, torch.Tensor],
        adapted_pred: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        if not self.v7_feedback_enabled:
            return dict(self.v7_last_feedback)
        routed = self._routed_items(alpha)
        if not routed:
            return dict(self.v7_last_feedback)

        base_quality = self._prediction_quality(base_pred["scores"])
        adapted_quality = self._prediction_quality(adapted_pred["scores"])
        base_top_quality = self._top_score_quality(base_pred["scores"])
        adapted_top_quality = self._top_score_quality(adapted_pred["scores"])
        base_count = float(base_pred["scores"].numel())
        adapted_count = float(adapted_pred["scores"].numel())
        count_ratio = adapted_count / max(base_count, 1.0)
        count_penalty = max(0.0, count_ratio - self.v7_count_target) * self.v7_count_penalty
        quality_delta = (adapted_top_quality - base_top_quality) * self.v7_score_gain
        all_quality_delta = adapted_quality - base_quality
        max_box_diff = float(adapted_pred.get("diagnostics", {}).get("max_box_diff", 0.0)) if isinstance(adapted_pred.get("diagnostics"), dict) else 0.0
        box_stability = 0.01 if 0.0 < max_box_diff <= 0.002 else -0.01 if max_box_diff > 0.004 else 0.0
        stage_rewards = {
            "encoder": 0.5 * quality_delta + 0.2 * all_quality_delta - 0.25 * count_penalty,
            "decoder": quality_delta + 0.2 * all_quality_delta - 0.50 * count_penalty,
            "class": quality_delta + 0.2 * all_quality_delta - 1.00 * count_penalty,
            "box": quality_delta + box_stability - 0.25 * count_penalty,
        }
        reward = max(-1.0, min(1.0, sum(stage_rewards.values()) / max(len(stage_rewards), 1)))
        momentum = max(0.0, min(0.999, self.v7_feedback_momentum))
        gains = self._stage_feedback_gains()
        activity = self._stage_activity()

        feedback_sums = {key: 0.0 for key in self.STAGE_KEYS}
        weight_sum = 0.0
        for item, weight in routed:
            feedback = self._ensure_stage_feedback(item)
            effective_lr = (1.0 - momentum) * max(weight, 0.0)
            for key in self.STAGE_KEYS:
                stage_reward = max(-1.0, min(1.0, stage_rewards[key]))
                target = 1.0 + self.v7_feedback_strength * stage_reward * gains[key] * activity[key]
                target = max(self.v7_feedback_min, min(self.v7_feedback_max, target))
                feedback[key] = (1.0 - effective_lr) * float(feedback.get(key, 1.0)) + effective_lr * target
                feedback_sums[key] += weight * feedback[key]
            item["feedback_score"] = (1.0 - effective_lr) * float(item.get("feedback_score", 0.0)) + effective_lr * reward
            item["reliability"] = max(
                0.05,
                min(1.5, float(item.get("reliability", 0.5)) + 0.05 * effective_lr * reward),
            )
            weight_sum += weight

        denom = max(weight_sum, 1e-6)
        self.v7_last_feedback = {
            "router_feedback_reward": float(reward),
            "router_feedback_count_penalty": float(count_penalty),
            "router_feedback_quality_delta": float(quality_delta),
            "router_feedback_all_quality_delta": float(all_quality_delta),
            "router_feedback_box_stability": float(box_stability),
            "encoder_feedback_mean": feedback_sums["encoder"] / denom,
            "decoder_feedback_mean": feedback_sums["decoder"] / denom,
            "class_feedback_mean": feedback_sums["class"] / denom,
            "box_feedback_mean": feedback_sums["box"] / denom,
        }
        if self.v7_threshold_feedback_enabled:
            scene = str(self.v4_current_scene)
            old = float(self.v7_scene_threshold_feedback.get(scene, 1.0))
            target = 1.0 + self.v7_threshold_feedback_strength * max(-1.0, min(1.0, count_penalty - quality_delta))
            target = max(self.v7_threshold_feedback_min, min(self.v7_threshold_feedback_max, target))
            tm = max(0.0, min(0.999, self.v7_threshold_feedback_momentum))
            new = tm * old + (1.0 - tm) * target
            self.v7_scene_threshold_feedback[scene] = new
            self.v7_last_feedback["threshold_feedback_multiplier"] = float(new)
        else:
            self.v7_last_feedback["threshold_feedback_multiplier"] = 1.0
        return dict(self.v7_last_feedback)

    def prepare_stream_v6_route(
        self,
        image: Image.Image,
        threshold: float,
        update_bank: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float], Any]:
        inputs, meta, preprocess_diag, route_override = super().prepare_stream_v6_route(image, threshold, update_bank)
        self._v7_last_base_pred = meta.get("base_pred", _empty_prediction())
        return inputs, meta, preprocess_diag, route_override

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:  # type: ignore[override]
        self.step += 1
        self._reset_v5_diag()
        self._reset_v6_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        base_outputs = self.model(**inputs)
        base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        self.v6_router_alpha = route_override[0].detach()
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v6_hooks_enabled = False

        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            self.v6_hooks_enabled = True
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
            self.v6_hooks_enabled = False
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        feedback_diag = self._update_router_feedback(route_override[0], base_pred, pred)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            **self.v5_diag,
            **self.v6_diag,
            **feedback_diag,
            "stream_v6_eftp_mlp_weight_delta": 1.0,
            "stream_v7_feedback_router": 1.0,
        }
        return pred


class HFRTDetrV2StreamV8(HFRTDetrV2StreamV7):
    """stream_v8: trainable feedback router over encoder/decoder/head states.

    V7 used hand-written quality feedback. V8 keeps the same dynamic expert
    bank, but learns a compact router from frozen-detector drift statistics,
    encoder/decoder/class/box pre-FFN activation statistics, and previous
    stage feedback. The learned router reweights active experts and stage
    gates before the local MLP weight-delta experts are applied.
    """

    V8_FEATURE_KEYS = ("encoder", "decoder", "class", "box")

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        self.v8_router_enabled = bool(getattr(args, "stream_v8_router_enabled", True))
        self.v8_router_hidden = int(getattr(args, "stream_v8_router_hidden", 64))
        self.v8_router_blend = float(getattr(args, "stream_v8_router_blend", 0.55))
        self.v8_stage_gate_strength = float(getattr(args, "stream_v8_stage_gate_strength", 0.25))
        self.v8_query_delta_scale = float(getattr(args, "stream_v8_query_delta_scale", 0.25))
        self.v8_feedback_memory_momentum = float(getattr(args, "stream_v8_feedback_memory_momentum", 0.90))
        self.v8_feature_capture_enabled = False
        self.v8_feature_sums: dict[str, torch.Tensor] = {}
        self.v8_feature_counts: dict[str, float] = {}
        self.v8_last_feature_vector = torch.zeros(16)
        self.v8_last_stage_gates: dict[str, torch.Tensor] = {}
        self.v8_scene_feedback_memory: dict[str, torch.Tensor] = {}
        super().__init__(model_id, device, args)
        input_dim = 16 + 16 + 4
        self.v8_router = nn.Sequential(
            nn.Linear(input_dim, self.v8_router_hidden),
            nn.GELU(),
            nn.LayerNorm(self.v8_router_hidden),
            nn.Linear(self.v8_router_hidden, 16 + len(self.V8_FEATURE_KEYS)),
        ).to(self.device)
        # Start from V7-like behavior; warm-up decides whether to deviate.
        for module in self.v8_router.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-4)
                nn.init.zeros_(module.bias)
        self._v8_feature_handles = []
        self._register_v8_feature_hooks()

    def stream_v6_trainable_parameters(self) -> list[nn.Parameter]:  # type: ignore[override]
        params = super().stream_v6_trainable_parameters()
        if self.v8_router_enabled:
            params.extend([p for p in self.v8_router.parameters() if p.requires_grad])
        return params

    def stream_v6_state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        state = super().stream_v6_state_dict()
        state["v8_router"] = self.v8_router.state_dict()
        state["v8_scene_feedback_memory"] = self.v8_scene_feedback_memory
        return state

    def load_stream_v6_state_dict(self, payload: dict[str, Any]) -> dict[str, int]:  # type: ignore[override]
        result = super().load_stream_v6_state_dict(payload)
        state = payload.get("stream_v6_state", payload)
        missing = result.get("missing", 0)
        unexpected = result.get("unexpected", 0)
        if "v8_router" in state:
            router_result = self.v8_router.load_state_dict(state["v8_router"], strict=False)
            missing += len(router_result.missing_keys)
            unexpected += len(router_result.unexpected_keys)
        memory = state.get("v8_scene_feedback_memory", {})
        if isinstance(memory, dict):
            self.v8_scene_feedback_memory = {
                str(key): value.to(self.device) if torch.is_tensor(value) else torch.tensor(value, dtype=torch.float32, device=self.device)
                for key, value in memory.items()
            }
        return {"missing": missing, "unexpected": unexpected}

    def _reset_v8_feature_stats(self) -> None:
        self.v8_feature_sums = {key: torch.zeros(4, device=self.device) for key in self.V8_FEATURE_KEYS}
        self.v8_feature_counts = {key: 0.0 for key in self.V8_FEATURE_KEYS}
        self.v8_last_feature_vector = torch.zeros(16, device=self.device)

    def _v8_feature_hook(self, module: torch.nn.Module, inputs: tuple[Any, ...], output: Any, kind: str) -> None:
        if not self.v8_feature_capture_enabled or not inputs or not torch.is_tensor(inputs[0]):
            return
        x = inputs[0].detach().float()
        if x.numel() == 0:
            return
        stats = torch.stack(
            (
                x.mean(),
                x.std(unbiased=False),
                x.abs().mean(),
                x.detach().abs().amax(),
            )
        ).to(self.device)
        self.v8_feature_sums[kind] = self.v8_feature_sums.get(kind, torch.zeros(4, device=self.device)) + stats
        self.v8_feature_counts[kind] = float(self.v8_feature_counts.get(kind, 0.0)) + 1.0

    def _register_v8_feature_hooks(self) -> None:
        for _key, (kind, module) in self.v6_hook_specs.items():
            if kind not in self.V8_FEATURE_KEYS:
                continue
            self._v8_feature_handles.append(
                module.register_forward_hook(
                    lambda m, inp, out, hook_kind=kind: self._v8_feature_hook(m, inp, out, hook_kind)
                )
            )

    def _finalize_v8_feature_vector(self) -> torch.Tensor:
        chunks = []
        for key in self.V8_FEATURE_KEYS:
            count = max(float(self.v8_feature_counts.get(key, 0.0)), 1.0)
            chunks.append(self.v8_feature_sums.get(key, torch.zeros(4, device=self.device)) / count)
        feat = torch.cat(chunks).float()
        feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        feat = feat / feat.abs().amax().clamp_min(1.0)
        self.v8_last_feature_vector = feat.detach()
        return feat

    def _v8_feedback_vector(self) -> torch.Tensor:
        scene = str(getattr(self, "v4_current_scene", "generic"))
        if scene not in self.v8_scene_feedback_memory:
            self.v8_scene_feedback_memory[scene] = torch.ones(4, device=self.device)
        return self.v8_scene_feedback_memory[scene].to(self.device).float()

    def _v8_router_input(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(self.device).float()
        if z.numel() < 16:
            z = torch.cat((z, torch.zeros(16 - z.numel(), device=self.device)))
        elif z.numel() > 16:
            z = z[:16]
        return torch.cat((z, self.v8_last_feature_vector.to(self.device), self._v8_feedback_vector()), dim=0)

    def _v8_ordered_items(self) -> list[dict[str, Any]]:
        return list(self.global_bank) + list(self.local_banks.get(self.v4_current_scene, []))

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:  # type: ignore[override]
        alpha, created, replaced, diag = super()._route_scene_aware(z, quality)
        self.v8_last_stage_gates = {key: torch.ones((), device=self.device) for key in self.V8_FEATURE_KEYS}
        if not self.v8_router_enabled or alpha.numel() == 0:
            diag.update({"stream_v8_feedback_router": 0.0, "v8_router_blend": 0.0})
            return alpha, created, replaced, diag

        router_out = self.v8_router(self._v8_router_input(z))
        query_delta = torch.tanh(router_out[:16]) * self.v8_query_delta_scale
        stage_raw = router_out[16 : 16 + len(self.V8_FEATURE_KEYS)]
        for key, raw in zip(self.V8_FEATURE_KEYS, stage_raw):
            self.v8_last_stage_gates[key] = (1.0 + self.v8_stage_gate_strength * torch.tanh(raw)).clamp(0.5, 1.5)

        items = self._v8_ordered_items()
        n = min(len(items), int(alpha.numel()))
        if n <= 0:
            return alpha, created, replaced, diag
        q = torch.nn.functional.normalize((z.to(self.device).float()[:16] + query_delta), dim=0)
        sims = []
        for item in items[:n]:
            proto = item.get("prototype")
            if not torch.is_tensor(proto):
                proto = torch.zeros_like(q)
            proto = proto.to(self.device).float()
            if proto.numel() < 16:
                proto = torch.cat((proto, torch.zeros(16 - proto.numel(), device=self.device)))
            elif proto.numel() > 16:
                proto = proto[:16]
            sims.append(torch.dot(q, torch.nn.functional.normalize(proto, dim=0)))
        learned_alpha = torch.softmax(torch.stack(sims) / max(self.v4_temperature, 1e-4), dim=0)
        base_alpha = alpha[:n].to(self.device).float()
        base_alpha = base_alpha / base_alpha.sum().clamp_min(1e-6)
        blend = max(0.0, min(1.0, self.v8_router_blend))
        mixed = (1.0 - blend) * base_alpha + blend * learned_alpha
        mixed = mixed / mixed.sum().clamp_min(1e-6)
        if alpha.numel() > n:
            alpha = torch.cat((mixed, alpha[n:].to(self.device).float()))
            alpha = alpha / alpha.sum().clamp_min(1e-6)
        else:
            alpha = mixed
        diag.update(
            {
                "stream_v8_feedback_router": 1.0,
                "v8_router_blend": float(blend),
                "v8_query_delta_norm": float(query_delta.detach().norm().cpu()),
                "v8_encoder_gate": float(self.v8_last_stage_gates["encoder"].detach().cpu()),
                "v8_decoder_gate": float(self.v8_last_stage_gates["decoder"].detach().cpu()),
                "v8_class_gate": float(self.v8_last_stage_gates["class"].detach().cpu()),
                "v8_box_gate": float(self.v8_last_stage_gates["box"].detach().cpu()),
            }
        )
        return alpha, created, replaced, diag

    def _mixed_coeffs(self, alpha: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        items = self._v8_ordered_items()
        if not items or alpha.numel() == 0:
            return {key: torch.zeros((), device=self.device) for key in self.V8_FEATURE_KEYS}
        n = min(len(items), int(alpha.numel()))
        weights = alpha[:n].to(self.device).float()
        weights = weights / weights.sum().clamp_min(1e-6)
        out = {key: torch.zeros((), device=self.device) for key in self.V8_FEATURE_KEYS}
        for w, item in zip(weights, items[:n]):
            coeffs = item.get("coeffs") or {}
            feedback = self._ensure_stage_feedback(item)
            for key in out:
                gate = self.v8_last_stage_gates.get(key, torch.ones((), device=self.device))
                out[key] = out[key] + w * float(coeffs.get(key, 0.0)) * float(feedback.get(key, 1.0)) * gate.to(self.device)
        return out

    def _capture_base_outputs(self, inputs: dict[str, torch.Tensor]) -> Any:
        self._reset_v8_feature_stats()
        self.v8_feature_capture_enabled = True
        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = False
        outputs = self.model(**inputs)
        self.v8_feature_capture_enabled = False
        self._finalize_v8_feature_vector()
        return outputs

    def prepare_stream_v6_route(
        self,
        image: Image.Image,
        threshold: float,
        update_bank: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float], Any]:
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            base_outputs = self._capture_base_outputs(inputs)
            base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
            z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
            quality = self._prediction_quality(base_pred["scores"])
        if update_bank:
            route_override = self._route_scene_aware(z, quality)
        else:
            route_override = (self.v6_router_alpha, 0, 0, {})
        self.v6_router_alpha = route_override[0]
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0)) if len(route_override) == 4 else 0.0
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].detach().max().cpu()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0)) if len(route_override) == 4 else 1.0
        return inputs, {"width": width, "height": height, "base_pred": base_pred}, preprocess_diag, route_override

    @torch.no_grad()
    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:  # type: ignore[override]
        self.step += 1
        self._reset_v5_diag()
        self._reset_v6_diag()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image, preprocess_diag = self._preprocess_image(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        base_outputs = self._capture_base_outputs(inputs)
        base_pred = self._postprocess_and_map(base_outputs, width, height, threshold)
        z = self._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])
        quality = self._prediction_quality(base_pred["scores"])
        route_override = self._route_scene_aware(z, quality)
        self.v6_router_alpha = route_override[0]
        self.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))
        if self.v5_route_conf <= 0:
            self.v5_route_conf = float(route_override[0].detach().max().cpu()) if route_override[0].numel() else 0.0
        self.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))

        self.v5_hooks_enabled = False
        self.v6_hooks_enabled = True
        outputs = self.model(**inputs)
        self.v6_hooks_enabled = False

        encoder_diag = {"external_encoder_enabled": 0.0}
        if self.encoder_strength > 0:
            encoder_outputs, encoder_diag = self._adapt_encoder_outputs(outputs, route_override[0], base_pred)
            self.v6_hooks_enabled = True
            outputs = self.model(
                pixel_values=inputs["pixel_values"],
                pixel_mask=inputs.get("pixel_mask"),
                encoder_outputs=encoder_outputs,
            )
            self.v6_hooks_enabled = False
        pred = self._adapt_pre_postprocess(outputs, width, height, threshold, base_pred, route_override)
        feedback_diag = self._update_router_feedback(route_override[0], base_pred, pred)
        self._update_v8_feedback_memory(feedback_diag)
        pred["diagnostics"] = {
            **pred.get("diagnostics", {}),
            **preprocess_diag,
            **encoder_diag,
            **self.v5_diag,
            **self.v6_diag,
            **feedback_diag,
            "stream_v6_eftp_mlp_weight_delta": 1.0,
            "stream_v7_feedback_router": 1.0,
            "stream_v8_feedback_router": 1.0,
        }
        return pred

    def _update_v8_feedback_memory(self, feedback_diag: dict[str, float]) -> None:
        scene = str(getattr(self, "v4_current_scene", "generic"))
        old = self._v8_feedback_vector()
        values = torch.tensor(
            [
                float(feedback_diag.get("encoder_feedback_mean", 1.0)),
                float(feedback_diag.get("decoder_feedback_mean", 1.0)),
                float(feedback_diag.get("class_feedback_mean", 1.0)),
                float(feedback_diag.get("box_feedback_mean", 1.0)),
            ],
            dtype=torch.float32,
            device=self.device,
        ).clamp(0.5, 1.5)
        momentum = max(0.0, min(0.999, self.v8_feedback_memory_momentum))
        self.v8_scene_feedback_memory[scene] = momentum * old + (1.0 - momentum) * values


class HFRTDetrV2StreamV9(HFRTDetrV2StreamV8):
    """stream_v9: EFTP-style direct router for local-global FFN delta merging.

    V8 learned a feature-conditioned query offset and then routed by prototype
    similarity. EFTP's router directly predicts the expert mixture used for MLP
    parameter merging. V9 keeps the same dynamic expert bank and trainable local
    FFN deltas, but interprets the router's first expert logits as direct
    mixture weights. This makes the router trainable through the teacher-student
    warm-up loss without relying on hand-written prototype similarity alone.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        self.v9_direct_router_enabled = bool(getattr(args, "stream_v9_direct_router_enabled", True))
        self.v9_router_blend = float(getattr(args, "stream_v9_router_blend", getattr(args, "stream_v8_router_blend", 0.70)))
        self.v9_router_temperature = float(getattr(args, "stream_v9_router_temperature", getattr(args, "stream_v4_router_temperature", 0.26)))
        super().__init__(model_id, device, args)

    def _route_scene_aware(self, z: torch.Tensor, quality: float) -> tuple[torch.Tensor, int, int, dict[str, float]]:  # type: ignore[override]
        alpha, created, replaced, diag = super()._route_scene_aware(z, quality)
        if not self.v9_direct_router_enabled or not self.v8_router_enabled or alpha.numel() == 0:
            diag.update({"stream_v9_direct_router": 0.0})
            return alpha, created, replaced, diag

        router_out = self.v8_router(self._v8_router_input(z))
        items = self._v8_ordered_items()
        n = min(len(items), int(alpha.numel()), 16)
        if n <= 0:
            diag.update({"stream_v9_direct_router": 0.0})
            return alpha, created, replaced, diag

        direct_alpha = torch.softmax(router_out[:n] / max(self.v9_router_temperature, 1e-4), dim=0)
        base_alpha = alpha[:n].to(self.device).float()
        base_alpha = base_alpha / base_alpha.sum().clamp_min(1e-6)
        blend = max(0.0, min(1.0, self.v9_router_blend))
        mixed = (1.0 - blend) * base_alpha + blend * direct_alpha
        mixed = mixed / mixed.sum().clamp_min(1e-6)
        if alpha.numel() > n:
            tail = alpha[n:].to(self.device).float()
            alpha = torch.cat((mixed, tail))
            alpha = alpha / alpha.sum().clamp_min(1e-6)
        else:
            alpha = mixed

        stage_raw = router_out[16 : 16 + len(self.V8_FEATURE_KEYS)]
        self.v8_last_stage_gates = {}
        for key, raw in zip(self.V8_FEATURE_KEYS, stage_raw):
            self.v8_last_stage_gates[key] = (1.0 + self.v8_stage_gate_strength * torch.tanh(raw)).clamp(0.5, 1.5)
        entropy = -(alpha * alpha.clamp_min(1e-8).log()).sum()
        diag.update(
            {
                "stream_v9_direct_router": 1.0,
                "v9_router_blend": float(blend),
                "v9_router_entropy": float(entropy.detach().cpu()),
                "v9_router_max_weight": float(alpha.detach().max().cpu()),
                "v9_active_routed_experts": float(n),
            }
        )
        return alpha, created, replaced, diag


class HFRTDetrV2StreamV10(HFRTDetrV2StreamV8):
    """stream_v10: full-FFN local deltas with stable V8 feedback routing.

    This branch uses full-FFN trainable local deltas and the V8 feedback
    router as a conservative stage/Knowledge calibration layer. Knowledge
    replacement is controlled by stream_v4_* replacement guards.
    """

    pass


class HFRTDetrV2StreamV11(HFRTDetrV2StreamV10):
    """stream_v11: EFTP-inspired frequency prompt preprocessing.

    V11 keeps the V10 full-FFN local MLP delta path, but replaces the purely
    sharpness/contrast input tweak with a bounded high-frequency prompt. The
    detector still receives one image tensor through the frozen HF processor;
    the prompt is a conservative image-space proxy for EFTP's frequency visual
    prompt and is disabled by setting stream_v11_frequency_strength to 0.
    """

    def __init__(self, model_id: str, device: torch.device, args: argparse.Namespace) -> None:
        self.v11_frequency_strength = float(getattr(args, "stream_v11_frequency_strength", 0.18))
        self.v11_frequency_radius = float(getattr(args, "stream_v11_frequency_radius", 1.15))
        self.v11_edge_strength = float(getattr(args, "stream_v11_edge_strength", 0.08))
        self.v11_dark_boost = float(getattr(args, "stream_v11_dark_boost", 0.55))
        self.v11_max_blend = float(getattr(args, "stream_v11_max_blend", 0.22))
        super().__init__(model_id, device, args)

    def _preprocess_image(self, image: Image.Image) -> tuple[Image.Image, dict[str, float]]:  # type: ignore[override]
        processed, diag = super()._preprocess_image(image)
        if self.v11_frequency_strength <= 0:
            diag.update({"stream_v11_frequency_prompt": 0.0})
            return processed, diag

        gray = processed.convert("L")
        edge_mean = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]) / 255.0
        dark_weight = float(diag.get("input_dark_weight_mean", 0.0))
        blend = self.v11_frequency_strength * (1.0 + self.v11_dark_boost * dark_weight + self.v11_edge_strength * edge_mean)
        blend = max(0.0, min(self.v11_max_blend, blend))

        blurred = processed.filter(ImageFilter.GaussianBlur(radius=max(self.v11_frequency_radius, 0.1)))
        high = ImageChops.subtract(processed, blurred, scale=2.0, offset=128)
        high = ImageEnhance.Contrast(high).enhance(1.0 + self.v11_edge_strength)
        prompt = Image.blend(processed, high, blend)
        prompt = Image.blend(processed, prompt.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3)), 0.35)
        diag.update(
            {
                "stream_v11_frequency_prompt": 1.0,
                "v11_frequency_blend": blend,
                "v11_edge_mean": edge_mean,
            }
        )
        return prompt, diag


class RFDetr:
    def __init__(self, variant: str, device: torch.device) -> None:
        import rfdetr

        cls = {
            "nano": rfdetr.RFDETRNano,
            "small": rfdetr.RFDETRSmall,
            "medium": rfdetr.RFDETRMedium,
            "base": rfdetr.RFDETRBase,
            "large": rfdetr.RFDETRLarge,
        }.get(variant)
        if cls is None:
            raise ValueError(f"Unsupported RF-DETR variant: {variant}")
        self.model = cls()
        self.device = device

    def predict(self, image_path: Path, threshold: float) -> dict[str, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        detections = self.model.predict(str(image_path), threshold=threshold, include_source_image=False)
        scores, labels, boxes = [], [], []
        xyxy = getattr(detections, "xyxy", [])
        confidence = getattr(detections, "confidence", [])
        class_id = getattr(detections, "class_id", [])
        for box, score, label in zip(xyxy, confidence, class_id):
            mapped = COCO80_TO_BDD.get(int(label))
            if mapped is None:
                continue
            scores.append(torch.tensor(float(score)))
            labels.append(mapped)
            boxes.append(torch.tensor(box, dtype=torch.float32))
        if not scores:
            return _empty_prediction()
        return {
            "scores": torch.stack(scores),
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": _normalize_xyxy(torch.stack(boxes), width, height),
        }


def _build_detector(args: argparse.Namespace, device: torch.device):
    if args.detector != "rtdetrv2_stream_v15":
        raise ValueError(f"Unsupported detector: {args.detector}")
    return HFRTDetrV2StreamV15(args.model_id, device, args)

def _paper_eval_threshold(pred: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Filter recorded detections for metrics after the detector has updated."""
    if threshold <= 0.0 or not torch.is_tensor(pred.get("scores")):
        return pred
    keep = pred["scores"] >= threshold
    return {**pred, "scores": pred["scores"][keep],
            "labels": pred["labels"][keep], "boxes": pred["boxes"][keep]}


def _evaluate_ann(
    detector,
    ann_file: str,
    image_root: str,
    args: argparse.Namespace,
    device: torch.device,
    bucket: str = "",
    dimension: str = "",
) -> dict[str, Any]:
    dataset = CocoStyleDetectionDataset(ann_file, image_root, image_size=(int(args.image_size), int(args.image_size)))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_detection_batch)
    predictions, targets, diag_rows = [], [], []
    saved_predictions: list[dict[str, Any]] = []
    if hasattr(detector, "set_scene_context"):
        detector.set_scene_context(bucket, dimension)
    for index, batch in enumerate(loader, start=1):
        if args.max_images and index > int(args.max_images):
            break
        if device.type == "cuda" and not bool(getattr(args, "global_gpu_profile", False)):
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        file_name = batch["meta"][0]["file_name"]
        pred = detector.predict(Path(image_root) / file_name, float(args.threshold))
        pred = _paper_eval_threshold(pred, float(getattr(args, "paper_final_threshold", 0.0)))
        predictions.append(pred)
        targets.append(_labels_to_target(batch["labels"][0]))
        if bool(getattr(args, "save_predictions", False)):
            saved_predictions.append(
                {
                    "file_name": file_name,
                    "scores": [float(value) for value in pred["scores"].detach().cpu().tolist()],
                    "labels": [int(value) for value in pred["labels"].detach().cpu().tolist()],
                    "boxes": [
                        [float(value) for value in box]
                        for box in pred["boxes"].detach().cpu().tolist()
                    ],
                }
            )
        diag_rows.append(
            {
                "ms_img": (time.time() - started) * 1000.0,
                "GPU_MB": float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0,
                "reserved_MB": float(torch.cuda.max_memory_reserved(device) / (1024 * 1024)) if device.type == "cuda" else 0.0,
                "RAM_MB": _peak_rss_mb(),
                "detection_count": float(pred["scores"].numel()),
                **{f"diag_{key}": value for key, value in pred.get("diagnostics", {}).items()},
            }
        )
    metrics = evaluate_map_with_scale(
        predictions,
        targets,
        num_classes=10,
        image_size=(int(args.image_size), int(args.image_size)),
    )
    metrics.update(
        evaluate_detection_ece(
            predictions,
            targets,
            num_classes=10,
            iou_threshold=float(getattr(args, "ece_iou", 0.50)),
            num_bins=int(getattr(args, "ece_bins", 15)),
        )
    )
    if bool(getattr(args, "save_calibration_bins", False)):
        metrics["_calibration_bins"] = detection_calibration_bins(
            predictions,
            targets,
            num_classes=10,
            iou_threshold=float(getattr(args, "ece_iou", 0.50)),
            num_bins=int(getattr(args, "ece_bins", 15)),
        )
    if bool(getattr(args, "class_bucket_metrics", False)):
        metrics["_class_rows"] = evaluate_map_by_class(
            predictions,
            targets,
            num_classes=10,
            image_size=(int(args.image_size), int(args.image_size)),
            class_names=BDD_CLASS_NAMES,
        )
    result = {
        **metrics,
        "evaluated_images": len(targets),
        "GPU_MB": _mean(diag_rows, "GPU_MB"),
        "reserved_MB": _mean(diag_rows, "reserved_MB"),
        "RAM_MB": max((float(row.get("RAM_MB", 0.0)) for row in diag_rows), default=0.0),
        "ms_img": _mean(diag_rows, "ms_img"),
        "detection_count_avg": _mean(diag_rows, "detection_count"),
        "active_experts": _mean(diag_rows, "diag_active_experts"),
        "created_experts": max((float(row.get("diag_created_experts", 0.0)) for row in diag_rows), default=0.0),
        "replaced_experts": max((float(row.get("diag_replaced_experts", 0.0)) for row in diag_rows), default=0.0),
        "router_max_weight": _mean(diag_rows, "diag_router_max_weight"),
        "base_detection_count_avg": _mean(diag_rows, "diag_base_count"),
        "adapted_detection_count_avg": _mean(diag_rows, "diag_adapted_count"),
        "mean_score_diff": _mean(diag_rows, "diag_mean_score_diff"),
        "max_box_diff": _mean(diag_rows, "diag_max_box_diff"),
        "sparse_factor": _mean(diag_rows, "diag_sparse_factor"),
        "external_encoder_enabled": _mean(diag_rows, "diag_external_encoder_enabled"),
        "external_encoder_residual_norm": _mean(diag_rows, "diag_external_encoder_residual_norm"),
        "external_encoder_max_delta": _mean(diag_rows, "diag_external_encoder_max_delta"),
        "scene_quality": _mean(diag_rows, "diag_scene_quality"),
        "global_active_experts": _mean(diag_rows, "diag_global_active_experts"),
        "local_active_experts": _mean(diag_rows, "diag_local_active_experts"),
        "global_router_conf": _mean(diag_rows, "diag_global_router_conf"),
        "local_router_conf": _mean(diag_rows, "diag_local_router_conf"),
        "fused_router_conf": _mean(diag_rows, "diag_fused_router_conf"),
        "dynamic_global_weight": _mean(diag_rows, "diag_dynamic_global_weight"),
        "dynamic_local_weight": _mean(diag_rows, "diag_dynamic_local_weight"),
        "density_gate_enabled": _mean(diag_rows, "diag_density_gate_enabled"),
        "density_gate_norm": _mean(diag_rows, "diag_density_gate_norm"),
        "density_gate_quality": _mean(diag_rows, "diag_density_gate_quality"),
        "density_gate_bucket": _mean(diag_rows, "diag_density_gate_bucket"),
        "density_score_mul": _mean(diag_rows, "diag_density_score_mul"),
        "density_bias_mul": _mean(diag_rows, "diag_density_bias_mul"),
        "density_scene_box_mul": _mean(diag_rows, "diag_density_scene_box_mul"),
        "router_entropy": _mean(diag_rows, "diag_router_entropy"),
        "router_effective_experts": _mean(diag_rows, "diag_router_effective_experts"),
        "total_active_experts": _mean(diag_rows, "diag_total_active_experts"),
        "cumulative_created_experts": max((float(row.get("diag_cumulative_created_experts", 0.0)) for row in diag_rows), default=0.0),
        "cumulative_replaced_experts": max((float(row.get("diag_cumulative_replaced_experts", 0.0)) for row in diag_rows), default=0.0),
        "threshold_scale": _mean(diag_rows, "diag_threshold_scale"),
        "v170_recall_promotion_enabled": _mean(diag_rows, "diag_v170_recall_promotion_enabled"),
        "v170_candidate_count": _mean(diag_rows, "diag_v170_candidate_count"),
        "v170_promoted_count": _mean(diag_rows, "diag_v170_promoted_count"),
        "v170_candidate_threshold": _mean(diag_rows, "diag_v170_candidate_threshold"),
        "adapted_count_after_recall": _mean(diag_rows, "diag_adapted_count_after_recall"),
        "v183_quality_gate_enabled": _mean(diag_rows, "diag_v183_quality_gate_enabled"),
        "v183_quality_gate": _mean(diag_rows, "diag_v183_quality_gate"),
        "v183_box_quality_gate": _mean(diag_rows, "diag_v183_box_quality_gate"),
        "v183_threshold_quality_gate": _mean(diag_rows, "diag_v183_threshold_quality_gate"),
        "v346_query_score_gate_enabled": _mean(diag_rows, "diag_v346_query_score_gate_enabled"),
        "v346_query_score_gate_mean": _mean(diag_rows, "diag_v346_query_score_gate_mean"),
        "v349_score_mul_mean": _mean(diag_rows, "diag_v349_score_mul_mean"),
        "v349_small_query_ratio": _mean(diag_rows, "diag_v349_small_query_ratio"),
        "v187_source_anchor_merge_enabled": _mean(diag_rows, "diag_v187_source_anchor_merge_enabled"),
        "v187_anchor_score_updates": _mean(diag_rows, "diag_v187_anchor_score_updates"),
        "v187_anchor_box_updates": _mean(diag_rows, "diag_v187_anchor_box_updates"),
        "v187_anchor_added": _mean(diag_rows, "diag_v187_anchor_added"),
        "v190_source_primary_merge_enabled": _mean(diag_rows, "diag_v190_source_primary_merge_enabled"),
        "v190_adapt_added": _mean(diag_rows, "diag_v190_adapt_added"),
        "v216_count_guard_enabled": _mean(diag_rows, "diag_v216_count_guard_enabled"),
        "v216_pruned": _mean(diag_rows, "diag_v216_pruned"),
        "v216_count_ratio": _mean(diag_rows, "diag_v216_count_ratio"),
        "v216_score_gain": _mean(diag_rows, "diag_v216_score_gain"),
        "v5_encoder_ffn_delta_norm": _mean(diag_rows, "diag_v5_encoder_ffn_delta_norm"),
        "v5_decoder_ffn_delta_norm": _mean(diag_rows, "diag_v5_decoder_ffn_delta_norm"),
        "v5_class_head_delta_norm": _mean(diag_rows, "diag_v5_class_head_delta_norm"),
        "v5_box_head_delta_norm": _mean(diag_rows, "diag_v5_box_head_delta_norm"),
        "v5_encoder_ffn_hooks": _mean(diag_rows, "diag_v5_encoder_ffn_hooks"),
        "v5_decoder_ffn_hooks": _mean(diag_rows, "diag_v5_decoder_ffn_hooks"),
        "v5_class_head_hooks": _mean(diag_rows, "diag_v5_class_head_hooks"),
        "v5_box_head_hooks": _mean(diag_rows, "diag_v5_box_head_hooks"),
        "v6_encoder_weight_delta_norm": _mean(diag_rows, "diag_v6_encoder_weight_delta_norm"),
        "v6_decoder_weight_delta_norm": _mean(diag_rows, "diag_v6_decoder_weight_delta_norm"),
        "v6_class_weight_delta_norm": _mean(diag_rows, "diag_v6_class_weight_delta_norm"),
        "v6_box_weight_delta_norm": _mean(diag_rows, "diag_v6_box_weight_delta_norm"),
        "v6_linear_hooks": _mean(diag_rows, "diag_v6_linear_hooks"),
        "v6_mlp_weight_delta_expert": _mean(diag_rows, "diag_v6_mlp_weight_delta_expert"),
        "v6_trainable_delta_norm": _mean(diag_rows, "diag_v6_trainable_delta_norm"),
        "v6_trainable_params": _mean(diag_rows, "diag_v6_trainable_params"),
        "eftp_update_steps": max((float(row.get("diag_eftp_update_steps", 0.0)) for row in diag_rows), default=0.0),
        "eftp_skipped_updates": max((float(row.get("diag_eftp_skipped_updates", 0.0)) for row in diag_rows), default=0.0),
        "eftp_update_skip_rate": _mean(diag_rows, "diag_eftp_update_skipped"),
        "eftp_loss": _mean(diag_rows, "diag_eftp_loss"),
        "v20_runtime_trainable_delta_scale": _mean(diag_rows, "diag_v20_runtime_trainable_delta_scale"),
        "v20_runtime_box_weight_scale": _mean(diag_rows, "diag_v20_runtime_box_weight_scale"),
        "stream_v7_feedback_router": _mean(diag_rows, "diag_stream_v7_feedback_router"),
        "router_feedback_reward": _mean(diag_rows, "diag_router_feedback_reward"),
        "router_feedback_count_penalty": _mean(diag_rows, "diag_router_feedback_count_penalty"),
        "router_feedback_quality_delta": _mean(diag_rows, "diag_router_feedback_quality_delta"),
        "router_feedback_all_quality_delta": _mean(diag_rows, "diag_router_feedback_all_quality_delta"),
        "router_feedback_box_stability": _mean(diag_rows, "diag_router_feedback_box_stability"),
        "threshold_feedback_multiplier": _mean(diag_rows, "diag_threshold_feedback_multiplier"),
        "encoder_feedback_mean": _mean(diag_rows, "diag_encoder_feedback_mean"),
        "decoder_feedback_mean": _mean(diag_rows, "diag_decoder_feedback_mean"),
        "class_feedback_mean": _mean(diag_rows, "diag_class_feedback_mean"),
        "box_feedback_mean": _mean(diag_rows, "diag_box_feedback_mean"),
        "stream_v8_feedback_router": _mean(diag_rows, "diag_stream_v8_feedback_router"),
        "v8_router_blend": _mean(diag_rows, "diag_v8_router_blend"),
        "v8_query_delta_norm": _mean(diag_rows, "diag_v8_query_delta_norm"),
        "v8_encoder_gate": _mean(diag_rows, "diag_v8_encoder_gate"),
        "v8_decoder_gate": _mean(diag_rows, "diag_v8_decoder_gate"),
        "v8_class_gate": _mean(diag_rows, "diag_v8_class_gate"),
        "v8_box_gate": _mean(diag_rows, "diag_v8_box_gate"),
        "stream_v9_direct_router": _mean(diag_rows, "diag_stream_v9_direct_router"),
        "v9_router_blend": _mean(diag_rows, "diag_v9_router_blend"),
        "v9_router_entropy": _mean(diag_rows, "diag_v9_router_entropy"),
        "v9_router_max_weight": _mean(diag_rows, "diag_v9_router_max_weight"),
        "v9_active_routed_experts": _mean(diag_rows, "diag_v9_active_routed_experts"),
        "stream_v14_stage_specific_router": _mean(diag_rows, "diag_stream_v14_stage_specific_router"),
        "v14_router_blend": _mean(diag_rows, "diag_v14_router_blend"),
        "v14_alpha_encoder_entropy": _mean(diag_rows, "diag_v14_alpha_encoder_entropy"),
        "v14_alpha_decoder_entropy": _mean(diag_rows, "diag_v14_alpha_decoder_entropy"),
        "v14_alpha_class_entropy": _mean(diag_rows, "diag_v14_alpha_class_entropy"),
        "v14_alpha_box_entropy": _mean(diag_rows, "diag_v14_alpha_box_entropy"),
        "v14_alpha_encoder_max": _mean(diag_rows, "diag_v14_alpha_encoder_max"),
        "v14_alpha_decoder_max": _mean(diag_rows, "diag_v14_alpha_decoder_max"),
        "v14_alpha_class_max": _mean(diag_rows, "diag_v14_alpha_class_max"),
        "v14_alpha_box_max": _mean(diag_rows, "diag_v14_alpha_box_max"),
        "v14_stage_alpha_l1_gap": _mean(diag_rows, "diag_v14_stage_alpha_l1_gap"),
        "stream_v15_module_expert_banks": _mean(diag_rows, "diag_stream_v15_module_expert_banks"),
        "v15_encoder_active_experts": _mean(diag_rows, "diag_v15_encoder_active_experts"),
        "v15_decoder_active_experts": _mean(diag_rows, "diag_v15_decoder_active_experts"),
        "v15_class_active_experts": _mean(diag_rows, "diag_v15_class_active_experts"),
        "v15_box_active_experts": _mean(diag_rows, "diag_v15_box_active_experts"),
        "v15_stage_conf_mean": _mean(diag_rows, "diag_v15_stage_conf_mean"),
        "v15_stage_conf_max": _mean(diag_rows, "diag_v15_stage_conf_max"),
        "v15_mean_alpha_conf": _mean(diag_rows, "diag_v15_mean_alpha_conf"),
        "v15_conf_gain": _mean(diag_rows, "diag_v15_conf_gain"),
        "v15_conf_floor": _mean(diag_rows, "diag_v15_conf_floor"),
        "stream_v48_prefill_enabled": _mean(diag_rows, "diag_stream_v48_prefill_enabled"),
        "v48_prefill_created": max((float(row.get("diag_v48_prefill_created", 0.0)) for row in diag_rows), default=0.0),
        "v48_low_usage_replaced": max((float(row.get("diag_v48_low_usage_replaced", 0.0)) for row in diag_rows), default=0.0),
        "v48_creation_tau": _mean(diag_rows, "diag_v48_creation_tau"),
        "stream_v67_online_expand_enabled": _mean(diag_rows, "diag_stream_v67_online_expand_enabled"),
        "v67_online_expand_created": max((float(row.get("diag_v67_online_expand_created", 0.0)) for row in diag_rows), default=0.0),
        "stream_v99_candidate_pool_enabled": _mean(diag_rows, "diag_stream_v99_candidate_pool_enabled"),
        "v99_candidate_seen": max((float(row.get("diag_v99_candidate_seen", 0.0)) for row in diag_rows), default=0.0),
        "v99_candidate_promoted": max((float(row.get("diag_v99_candidate_promoted", 0.0)) for row in diag_rows), default=0.0),
        "v99_candidate_replaced": max((float(row.get("diag_v99_candidate_replaced", 0.0)) for row in diag_rows), default=0.0),
        "v99_candidate_pool_size": max((float(row.get("diag_v99_candidate_pool_size", 0.0)) for row in diag_rows), default=0.0),
        "stream_v288_candidate_force_replace": _mean(diag_rows, "diag_stream_v288_candidate_force_replace"),
        "v288_candidate_fail_quality": max((float(row.get("diag_v288_candidate_fail_quality", 0.0)) for row in diag_rows), default=0.0),
        "v288_candidate_fail_min_hits": max((float(row.get("diag_v288_candidate_fail_min_hits", 0.0)) for row in diag_rows), default=0.0),
        "v288_candidate_fail_max_activations": max((float(row.get("diag_v288_candidate_fail_max_activations", 0.0)) for row in diag_rows), default=0.0),
        "v288_candidate_insert_blocked": max((float(row.get("diag_v288_candidate_insert_blocked", 0.0)) for row in diag_rows), default=0.0),
        "v288_candidate_force_replaced": max((float(row.get("diag_v288_candidate_force_replaced", 0.0)) for row in diag_rows), default=0.0),
        "v288_candidate_force_no_slot": max((float(row.get("diag_v288_candidate_force_no_slot", 0.0)) for row in diag_rows), default=0.0),
        "stream_v116_quality_write_gate_enabled": _mean(diag_rows, "diag_stream_v116_quality_write_gate_enabled"),
        "v116_write_min_quality": _mean(diag_rows, "diag_v116_write_min_quality"),
        "v116_write_skipped_quality": max((float(row.get("diag_v116_write_skipped_quality", 0.0)) for row in diag_rows), default=0.0),
        "v116_write_skipped_empty_bank": max((float(row.get("diag_v116_write_skipped_empty_bank", 0.0)) for row in diag_rows), default=0.0),
        "stream_v227_protect_warmup_experts": _mean(diag_rows, "diag_stream_v227_protect_warmup_experts"),
        "v227_warmup_replace_quality_gap": _mean(diag_rows, "diag_v227_warmup_replace_quality_gap"),
        "v227_warmup_experts_created": max((float(row.get("diag_v227_warmup_experts_created", 0.0)) for row in diag_rows), default=0.0),
        "v227_checkpoint_experts_loaded": max((float(row.get("diag_v227_checkpoint_experts_loaded", 0.0)) for row in diag_rows), default=0.0),
        "v227_warmup_replace_blocked": max((float(row.get("diag_v227_warmup_replace_blocked", 0.0)) for row in diag_rows), default=0.0),
        "v227_warmup_active_experts": _mean(diag_rows, "diag_v227_warmup_active_experts"),
        "v281_warmup_extra_cap": _mean(diag_rows, "diag_v281_warmup_extra_cap"),
        "v281_warmup_extra_skipped": max((float(row.get("diag_v281_warmup_extra_skipped", 0.0)) for row in diag_rows), default=0.0),
        "stream_v232_copy_nearest_coeffs": _mean(diag_rows, "diag_stream_v232_copy_nearest_coeffs"),
        "v232_new_coeff_blend": _mean(diag_rows, "diag_v232_new_coeff_blend"),
        "v232_coeff_copies": max((float(row.get("diag_v232_coeff_copies", 0.0)) for row in diag_rows), default=0.0),
        "stream_v233_online_candidates_only": _mean(diag_rows, "diag_stream_v233_online_candidates_only"),
        "v233_warmup_candidate_suppressed": max((float(row.get("diag_v233_warmup_candidate_suppressed", 0.0)) for row in diag_rows), default=0.0),
        "stream_v236_candidate_pool_online_only": _mean(diag_rows, "diag_stream_v236_candidate_pool_online_only"),
        "v236_warmup_direct_inserted": max((float(row.get("diag_v236_warmup_direct_inserted", 0.0)) for row in diag_rows), default=0.0),
        "stream_v237_periodic_online_candidate": _mean(diag_rows, "diag_stream_v237_periodic_online_candidate"),
        "v237_periodic_candidate_calls": max((float(row.get("diag_v237_periodic_candidate_calls", 0.0)) for row in diag_rows), default=0.0),
        "stream_v254_quality_router_topk_enabled": _mean(diag_rows, "diag_stream_v254_quality_router_topk_enabled"),
        "v254_dynamic_topk": _mean(diag_rows, "diag_v254_dynamic_topk"),
        "stream_v270_online_router_train": _mean(diag_rows, "diag_stream_v270_online_router_train"),
        "v270_router_update_skipped": _mean(diag_rows, "diag_v270_router_update_skipped"),
        "v270_router_loss": _mean(diag_rows, "diag_v270_router_loss"),
        "v270_router_grad_norm": _mean(diag_rows, "diag_v270_router_grad_norm"),
        "v270_router_quality": _mean(diag_rows, "diag_v270_router_quality"),
        "v270_router_reward": _mean(diag_rows, "diag_v270_router_reward"),
        "v270_router_policy_reward": _mean(diag_rows, "diag_v270_router_policy_reward"),
        "v270_router_policy_loss": _mean(diag_rows, "diag_v270_router_policy_loss"),
        "v270_router_steps": max((float(row.get("diag_v270_router_steps", 0.0)) for row in diag_rows), default=0.0),
        "v270_router_skipped": max((float(row.get("diag_v270_router_skipped", 0.0)) for row in diag_rows), default=0.0),
        "stream_v440_router_guard": _mean(diag_rows, "diag_stream_v440_router_guard"),
        "v440_router_guard_trust": _mean(diag_rows, "diag_v440_router_guard_trust"),
        "v440_router_guard_topk": _mean(diag_rows, "diag_v440_router_guard_topk"),
        "stream_v441_uniform_static_alpha": _mean(diag_rows, "diag_stream_v441_uniform_static_alpha"),
        "stream_v441_freeze_stage_bank": _mean(diag_rows, "diag_stream_v441_freeze_stage_bank"),
        "stream_v441_feedback_credit": _mean(diag_rows, "diag_stream_v441_feedback_credit"),
        "v441_credit_reward": _mean(diag_rows, "diag_v441_credit_reward"),
        "v441_credit_mean": _mean(diag_rows, "diag_v441_credit_mean"),
        "v441_credit_abs_mean": _mean(diag_rows, "diag_v441_credit_abs_mean"),
        "v441_credit_updates": max((float(row.get("diag_v441_credit_updates", 0.0)) for row in diag_rows), default=0.0),
        "stream_v442_teacher_consistency_feedback": _mean(diag_rows, "diag_stream_v442_teacher_consistency_feedback"),
        "v442_teacher_match_ratio": _mean(diag_rows, "diag_v442_teacher_match_ratio"),
        "v442_teacher_mean_iou": _mean(diag_rows, "diag_v442_teacher_mean_iou"),
        "v442_teacher_consistency": _mean(diag_rows, "diag_v442_teacher_consistency"),
        "stream_v442_prototype_guard_fallback": _mean(diag_rows, "diag_stream_v442_prototype_guard_fallback"),
        "stream_v445_selective_static_anchor": _mean(diag_rows, "diag_stream_v445_selective_static_anchor"),
        "stream_v448_stage_static_anchor": _mean(diag_rows, "diag_stream_v448_stage_static_anchor"),
        "v448_stage_static_strength": _mean(diag_rows, "diag_v448_stage_static_strength"),
        "stream_v449_router_warmup": _mean(diag_rows, "diag_stream_v449_router_warmup"),
        "v449_router_warmup_steps": max((float(row.get("diag_v449_router_warmup_steps", 0.0)) for row in diag_rows), default=0.0),
        "v449_router_warmup_total_skipped": max((float(row.get("diag_v449_router_warmup_total_skipped", 0.0)) for row in diag_rows), default=0.0),
        "v449_router_warmup_loss": _mean(diag_rows, "diag_v449_router_warmup_loss"),
        "v449_router_warmup_grad_norm": _mean(diag_rows, "diag_v449_router_warmup_grad_norm"),
        "v449_router_warmup_max_weight": _mean(diag_rows, "diag_v449_router_warmup_max_weight"),
        "v445_selective_static_weight": _mean(diag_rows, "diag_v445_selective_static_weight"),
        "v445_selective_static_trust": _mean(diag_rows, "diag_v445_selective_static_trust"),
        "v445_selective_static_quality": _mean(diag_rows, "diag_v445_selective_static_quality"),
        "stream_v446_singlepass_router": _mean(diag_rows, "diag_stream_v446_singlepass_router"),
        "v446_singlepass_route_calls": _mean(diag_rows, "diag_v446_singlepass_route_calls"),
        "v446_stage_initialized": _mean(diag_rows, "diag_v446_stage_initialized"),
        "v446_singlepass_quality": _mean(diag_rows, "diag_v446_singlepass_quality"),
        "v446_image_query_blend": _mean(diag_rows, "diag_v446_image_query_blend"),
        # Keep the historical explicit fields above, and also merge the
        # centralized diagnostic summary so newly added adapters such as the
        # cross-backbone v439 FFN hooks are visible in the bucket summary.
        **_diag_summary(diag_rows),
    }
    if bool(getattr(args, "save_predictions", False)):
        safe_bucket = "".join(char if char.isalnum() or char in "-_" else "_" for char in (bucket or "stream"))
        output_path = Path(args.output_dir) / f"predictions_{safe_bucket}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "bucket": bucket,
                    "dimension": dimension,
                    "threshold": float(args.threshold),
                    "predictions": saved_predictions,
                },
                indent=2,
            )
        )
    return result


def _diag_summary(diag_rows: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {
        "GPU_MB": _mean(diag_rows, "GPU_MB"),
        "reserved_MB": _mean(diag_rows, "reserved_MB"),
        "RAM_MB": max((float(row.get("RAM_MB", 0.0)) for row in diag_rows), default=0.0),
        "ms_img": _mean(diag_rows, "ms_img"),
        "detection_count_avg": _mean(diag_rows, "detection_count"),
    }
    max_keys = {
        "diag_created_experts": "created_experts",
        "diag_replaced_experts": "replaced_experts",
        "diag_cumulative_created_experts": "cumulative_created_experts",
        "diag_cumulative_replaced_experts": "cumulative_replaced_experts",
        "diag_v48_prefill_created": "v48_prefill_created",
        "diag_v48_low_usage_replaced": "v48_low_usage_replaced",
        "diag_v67_online_expand_created": "v67_online_expand_created",
        "diag_v99_candidate_seen": "v99_candidate_seen",
        "diag_v99_candidate_promoted": "v99_candidate_promoted",
        "diag_v99_candidate_replaced": "v99_candidate_replaced",
        "diag_v99_candidate_pool_size": "v99_candidate_pool_size",
        "diag_v288_candidate_fail_quality": "v288_candidate_fail_quality",
        "diag_v288_candidate_fail_min_hits": "v288_candidate_fail_min_hits",
        "diag_v288_candidate_fail_max_activations": "v288_candidate_fail_max_activations",
        "diag_v288_candidate_insert_blocked": "v288_candidate_insert_blocked",
        "diag_v288_candidate_force_replaced": "v288_candidate_force_replaced",
        "diag_v288_candidate_force_no_slot": "v288_candidate_force_no_slot",
        "diag_v116_write_skipped_quality": "v116_write_skipped_quality",
        "diag_v116_write_skipped_empty_bank": "v116_write_skipped_empty_bank",
        "diag_v281_warmup_extra_skipped": "v281_warmup_extra_skipped",
        "diag_v270_router_steps": "v270_router_steps",
        "diag_v270_router_skipped": "v270_router_skipped",
        "diag_stream_v440_router_guard": "stream_v440_router_guard",
        "diag_v440_router_guard_trust": "v440_router_guard_trust",
        "diag_v440_router_guard_topk": "v440_router_guard_topk",
        "diag_stream_v441_uniform_static_alpha": "stream_v441_uniform_static_alpha",
        "diag_stream_v441_freeze_stage_bank": "stream_v441_freeze_stage_bank",
        "diag_stream_v441_feedback_credit": "stream_v441_feedback_credit",
        "diag_v441_credit_reward": "v441_credit_reward",
        "diag_v441_credit_mean": "v441_credit_mean",
        "diag_v441_credit_abs_mean": "v441_credit_abs_mean",
        "diag_v441_credit_updates": "v441_credit_updates",
        "diag_stream_v442_teacher_consistency_feedback": "stream_v442_teacher_consistency_feedback",
        "diag_stream_v442_prototype_guard_fallback": "stream_v442_prototype_guard_fallback",
        "diag_stream_v445_selective_static_anchor": "stream_v445_selective_static_anchor",
        "diag_stream_v448_stage_static_anchor": "stream_v448_stage_static_anchor",
        "diag_v448_stage_static_strength": "v448_stage_static_strength",
        "diag_stream_v449_router_warmup": "stream_v449_router_warmup",
        "diag_v449_router_warmup_steps": "v449_router_warmup_steps",
        "diag_v449_router_warmup_total_skipped": "v449_router_warmup_total_skipped",
        "diag_v445_selective_static_weight": "v445_selective_static_weight",
        "diag_v445_selective_static_trust": "v445_selective_static_trust",
        "diag_v445_selective_static_quality": "v445_selective_static_quality",
        "diag_v439_linear_hooks": "v439_linear_hooks",
        "diag_v439_trainable_params": "v439_trainable_params",
        "diag_v439_backbone_specific_ffn": "v439_backbone_specific_ffn",
    }
    mean_aliases = {
        "diag_active_experts": "active_experts",
        "diag_router_max_weight": "router_max_weight",
        "diag_router_entropy": "router_entropy",
        "diag_router_effective_experts": "router_effective_experts",
        "diag_total_active_experts": "total_active_experts",
        "diag_base_count": "base_detection_count_avg",
        "diag_adapted_count": "adapted_detection_count_avg",
        "diag_mean_score_diff": "mean_score_diff",
        "diag_max_box_diff": "max_box_diff",
        "diag_scene_quality": "scene_quality",
        "diag_v15_encoder_active_experts": "v15_encoder_active_experts",
        "diag_v15_decoder_active_experts": "v15_decoder_active_experts",
        "diag_v15_class_active_experts": "v15_class_active_experts",
        "diag_v15_box_active_experts": "v15_box_active_experts",
        "diag_v15_mean_alpha_conf": "v15_mean_alpha_conf",
        "diag_v116_write_min_quality": "v116_write_min_quality",
        "diag_stream_v116_quality_write_gate_enabled": "stream_v116_quality_write_gate_enabled",
        "diag_v281_warmup_extra_cap": "v281_warmup_extra_cap",
        "diag_v170_recall_promotion_enabled": "v170_recall_promotion_enabled",
        "diag_v170_candidate_count": "v170_candidate_count",
        "diag_v170_promoted_count": "v170_promoted_count",
        "diag_v170_candidate_threshold": "v170_candidate_threshold",
        "diag_adapted_count_after_recall": "adapted_count_after_recall",
        "diag_v183_quality_gate_enabled": "v183_quality_gate_enabled",
        "diag_v183_quality_gate": "v183_quality_gate",
        "diag_v183_box_quality_gate": "v183_box_quality_gate",
        "diag_v183_threshold_quality_gate": "v183_threshold_quality_gate",
        "diag_v187_source_anchor_merge_enabled": "v187_source_anchor_merge_enabled",
        "diag_v187_anchor_score_updates": "v187_anchor_score_updates",
        "diag_v187_anchor_box_updates": "v187_anchor_box_updates",
        "diag_v187_anchor_added": "v187_anchor_added",
        "diag_v190_source_primary_merge_enabled": "v190_source_primary_merge_enabled",
        "diag_v190_adapt_added": "v190_adapt_added",
        "diag_v216_count_guard_enabled": "v216_count_guard_enabled",
        "diag_v216_pruned": "v216_pruned",
        "diag_v216_count_ratio": "v216_count_ratio",
        "diag_v216_score_gain": "v216_score_gain",
        "diag_stream_v270_online_router_train": "stream_v270_online_router_train",
        "diag_v270_router_update_skipped": "v270_router_update_skipped",
        "diag_v270_router_loss": "v270_router_loss",
        "diag_v270_router_grad_norm": "v270_router_grad_norm",
        "diag_v270_router_quality": "v270_router_quality",
        "diag_v270_router_reward": "v270_router_reward",
        "diag_v270_router_policy_reward": "v270_router_policy_reward",
        "diag_v270_router_policy_loss": "v270_router_policy_loss",
        "diag_v449_router_warmup_loss": "v449_router_warmup_loss",
        "diag_v449_router_warmup_entropy_loss": "v449_router_warmup_entropy_loss",
        "diag_v449_router_warmup_grad_norm": "v449_router_warmup_grad_norm",
        "diag_v449_router_warmup_quality": "v449_router_warmup_quality",
        "diag_v449_router_warmup_max_weight": "v449_router_warmup_max_weight",
        "diag_v442_teacher_match_ratio": "v442_teacher_match_ratio",
        "diag_v442_teacher_mean_iou": "v442_teacher_mean_iou",
        "diag_v442_teacher_consistency": "v442_teacher_consistency",
        "diag_stream_v446_singlepass_router": "stream_v446_singlepass_router",
        "diag_v446_singlepass_route_calls": "v446_singlepass_route_calls",
        "diag_v446_stage_initialized": "v446_stage_initialized",
        "diag_v446_singlepass_quality": "v446_singlepass_quality",
        "diag_v446_image_query_blend": "v446_image_query_blend",
        "diag_backbone_dkr_quality": "backbone_dkr_quality",
        "diag_v439_encoder_delta_norm": "v439_encoder_delta_norm",
        "diag_v439_decoder_delta_norm": "v439_decoder_delta_norm",
        "diag_v439_class_delta_norm": "v439_class_delta_norm",
        "diag_v439_box_delta_norm": "v439_box_delta_norm",
        "diag_v439_warmup_loss": "v439_warmup_loss",
        "diag_v439_warmup_skipped": "v439_warmup_skipped",
    }
    for source, target in max_keys.items():
        summary[target] = max((float(row.get(source, 0.0)) for row in diag_rows), default=0.0)
    for source, target in mean_aliases.items():
        summary[target] = _mean(diag_rows, source)
    return summary


def _stream_order(records: list[dict[str, Any]], mode: str, seed: int) -> list[dict[str, Any]]:
    if mode == "shuffled_images":
        ordered = list(records)
        random.Random(seed).shuffle(ordered)
        return ordered
    if mode == "round_robin":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[str(record["bucket"])].append(record)
        ordered = []
        max_len = max((len(items) for items in grouped.values()), default=0)
        for index in range(max_len):
            for bucket in sorted(grouped):
                if index < len(grouped[bucket]):
                    ordered.append(grouped[bucket][index])
        return ordered
    return records


def _evaluate_stream_entries(
    detector,
    entries: list[dict[str, Any]],
    image_root: str,
    args: argparse.Namespace,
    device: torch.device,
    round_idx: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for entry in entries:
        dataset = CocoStyleDetectionDataset(
            entry["ann_file"],
            image_root,
            image_size=(int(args.image_size), int(args.image_size)),
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_detection_batch)
        for index, batch in enumerate(loader, start=1):
            if args.max_images and index > int(args.max_images):
                break
            records.append(
                {
                    "bucket": str(entry.get("bucket", "")),
                    "dimension": str(entry.get("dimension", "")),
                    "manifest_images": entry.get("images", 0),
                    "file_name": batch["meta"][0]["file_name"],
                    "target": _labels_to_target(batch["labels"][0]),
                }
            )
    ordered = _stream_order(records, str(args.stream_order), int(args.stream_shuffle_seed) + max(int(round_idx) - 1, 0))
    by_bucket: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in entries:
        key = (str(entry.get("bucket", "")), str(entry.get("dimension", "")))
        by_bucket[key] = {"predictions": [], "targets": [], "diag_rows": [], "manifest_images": entry.get("images", 0)}
    for record in ordered:
        bucket = str(record["bucket"])
        dimension = str(record["dimension"])
        if hasattr(detector, "set_scene_context"):
            detector.set_scene_context(bucket, dimension)
        if device.type == "cuda" and not bool(getattr(args, "global_gpu_profile", False)):
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        pred = detector.predict(Path(image_root) / str(record["file_name"]), float(args.threshold))
        pred = _paper_eval_threshold(pred, float(getattr(args, "paper_final_threshold", 0.0)))
        key = (bucket, dimension)
        by_bucket.setdefault(key, {"predictions": [], "targets": [], "diag_rows": [], "manifest_images": 0})
        by_bucket[key]["predictions"].append(pred)
        by_bucket[key]["targets"].append(record["target"])
        by_bucket[key]["diag_rows"].append(
            {
                "ms_img": (time.time() - started) * 1000.0,
                "GPU_MB": float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0,
                "reserved_MB": float(torch.cuda.max_memory_reserved(device) / (1024 * 1024)) if device.type == "cuda" else 0.0,
                "RAM_MB": _peak_rss_mb(),
                "detection_count": float(pred["scores"].numel()),
                **{f"diag_{key}": value for key, value in pred.get("diagnostics", {}).items()},
            }
        )

    round_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    for entry in entries:
        bucket = str(entry.get("bucket", ""))
        dimension = str(entry.get("dimension", ""))
        payload = by_bucket.get((bucket, dimension), {"predictions": [], "targets": [], "diag_rows": []})
        predictions = payload["predictions"]
        targets = payload["targets"]
        metrics = evaluate_map_with_scale(
            predictions,
            targets,
            num_classes=10,
            image_size=(int(args.image_size), int(args.image_size)),
        )
        metrics.update(
            evaluate_detection_ece(
                predictions,
                targets,
                num_classes=10,
                iou_threshold=float(getattr(args, "ece_iou", 0.50)),
                num_bins=int(getattr(args, "ece_bins", 15)),
            )
        )
        if bool(getattr(args, "save_calibration_bins", False)):
            metrics["_calibration_bins"] = detection_calibration_bins(
                predictions,
                targets,
                num_classes=10,
                iou_threshold=float(getattr(args, "ece_iou", 0.50)),
                num_bins=int(getattr(args, "ece_bins", 15)),
            )
        row = {
            "detector": args.detector,
            "method": args.method_name or args.detector,
            "round": round_idx,
            "bucket": bucket,
            "dimension": dimension,
            "images": len(targets),
            "manifest_images": entry.get("images", 0),
            **metrics,
            **_diag_summary(payload["diag_rows"]),
        }
        round_rows.append(row)
        if bool(getattr(args, "class_bucket_metrics", False)):
            for class_row in evaluate_map_by_class(
                predictions,
                targets,
                num_classes=10,
                image_size=(int(args.image_size), int(args.image_size)),
                class_names=BDD_CLASS_NAMES,
            ):
                class_rows.append(
                    {
                        "detector": args.detector,
                        "method": args.method_name or args.detector,
                        "round": round_idx,
                        "bucket": bucket,
                        "dimension": dimension,
                        "images": len(targets),
                        **class_row,
                    }
                )
    return round_rows, class_rows


def _warmup_ann(
    detector,
    ann_file: str,
    image_root: str,
    args: argparse.Namespace,
    bucket: str = "",
    dimension: str = "",
) -> dict[str, Any]:
    max_images = int(args.warmup_images_per_bucket)
    if max_images <= 0:
        return {"warmup_images": 0, "warmup_time_s": 0.0}
    max_steps = int(getattr(args, "warmup_steps", 0) or 0)
    initial_steps = int(getattr(detector, "v6_warmup_steps", 0))
    if max_steps > 0 and initial_steps >= max_steps:
        return {
            "warmup_images": 0,
            "warmup_time_s": 0.0,
            "warmup_step_limit": max_steps,
            "warmup_steps_before": initial_steps,
            "warmup_steps_after": initial_steps,
            "warmup_step_limit_reached": 1,
        }
    warmup_started = time.perf_counter()
    dataset = CocoStyleDetectionDataset(ann_file, image_root, image_size=(int(args.image_size), int(args.image_size)))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_detection_batch)
    if hasattr(detector, "set_scene_context"):
        detector.set_scene_context(bucket, dimension)
    batches = list(loader)
    selected_batches = batches[:max_images]
    quality_rows: list[dict[str, Any]] = []
    score_batches = batches
    quality_cache_hit = False
    quality_cache_path: Path | None = None
    if str(getattr(args, "warmup_quality_filter", "none")) != "none":
        candidate_limit = int(getattr(args, "warmup_quality_candidate_limit", 0))
        if candidate_limit > 0:
            score_batches = batches[: max(1, min(candidate_limit, len(batches)))]
        quality_cache_path = _warmup_quality_cache_path(args, ann_file, image_root, bucket, score_batches)
        if quality_cache_path is not None:
            quality_rows = _load_warmup_quality_cache(quality_cache_path, score_batches)
            quality_cache_hit = quality_rows is not None
        if not quality_rows:
            quality_rows = _score_warmup_candidates(detector, score_batches, image_root, args)
            if quality_cache_path is not None:
                _save_warmup_quality_cache(quality_cache_path, quality_rows)
        selected_indices = _select_warmup_indices(quality_rows, args, max_images)
        selected_batches = [score_batches[index] for index in selected_indices]
    seen = 0
    diag_sums: dict[str, float] = {}
    diag_counts: dict[str, int] = {}
    for batch in selected_batches:
        if max_steps > 0 and int(getattr(detector, "v6_warmup_steps", 0)) >= max_steps:
            break
        file_name = batch["meta"][0]["file_name"]
        if hasattr(detector, "warmup_batch"):
            diag = detector.warmup_batch(batch, image_root, float(args.threshold))
        else:
            diag = detector.predict(Path(image_root) / file_name, float(args.threshold)).get("diagnostics", {})
        if isinstance(diag, dict):
            for key, value in diag.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    diag_sums[key] = diag_sums.get(key, 0.0) + float(value)
                    diag_counts[key] = diag_counts.get(key, 0) + 1
        seen += 1
    selected_scores = [float(quality_rows[index]["quality"]) for index in _select_warmup_indices(quality_rows, args, max_images)] if quality_rows else []
    diag_summary = {f"{key}_avg": diag_sums[key] / max(diag_counts.get(key, 0), 1) for key in diag_sums}
    for key, value in diag_sums.items():
        if key.endswith("_steps") or key.endswith("_created") or key.endswith("_replaced"):
            diag_summary[f"{key}_last_or_sum"] = value
    return {
        "warmup_images": seen,
        "warmup_time_s": time.perf_counter() - warmup_started,
        "warmup_filter": str(getattr(args, "warmup_quality_filter", "none")),
        "warmup_candidates": len(batches),
        "warmup_scored_candidates": len(score_batches),
        "warmup_selected": len(selected_batches),
        "warmup_quality_mean": sum(selected_scores) / max(len(selected_scores), 1),
        "warmup_quality_min": min(selected_scores) if selected_scores else 0.0,
        "warmup_quality_max": max(selected_scores) if selected_scores else 0.0,
        "warmup_quality_cache_hit": quality_cache_hit,
        "warmup_quality_cache_path": str(quality_cache_path) if quality_cache_path is not None else "",
        "warmup_step_limit": max_steps,
        "warmup_steps_before": initial_steps,
        "warmup_steps_after": int(getattr(detector, "v6_warmup_steps", initial_steps)),
        "warmup_step_limit_reached": int(max_steps > 0 and int(getattr(detector, "v6_warmup_steps", 0)) >= max_steps),
        **diag_summary,
    }


def _warmup_batch_file_names(batches: list[dict[str, Any]]) -> list[str]:
    return [str(batch["meta"][0]["file_name"]) for batch in batches]


def _warmup_quality_cache_path(
    args: argparse.Namespace,
    ann_file: str,
    image_root: str,
    bucket: str,
    batches: list[dict[str, Any]],
) -> Path | None:
    cache_dir = str(getattr(args, "warmup_quality_cache_dir", "")).strip()
    if not cache_dir:
        return None
    mode = str(getattr(args, "warmup_quality_filter", "none"))
    score_mode = "stable" if mode.startswith("stable_") else "plain"
    cache_key = {
        "ann_file": str(Path(ann_file).resolve()),
        "image_root": str(Path(image_root).resolve()),
        "bucket": str(bucket),
        "image_size": int(args.image_size),
        "threshold": float(args.threshold),
        "score_mode": score_mode,
        "score_preprocessed_input": bool(getattr(args, "warmup_quality_use_preprocessed_input", False)),
        "files": _warmup_batch_file_names(batches),
    }
    if cache_key["score_preprocessed_input"]:
        cache_key["preprocess_args"] = {
            "stream_v3_input_strength": float(getattr(args, "stream_v3_input_strength", 0.0)),
            "stream_v3_input_sharpness": float(getattr(args, "stream_v3_input_sharpness", 0.0)),
            "stream_v3_input_contrast": float(getattr(args, "stream_v3_input_contrast", 0.0)),
            "stream_v3_input_dark_gamma": float(getattr(args, "stream_v3_input_dark_gamma", 1.0)),
            "stream_v3_input_dark_threshold": float(getattr(args, "stream_v3_input_dark_threshold", 0.0)),
            "stream_v360_luminance_adaptive_input_enabled": bool(
                getattr(args, "stream_v360_luminance_adaptive_input_enabled", False)
            ),
            "stream_v360_nondark_input_floor": float(getattr(args, "stream_v360_nondark_input_floor", 1.0)),
            "stream_v365_split_luminance_input_enabled": bool(
                getattr(args, "stream_v365_split_luminance_input_enabled", False)
            ),
            "stream_v365_nondark_sharpness_floor": float(getattr(args, "stream_v365_nondark_sharpness_floor", 1.0)),
            "stream_v365_nondark_contrast_floor": float(getattr(args, "stream_v365_nondark_contrast_floor", 1.0)),
        }
    digest = hashlib.sha1(json.dumps(cache_key, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    safe_bucket = "".join(char if char.isalnum() else "_" for char in str(bucket or "bucket")).strip("_") or "bucket"
    return Path(cache_dir) / f"{safe_bucket}_{score_mode}_{digest}.json"


def _load_warmup_quality_cache(cache_path: Path, batches: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or len(rows) != len(batches):
        return None
    file_names = _warmup_batch_file_names(batches)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return None
        if int(row.get("index", -1)) != index or str(row.get("file_name", "")) != file_names[index]:
            return None
    return rows


def _save_warmup_quality_cache(cache_path: Path, rows: list[dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False))


def _score_warmup_candidates(
    detector,
    batches: list[dict[str, Any]],
    image_root: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stable_filter = str(getattr(args, "warmup_quality_filter", "none")).startswith("stable_")
    saved_flags = {}
    for attr in ("v5_hooks_enabled", "v6_hooks_enabled", "v8_feature_capture_enabled"):
        if hasattr(detector, attr):
            saved_flags[attr] = getattr(detector, attr)
            setattr(detector, attr, False)
    try:
        with torch.no_grad():
            for index, batch in enumerate(batches):
                file_name = batch["meta"][0]["file_name"]
                image_path = Path(image_root) / file_name
                image = Image.open(image_path).convert("RGB")
                width, height = image.size
                score_image = image
                if bool(getattr(args, "warmup_quality_use_preprocessed_input", False)) and hasattr(detector, "_preprocess_image"):
                    score_image, _ = detector._preprocess_image(image)
                if hasattr(detector, "processor") and hasattr(detector, "model") and hasattr(detector, "_postprocess_and_map"):
                    inputs = detector.processor(images=score_image, return_tensors="pt").to(detector.device)
                    outputs = detector.model(**inputs)
                    pred = detector._postprocess_and_map(outputs, width, height, float(args.threshold))
                else:
                    pred = detector.predict(image_path, float(args.threshold))
                scores = pred["scores"].detach().float().cpu()
                boxes = pred["boxes"].detach().float().cpu()
                labels = pred["labels"].detach().long().cpu()
                base_quality = _warmup_prediction_quality(scores, boxes, width, height)
                gt_boxes = batch["labels"][0]["boxes"].detach().float().cpu()
                gt_area = (
                    gt_boxes[:, 2].clamp_min(0.0) * gt_boxes[:, 3].clamp_min(0.0) * float(width * height)
                    if gt_boxes.numel()
                    else torch.zeros(0)
                )
                num_gt = int(gt_area.numel())
                num_small_gt = int((gt_area < 32.0 * 32.0).sum().item()) if gt_area.numel() else 0
                small_ratio = float(num_small_gt / max(num_gt, 1))
                stability = 1.0
                if stable_filter and hasattr(detector, "processor") and hasattr(detector, "model") and hasattr(detector, "_postprocess_and_map"):
                    weak_image = _warmup_weak_view(score_image)
                    weak_inputs = detector.processor(images=weak_image, return_tensors="pt").to(detector.device)
                    weak_outputs = detector.model(**weak_inputs)
                    weak_pred = detector._postprocess_and_map(weak_outputs, width, height, float(args.threshold))
                    stability = _warmup_prediction_stability(
                        scores,
                        boxes,
                        labels,
                        weak_pred["scores"].detach().float().cpu(),
                        weak_pred["boxes"].detach().float().cpu(),
                        weak_pred["labels"].detach().long().cpu(),
                    )
                quality = float(base_quality * (0.55 + 0.45 * stability))
                rows.append(
                    {
                        "index": index,
                        "file_name": file_name,
                        "quality": quality,
                        "base_quality": base_quality,
                        "stability": stability,
                        "score_mean": float(scores.mean().item()) if scores.numel() else 0.0,
                        "score_topk_mean": _topk_mean(scores, 20),
                        "detection_count": int(scores.numel()),
                        "num_gt": num_gt,
                        "num_small_gt": num_small_gt,
                        "small_ratio": small_ratio,
                    }
                )
    finally:
        for attr, value in saved_flags.items():
            setattr(detector, attr, value)
    return rows


def _topk_mean(scores: torch.Tensor, k: int) -> float:
    if scores.numel() == 0:
        return 0.0
    return float(scores.topk(min(int(k), int(scores.numel()))).values.mean().item())


def _warmup_prediction_quality(scores: torch.Tensor, boxes: torch.Tensor, image_width: int, image_height: int) -> float:
    if scores.numel() == 0:
        return 0.0
    topk = _topk_mean(scores, 20)
    count = float(scores.numel())
    count_score = max(0.0, min(1.0, count / 80.0))
    if boxes.numel():
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
        area = wh[:, 0] * wh[:, 1] / max(float(image_width * image_height), 1.0)
        reasonable = ((area > 0.0004) & (area < 0.70)).float().mean().item()
    else:
        reasonable = 0.0
    score_std = float(scores.std(unbiased=False).item()) if scores.numel() > 1 else 0.0
    spread_score = max(0.0, min(1.0, score_std / 0.20))
    return float(0.50 * topk + 0.20 * count_score + 0.20 * reasonable + 0.10 * spread_score)


def _warmup_weak_view(image: Image.Image) -> Image.Image:
    weak = ImageEnhance.Brightness(image).enhance(0.96)
    weak = ImageEnhance.Contrast(weak).enhance(1.04)
    weak = ImageEnhance.Sharpness(weak).enhance(1.03)
    return weak


def _pairwise_xyxy_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), dtype=torch.float32)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = ((a[:, 2] - a[:, 0]).clamp_min(0.0) * (a[:, 3] - a[:, 1]).clamp_min(0.0))[:, None]
    area_b = ((b[:, 2] - b[:, 0]).clamp_min(0.0) * (b[:, 3] - b[:, 1]).clamp_min(0.0))[None, :]
    return inter / (area_a + area_b - inter).clamp_min(1e-6)


def _topk_prediction_tensors(
    scores: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if scores.numel() == 0:
        return scores, boxes.reshape(0, 4), labels
    order = scores.argsort(descending=True)[: min(int(k), int(scores.numel()))]
    return scores[order], boxes[order], labels[order]


def _warmup_prediction_stability(
    scores_a: torch.Tensor,
    boxes_a: torch.Tensor,
    labels_a: torch.Tensor,
    scores_b: torch.Tensor,
    boxes_b: torch.Tensor,
    labels_b: torch.Tensor,
) -> float:
    if scores_a.numel() == 0 or scores_b.numel() == 0:
        return 0.0
    k = 20
    scores_a, boxes_a, labels_a = _topk_prediction_tensors(scores_a, boxes_a, labels_a, k)
    scores_b, boxes_b, labels_b = _topk_prediction_tensors(scores_b, boxes_b, labels_b, k)
    count_score = 1.0 - abs(float(scores_a.numel()) - float(scores_b.numel())) / max(float(max(scores_a.numel(), scores_b.numel())), 1.0)
    score_score = 1.0 - min(abs(_topk_mean(scores_a, k) - _topk_mean(scores_b, k)) / 0.50, 1.0)
    iou = _pairwise_xyxy_iou(boxes_a, boxes_b)
    best_iou, best_idx = iou.max(dim=1)
    box_score = float(best_iou.mean().item()) if best_iou.numel() else 0.0
    label_score = float((labels_a == labels_b[best_idx]).float().mean().item()) if best_idx.numel() else 0.0
    return float(max(0.0, min(1.0, 0.25 * count_score + 0.25 * score_score + 0.30 * box_score + 0.20 * label_score)))


def _select_warmup_indices(rows: list[dict[str, Any]], args: argparse.Namespace, max_images: int) -> list[int]:
    if not rows:
        return []
    mode = str(getattr(args, "warmup_quality_filter", "none"))
    small_mix = mode.endswith("_smallmix")
    diverse_mix = mode.endswith("_diverse")
    dense_hard_mix = mode.endswith("_densehard")
    base_mode = mode.removesuffix("_smallmix").removesuffix("_diverse").removesuffix("_densehard")
    ratio_map = {"top70": 0.70, "top50": 0.50, "top30": 0.30, "stable_top70": 0.70, "stable_top50": 0.50, "stable_top30": 0.30}
    ranked = sorted(rows, key=lambda row: float(row["quality"]), reverse=True)
    if base_mode in ratio_map:
        keep = max(1, int(round(len(ranked) * ratio_map[base_mode])))
        ranked = ranked[:keep]
    min_score = float(getattr(args, "warmup_quality_min_score", 0.0))
    if min_score > 0:
        filtered = [row for row in ranked if float(row["quality"]) >= min_score]
        ranked = filtered or ranked[: min(max_images, len(ranked))]
    if diverse_mix:
        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()

        def add_row(row: dict[str, Any]) -> None:
            idx = int(row["index"])
            if idx in selected_ids or len(selected) >= max_images:
                return
            selected.append(row)
            selected_ids.add(idx)

        quality_slots = max(1, min(len(ranked), int(round(max_images * 0.6))))
        for row in ranked[:quality_slots]:
            add_row(row)
        remainder = ranked[quality_slots:]
        remaining_slots = max_images - len(selected)
        if remainder and remaining_slots > 0:
            if remaining_slots == 1:
                add_row(remainder[len(remainder) // 2])
            else:
                for i in range(remaining_slots):
                    pos = int(round(i * (len(remainder) - 1) / max(remaining_slots - 1, 1)))
                    add_row(remainder[pos])
        for row in ranked:
            add_row(row)
            if len(selected) >= max_images:
                break
        return [int(row["index"]) for row in selected[:max_images]]
    if dense_hard_mix:
        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()

        def add_rows(candidates: list[dict[str, Any]], limit: int) -> None:
            for row in candidates:
                idx = int(row["index"])
                if idx in selected_ids:
                    continue
                selected.append(row)
                selected_ids.add(idx)
                if len(selected) >= limit:
                    break

        # Keep reliable anchors, then spend the remaining budget on stable dense
        # samples where the source quality is lower and supervised warm-up has
        # more correction signal than the easiest top-ranked frames.
        quality_slots = max(1, int(round(max_images * 0.55)))
        add_rows(ranked, min(quality_slots, max_images))
        dense_hard_ranked = sorted(
            ranked,
            key=lambda row: (
                float(row.get("stability", 0.0)),
                (1.0 - float(row.get("quality", 0.0))) * min(float(row.get("num_gt", 0.0)) / 30.0, 1.0),
                float(row.get("num_gt", 0.0)),
            ),
            reverse=True,
        )
        add_rows(dense_hard_ranked, max_images)
        if len(selected) < max_images:
            add_rows(ranked, max_images)
        return [int(row["index"]) for row in selected[:max_images]]
    if small_mix:
        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()

        def add_rows(candidates: list[dict[str, Any]], limit: int) -> None:
            for row in candidates:
                idx = int(row["index"])
                if idx in selected_ids:
                    continue
                selected.append(row)
                selected_ids.add(idx)
                if len(selected) >= limit:
                    break

        quality_slots = max(1, int(round(max_images * 0.6)))
        add_rows(ranked, min(quality_slots, max_images))
        small_ranked = sorted(
            ranked,
            key=lambda row: (float(row.get("num_small_gt", 0.0)), float(row.get("small_ratio", 0.0)), float(row["quality"])),
            reverse=True,
        )
        add_rows(small_ranked, max_images)
        if len(selected) < max_images:
            add_rows(ranked, max_images)
        return [int(row["index"]) for row in selected[:max_images]]
    return [int(row["index"]) for row in ranked[:max_images]]


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _class_wide_rows(rows: list[dict[str, Any]], metric: str = "AP") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row.get("detector", "")),
            str(row.get("method", "")),
            str(row.get("bucket", "")),
            str(row.get("dimension", "")),
        )
        payload = grouped.setdefault(
            key,
            {
                "detector": key[0],
                "method": key[1],
                "bucket": key[2],
                "dimension": key[3],
                "metric": metric,
            },
        )
        payload[str(row.get("class_name", row.get("class_id", "")))] = row.get(metric, 0.0)
        payload[f"{row.get('class_name', row.get('class_id', ''))}_gt"] = row.get("gt_count", 0)
    for key in grouped:
        out.append(grouped[key])
    return out


def _hierarchical_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.get("bucket") == "average":
            continue
        for scale, ap_key, ap50_key, ap75_key, gt_key in (
            ("S", "APS", "APS50", "APS75", "APS_gt_count"),
            ("M", "APM", "APM50", "APM75", "APM_gt_count"),
            ("L", "APL", "APL50", "APL75", "APL_gt_count"),
        ):
            scene = str(row.get("bucket", ""))
            out.append(
                {
                    "detector": row.get("detector", ""),
                    "method": row.get("method", ""),
                    "round": row.get("round", ""),
                    "scene": scene,
                    "scale": scale,
                    "bucket_name": f"{scene}-{scale}",
                    "AP": row.get(ap_key, 0.0),
                    "AP50": row.get(ap50_key, 0.0),
                    "AP75": row.get(ap75_key, 0.0),
                    "gt_count": row.get(gt_key, 0.0),
                    "warning_flag": float(row.get(gt_key, 0.0)) < 20.0,
                }
            )
    return out


def _hierarchical_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.get("bucket") == "average":
            continue
        out.append(
            {
                "method": row.get("method", ""),
                "round": row.get("round", ""),
                "scene": row.get("bucket", ""),
                "AP_all": row.get("AP", 0.0),
                "AP_S": row.get("APS", 0.0),
                "AP_M": row.get("APM", 0.0),
                "AP_L": row.get("APL", 0.0),
                "AP50_S": row.get("APS50", 0.0),
                "AP50_M": row.get("APM50", 0.0),
                "AP50_L": row.get("APL50", 0.0),
                "AP75_S": row.get("APS75", 0.0),
                "AP75_M": row.get("APM75", 0.0),
                "AP75_L": row.get("APL75", 0.0),
                "gt_S": row.get("APS_gt_count", 0.0),
                "gt_M": row.get("APM_gt_count", 0.0),
                "gt_L": row.get("APL_gt_count", 0.0),
            }
        )
    return out


def _average_row(rows: list[dict[str, Any]], detector: str, method: str, round_id: int | str = "") -> dict[str, Any]:
    avg = {
        "detector": detector,
        "method": method,
        "round": round_id,
        "bucket": "average",
        "dimension": "average",
        "images": sum(int(row.get("images", 0)) for row in rows),
        "manifest_images": sum(int(row.get("manifest_images", 0)) for row in rows),
    }
    for key in rows[0].keys() if rows else []:
        if key in {"detector", "method", "round", "bucket", "dimension", "images", "manifest_images"}:
            continue
        if key == "ECE":
            weight = sum(float(row.get("calibration_count", 0.0) or 0.0) for row in rows)
            if weight > 0.0:
                avg[key] = sum(
                    float(row.get("ECE", 0.0) or 0.0) * float(row.get("calibration_count", 0.0) or 0.0)
                    for row in rows
                ) / weight
            else:
                avg[key] = _mean(rows, key)
        elif key in {"MCE", "RAM_MB"}:
            avg[key] = max((float(row.get(key, 0.0) or 0.0) for row in rows), default=0.0)
        elif key == "calibration_count":
            avg[key] = sum(float(row.get("calibration_count", 0.0) or 0.0) for row in rows)
        else:
            avg[key] = _mean(rows, key)
    return avg


def _set_retention_eval_mode(detector, enabled: bool) -> None:
    setattr(detector, "retention_eval_mode", bool(enabled))


def _provided_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    provided: set[str] = set()
    for action in parser._actions:
        for option in action.option_strings:
            if option in argv or any(item.startswith(option + "=") for item in argv):
                provided.add(action.dest)
    return provided


def _apply_config_to_args(parser: argparse.ArgumentParser, args: argparse.Namespace, argv: list[str]) -> None:
    if not str(args.config).strip():
        return
    cfg = load_dkr_det_config(args.config)
    cfg = apply_config_overrides(cfg, list(args.config_override or []))
    expanded = expand_dkr_det_main_config(cfg)
    path_defaults = {
        "summary": ("paths", "bucket_summary"),
        "image_root": ("paths", "image_root"),
        "source_ann": ("paths", "source_ann"),
        "output_dir": ("paths", "output_dir"),
        "model_id": ("paths", "model_id"),
    }
    provided = _provided_dests(parser, argv)
    for dest, nested in path_defaults.items():
        if dest in provided:
            continue
        current = expanded
        for key in nested:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if current is not None and hasattr(args, dest):
            setattr(args, dest, current)
    for key, value in expanded.items():
        if key in provided or not hasattr(args, key):
            continue
        setattr(args, key, value)


def main() -> None:
    process_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="DKR-Det YAML config. Command-line flags override matching config fields.")
    parser.add_argument("--paper-test-then-update", action=argparse.BooleanOptionalAction, default=False,
                        help="Defer knowledge-bank writes until after the current prediction is produced.")
    parser.add_argument("--paper-final-threshold", type=float, default=0.0,
                        help="Filter recorded detections for metrics after adaptation (paper default: 0.05).")
    parser.add_argument("--config-override", action="append", default=[], help="Override config values before expansion, e.g. warmup.images_per_bucket=180.")
    parser.add_argument("--detector", default="rtdetrv2_stream_v15", choices=["rtdetrv2_stream_v15"])
    parser.add_argument("--method-name", default="")
    parser.add_argument(
        "--global-gpu-profile",
        action="store_true",
        help="Record a cold-start process-wide CUDA peak without per-image peak resets.",
    )
    parser.add_argument("--bucket-summary", "--summary", dest="summary", default="")
    parser.add_argument("--image-root", default="")
    parser.add_argument("--source-ann", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--preadapt-summary",
        default="",
        help="Optional source-domain bucket summary used for pre-adaptation before evaluating --bucket-summary.",
    )
    parser.add_argument(
        "--preadapt-image-root",
        default="",
        help="Image root for --preadapt-summary. Default: --image-root.",
    )
    parser.add_argument(
        "--preadapt-images-per-bucket",
        type=int,
        default=0,
        help="Run this many unlabeled pre-adaptation images per source bucket before target evaluation.",
    )
    parser.add_argument(
        "--retention-summary",
        default="",
        help="Optional source-like ID bucket summary evaluated after target adaptation without resetting detector state.",
    )
    parser.add_argument(
        "--retention-image-root",
        default="",
        help="Image root for --retention-summary. Default: --image-root.",
    )
    parser.add_argument(
        "--retention-source-ann",
        default="",
        help="Optional source annotation override for --retention-summary.",
    )
    parser.add_argument("--model-id", default="PekingU/rtdetr_v2_r50vd")
    parser.add_argument("--dino-checkpoint", default="checkpoints/dino/checkpoint0011_4scale.pth")
    parser.add_argument("--dino-config-file", default="external/DINO/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-image-size", type=int, default=800)
    parser.add_argument("--backbone-dkr-max-experts", type=int, default=8)
    parser.add_argument("--backbone-dkr-router-temperature", type=float, default=0.35)
    parser.add_argument("--backbone-dkr-tau-new-expert", type=float, default=0.72)
    parser.add_argument("--backbone-dkr-min-quality", type=float, default=0.18)
    parser.add_argument("--backbone-dkr-score-strength", type=float, default=0.035)
    parser.add_argument("--backbone-dkr-box-strength", type=float, default=0.010)
    parser.add_argument("--backbone-dkr-threshold-scale", type=float, default=0.98)
    parser.add_argument("--backbone-dkr-candidate-threshold-scale", type=float, default=0.75)
    parser.add_argument("--backbone-dkr-replace-policy", choices=["fifo", "least_used"], default="fifo")
    parser.add_argument("--backbone-dkr-image-cue-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--backbone-dkr-image-cue-weight", type=float, default=0.35)
    parser.add_argument("--backbone-dkr-source-guard-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--backbone-dkr-source-guard-min-quality-ratio", type=float, default=0.96)
    parser.add_argument("--backbone-dkr-source-guard-min-count-ratio", type=float, default=0.70)
    parser.add_argument("--backbone-dkr-source-guard-max-count-ratio", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-source-guard-overflow-mode", choices=["fallback", "merge"], default="fallback")
    parser.add_argument("--backbone-dkr-source-merge-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--backbone-dkr-source-merge-iou", type=float, default=0.62)
    parser.add_argument("--backbone-dkr-source-merge-topk", type=int, default=300)
    parser.add_argument("--backbone-dkr-source-merge-base-score-scale", type=float, default=1.0)
    parser.add_argument("--backbone-dkr-source-merge-adapt-score-scale", type=float, default=1.0)
    parser.add_argument("--backbone-dkr-source-merge-adapt-score-boost", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-source-merge-adapt-score-floor", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-source-merge-max-adapt-add", type=int, default=0)
    parser.add_argument("--backbone-dkr-source-merge-adapt-min-score", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-source-merge-refine-iou", type=float, default=1.1)
    parser.add_argument("--backbone-dkr-source-merge-refine-box-weight", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-source-merge-refine-score-scale", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-multiview-views", default="")
    parser.add_argument("--backbone-dkr-multiview-threshold-scale", type=float, default=0.75)
    parser.add_argument("--backbone-dkr-multiview-score-scale", type=float, default=1.0)
    parser.add_argument("--backbone-dkr-multiview-score-boost", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-multiview-min-score", type=float, default=0.0)
    parser.add_argument("--backbone-dkr-multiview-max-per-view", type=int, default=0)
    parser.add_argument("--backbone-dkr-multiview-trigger-max-quality", type=float, default=-1.0)
    parser.add_argument("--backbone-dkr-multiview-trigger-max-count", type=int, default=0)
    parser.add_argument("--rfdetr-variant", default="base")
    parser.add_argument("--vitdet-config", default="external/detectron2/projects/ViTDet/configs/COCO/mask_rcnn_vitdet_b_100ep.py")
    parser.add_argument("--vitdet-weights", default="checkpoints/vitdet/mask_rcnn_vitdet_b_model_final_61ccd1.pkl")
    parser.add_argument("--vitdet-min-size", type=int, default=1024)
    parser.add_argument("--vitdet-max-size", type=int, default=1024)
    parser.add_argument("--vitdet-dkr-max-experts", type=int, default=8)
    parser.add_argument("--vitdet-dkr-router-temperature", type=float, default=0.25)
    parser.add_argument("--vitdet-dkr-tau-new-expert", type=float, default=0.72)
    parser.add_argument("--vitdet-dkr-score-strength", type=float, default=0.018)
    parser.add_argument("--vitdet-dkr-box-strength", type=float, default=0.006)
    parser.add_argument("--vitdet-dkr-min-quality", type=float, default=0.28)
    parser.add_argument("--vitdet-internal-cls-strength", type=float, default=0.045)
    parser.add_argument("--vitdet-internal-box-strength", type=float, default=0.012)
    parser.add_argument("--eftp-target", choices=["last_decoder_head", "head_only", "decoder_only"], default="last_decoder_head")
    parser.add_argument("--eftp-lr", type=float, default=2e-5)
    parser.add_argument("--eftp-weight-decay", type=float, default=0.01)
    parser.add_argument("--eftp-tau-conf", type=float, default=0.45)
    parser.add_argument("--eftp-pseudo-mode", choices=["soft", "hard"], default="soft")
    parser.add_argument("--eftp-lambda-box", type=float, default=1.0)
    parser.add_argument("--eftp-lambda-ent", type=float, default=0.01)
    parser.add_argument("--eftp-output-blend", type=float, default=0.65)
    parser.add_argument("--eftp-delta-scale", type=float, default=0.75)
    parser.add_argument("--eftp-delta-clip", type=float, default=0.02)
    parser.add_argument("--eftp-max-experts", type=int, default=8)
    parser.add_argument("--eftp-router-temperature", type=float, default=0.35)
    parser.add_argument("--eftp-tau-new-expert", type=float, default=0.78)
    parser.add_argument("--eftp-min-quality", type=float, default=0.28)
    parser.add_argument("--eftp-min-delta-norm", type=float, default=1e-6)
    parser.add_argument("--eftp-supervised-warmup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eftp-online-update", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eftp-update-every", type=int, default=1)
    parser.add_argument("--eftp-replacement", choices=["fifo", "least_used"], default="fifo")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic seed for reproducible comparison runs.")
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--ece-iou", type=float, default=0.50)
    parser.add_argument("--save-calibration-bins", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--repeat-rounds", type=int, default=1, help="Evaluate the same entries repeatedly in one process without resetting detector state.")
    parser.add_argument("--record-rounds", default="3,5,7", help="Comma-separated round ids emphasized in round_summary.csv.")
    parser.add_argument(
        "--stop-if-stable-after-round",
        type=int,
        default=0,
        help="Stop after this round when AP, AP50, and AP75 remain within the configured tolerance of round 1.",
    )
    parser.add_argument(
        "--stop-if-stable-tolerance",
        type=float,
        default=0.0,
        help="Maximum absolute metric change, in AP units, considered stable for early stopping.",
    )
    parser.add_argument(
        "--eval-only-no-update",
        action="store_true",
        help="Evaluate the provided bucket summary without online updates. This is useful for ID/normal-data retention checks.",
    )
    parser.add_argument("--stream-order", choices=["bucket", "shuffled_images", "round_robin"], default="bucket")
    parser.add_argument("--stream-shuffle-seed", type=int, default=2026)
    parser.add_argument("--class-bucket-metrics", action="store_true", help="Export scene x class AP/AP50/AP75 tables.")
    parser.add_argument("--stream-v2-max-experts", type=int, default=8)
    parser.add_argument("--stream-v2-tau-new-expert", type=float, default=0.72)
    parser.add_argument("--stream-v2-router-temperature", type=float, default=0.30)
    parser.add_argument("--stream-v2-score-strength", type=float, default=0.05)
    parser.add_argument("--stream-v2-box-strength", type=float, default=0.0)
    parser.add_argument("--stream-v2-threshold-scale", type=float, default=1.0)
    parser.add_argument("--stream-v2-nms-iou", type=float, default=1.0)
    parser.add_argument("--stream-v426-soft-nms-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v426-soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--stream-v426-soft-nms-min-score", type=float, default=0.0)
    parser.add_argument("--stream-v2-topk", type=int, default=0)
    parser.add_argument("--stream-v2-sparse-count", type=float, default=12.0)
    parser.add_argument("--stream-v2-adapt-stage", choices=["postprocess", "pre_postprocess"], default="postprocess")
    parser.add_argument("--stream-v2-mapped-class-bias", type=float, default=0.0)
    parser.add_argument("--stream-v2-unmapped-class-suppression", type=float, default=0.0)
    parser.add_argument("--stream-v2-pre-box-size-strength", type=float, default=0.0)
    parser.add_argument("--stream-v2-pre-box-size-clamp", type=float, default=0.04)
    parser.add_argument("--stream-v3-input-strength", type=float, default=0.35)
    parser.add_argument("--stream-v3-input-sharpness", type=float, default=0.75)
    parser.add_argument("--stream-v3-input-contrast", type=float, default=0.30)
    parser.add_argument("--stream-v3-input-dark-gamma", type=float, default=0.86)
    parser.add_argument("--stream-v3-input-dark-threshold", type=float, default=0.36)
    parser.add_argument("--stream-v360-luminance-adaptive-input-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v360-nondark-input-floor", type=float, default=1.0)
    parser.add_argument("--stream-v365-split-luminance-input-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v365-nondark-sharpness-floor", type=float, default=1.0)
    parser.add_argument("--stream-v365-nondark-contrast-floor", type=float, default=1.0)
    parser.add_argument("--stream-v3-encoder-strength", type=float, default=0.0)
    parser.add_argument("--stream-v3-encoder-clamp", type=float, default=0.02)
    parser.add_argument("--stream-v4-global-weight", type=float, default=0.35)
    parser.add_argument("--stream-v4-local-weight", type=float, default=0.65)
    parser.add_argument("--stream-v4-scene-prior-strength", type=float, default=0.45)
    parser.add_argument("--stream-v4-scene-score-strength", type=float, default=0.035)
    parser.add_argument("--stream-v4-scene-box-strength", type=float, default=0.025)
    parser.add_argument("--stream-v4-scene-threshold-relax", type=float, default=0.06)
    parser.add_argument("--stream-v4-global-max-experts", type=int, default=4)
    parser.add_argument("--stream-v4-local-max-experts", type=int, default=4)
    parser.add_argument("--stream-v4-total-max-experts", type=int, default=0)
    parser.add_argument("--stream-v4-router-topk", type=int, default=0)
    parser.add_argument("--stream-v4-tau-new-expert", type=float, default=0.68)
    parser.add_argument("--stream-v4-router-temperature", type=float, default=0.26)
    parser.add_argument("--stream-v4-min-quality", type=float, default=0.18)
    parser.add_argument("--stream-v4-replace-min-calls", type=int, default=1)
    parser.add_argument("--stream-v4-replace-min-age", type=int, default=0)
    parser.add_argument("--stream-v4-replace-quality-gap", type=float, default=0.0)
    parser.add_argument("--stream-v4-freeze-initial-experts", type=int, default=0)
    parser.add_argument("--stream-v4-small-box-gain", type=float, default=0.75)
    parser.add_argument("--stream-v405-medium-box-gain", type=float, default=0.35)
    parser.add_argument("--stream-v4-compound-gain", type=float, default=0.22)
    parser.add_argument("--stream-v20-dynamic-local-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v20-dynamic-local-min", type=float, default=0.50)
    parser.add_argument("--stream-v20-dynamic-local-max", type=float, default=0.70)
    parser.add_argument("--stream-v20-dynamic-quality-target", type=float, default=0.51)
    parser.add_argument("--stream-v20-dynamic-quality-gain", type=float, default=1.60)
    parser.add_argument("--stream-v20-density-gate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v20-density-low-thr", type=float, default=0.20)
    parser.add_argument("--stream-v20-density-high-thr", type=float, default=0.75)
    parser.add_argument("--stream-v20-density-high-quality-thr", type=float, default=0.0)
    parser.add_argument("--stream-v20-density-low-quality-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v20-density-low-quality-thr", type=float, default=0.37)
    parser.add_argument("--stream-v20-density-low-local", type=float, default=0.60)
    parser.add_argument("--stream-v20-density-mid-local", type=float, default=0.65)
    parser.add_argument("--stream-v20-density-high-local", type=float, default=0.62)
    parser.add_argument("--stream-v20-density-low-delta", type=float, default=1.02)
    parser.add_argument("--stream-v20-density-mid-delta", type=float, default=1.05)
    parser.add_argument("--stream-v20-density-high-delta", type=float, default=1.00)
    parser.add_argument("--stream-v20-density-low-box", type=float, default=0.74)
    parser.add_argument("--stream-v20-density-mid-box", type=float, default=0.75)
    parser.add_argument("--stream-v20-density-high-box", type=float, default=0.70)
    parser.add_argument("--stream-v20-density-low-score-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-score-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-score-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-low-bias-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-bias-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-bias-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-low-scene-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-scene-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-scene-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-low-small-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-small-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-small-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-low-medium-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-medium-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-medium-box-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-low-threshold-relax-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-mid-threshold-relax-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-high-threshold-relax-mul", type=float, default=1.0)
    parser.add_argument("--stream-v20-density-quality-mid-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v20-density-mid-quality-thr", type=float, default=0.505)
    parser.add_argument("--stream-v20-density-mid-density-max", type=float, default=0.55)
    parser.add_argument("--stream-v214-quality-mode", choices=["mean", "topk"], default="mean")
    parser.add_argument("--stream-v214-quality-topk", type=int, default=50)
    parser.add_argument("--stream-v214-quality-count-weight", type=float, default=0.15)
    parser.add_argument("--stream-v214-quality-tail-weight", type=float, default=0.10)
    parser.add_argument("--stream-v142-count-gate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v142-count-low-thr", type=float, default=240.0)
    parser.add_argument("--stream-v142-count-high-thr", type=float, default=260.0)
    parser.add_argument("--stream-v142-count-low-scale", type=float, default=0.35)
    parser.add_argument("--stream-v142-count-mid-scale", type=float, default=0.70)
    parser.add_argument("--stream-v142-count-high-scale", type=float, default=1.15)
    parser.add_argument("--stream-v183-quality-gate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v183-quality-target", type=float, default=0.52)
    parser.add_argument("--stream-v183-quality-gain", type=float, default=1.60)
    parser.add_argument("--stream-v183-quality-high-damp", type=float, default=0.65)
    parser.add_argument("--stream-v183-quality-min", type=float, default=0.75)
    parser.add_argument("--stream-v183-quality-max", type=float, default=1.55)
    parser.add_argument("--stream-v183-box-gain-mul", type=float, default=1.0)
    parser.add_argument("--stream-v183-threshold-relax-gain", type=float, default=0.0)
    parser.add_argument("--stream-v346-query-score-gate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v346-query-score-min-conf", type=float, default=0.03)
    parser.add_argument("--stream-v346-query-score-full-conf", type=float, default=0.14)
    parser.add_argument("--stream-v346-query-score-floor", type=float, default=0.25)
    parser.add_argument("--stream-v349-small-score-gain", type=float, default=0.0)
    parser.add_argument("--stream-v349-medium-score-gain", type=float, default=0.0)
    parser.add_argument("--stream-v355-source-box-stabilize-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v355-small-source-box-mix", type=float, default=0.0)
    parser.add_argument("--stream-v355-medium-source-box-mix", type=float, default=0.0)
    parser.add_argument("--stream-v187-source-anchor-merge-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v187-anchor-iou", type=float, default=0.55)
    parser.add_argument("--stream-v187-anchor-min-score", type=float, default=0.05)
    parser.add_argument("--stream-v187-anchor-score-boost", type=float, default=1.0)
    parser.add_argument("--stream-v187-anchor-box-mix", type=float, default=0.25)
    parser.add_argument("--stream-v187-anchor-max-add", type=int, default=16)
    parser.add_argument("--stream-v190-source-primary-merge-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v190-adapt-iou", type=float, default=0.55)
    parser.add_argument("--stream-v190-adapt-min-score", type=float, default=0.04)
    parser.add_argument("--stream-v190-adapt-score-mul", type=float, default=0.95)
    parser.add_argument("--stream-v190-adapt-score-cap", type=float, default=0.30)
    parser.add_argument("--stream-v190-adapt-max-add", type=int, default=16)
    parser.add_argument("--stream-v216-count-guard-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v216-max-count-ratio", type=float, default=1.08)
    parser.add_argument("--stream-v216-prune-count-ratio", type=float, default=1.06)
    parser.add_argument("--stream-v216-min-score-gain", type=float, default=0.0)
    parser.add_argument("--stream-v216-min-keep", type=int, default=80)
    parser.add_argument("--stream-v170-recall-promotion-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v170-candidate-threshold-scale", type=float, default=0.55)
    parser.add_argument("--stream-v170-candidate-min-score", type=float, default=0.02)
    parser.add_argument("--stream-v170-candidate-score-mul", type=float, default=1.0)
    parser.add_argument("--stream-v170-candidate-score-bias", type=float, default=0.0)
    parser.add_argument("--stream-v170-candidate-score-cap", type=float, default=0.18)
    parser.add_argument("--stream-v170-candidate-max-promote", type=int, default=12)
    parser.add_argument("--stream-v170-candidate-existing-iou", type=float, default=0.62)
    parser.add_argument("--stream-v170-candidate-nms-iou", type=float, default=0.50)
    parser.add_argument("--stream-v170-candidate-min-area", type=float, default=8.0)
    parser.add_argument("--stream-v170-candidate-max-area-ratio", type=float, default=0.60)
    parser.add_argument("--stream-v5-encoder-ffn-strength", type=float, default=0.0008)
    parser.add_argument("--stream-v5-decoder-ffn-strength", type=float, default=0.0012)
    parser.add_argument("--stream-v5-class-head-ffn-strength", type=float, default=0.006)
    parser.add_argument("--stream-v5-box-head-ffn-strength", type=float, default=0.003)
    parser.add_argument("--stream-v5-ffn-clamp", type=float, default=0.006)
    parser.add_argument("--stream-v6-weight-delta-scale", type=float, default=0.00018)
    parser.add_argument("--stream-v6-hook-scope", choices=["all", "full", "late", "last", "last_only", "head", "head_only", "decoder_head", "last_decoder_head"], default="all")
    parser.add_argument("--stream-v6-encoder-weight-scale", type=float, default=0.8)
    parser.add_argument("--stream-v6-decoder-weight-scale", type=float, default=1.0)
    parser.add_argument("--stream-v6-class-weight-scale", type=float, default=1.0)
    parser.add_argument("--stream-v6-box-weight-scale", type=float, default=0.7)
    parser.add_argument("--stream-v6-bias-scale", type=float, default=0.15)
    parser.add_argument("--stream-v6-delta-clamp", type=float, default=0.0008)
    parser.add_argument("--stream-v6-min-threshold-floor", type=float, default=0.0)
    parser.add_argument("--stream-v6-rain-threshold-floor", type=float, default=0.0)
    parser.add_argument("--stream-v6-trainable-delta-rank", type=int, default=0)
    parser.add_argument("--stream-v6-trainable-delta-scale", type=float, default=1.0)
    parser.add_argument("--stream-v6-trainable-bias", action="store_true")
    parser.add_argument("--stream-v6-supervised-warmup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v6-pseudo-warmup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v6-warmup-lr", type=float, default=5e-5)
    parser.add_argument("--stream-v6-warmup-weight-decay", type=float, default=0.01)
    parser.add_argument("--stream-v6-warmup-cls-weight", type=float, default=1.0)
    parser.add_argument("--stream-v6-warmup-box-weight", type=float, default=4.0)
    parser.add_argument("--stream-v6-warmup-giou-weight", type=float, default=1.5)
    parser.add_argument("--stream-v6-warmup-teacher-weight", type=float, default=0.05)
    parser.add_argument("--stream-v6-warmup-grad-clip", type=float, default=1.0)
    parser.add_argument("--stream-v259-weighted-warmup-loss-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v260-warmup-loss-blend-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v260-warmup-extra-cls-weight", type=float, default=0.0)
    parser.add_argument("--stream-v260-warmup-extra-bbox-weight", type=float, default=0.0)
    parser.add_argument("--stream-v260-warmup-extra-giou-weight", type=float, default=0.0)
    parser.add_argument("--stream-v376-warmup-stability-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v376-warmup-anchor-weight", type=float, default=0.0)
    parser.add_argument("--stream-v376-warmup-small-box-gain", type=float, default=0.0)
    parser.add_argument("--stream-v376-warmup-small-area-px", type=float, default=32.0 * 32.0)
    parser.add_argument("--stream-v397-warmup-source-box-refine-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v397-warmup-source-box-refine-weight", type=float, default=0.0)
    parser.add_argument("--stream-v397-warmup-source-box-refine-iou-floor", type=float, default=0.25)
    parser.add_argument("--stream-v397-warmup-source-box-refine-score-floor", type=float, default=0.10)
    parser.add_argument("--stream-v397-warmup-source-box-refine-l1-weight", type=float, default=1.0)
    parser.add_argument("--stream-v397-warmup-source-box-refine-giou-weight", type=float, default=1.0)
    parser.add_argument("--stream-v401-router-trust-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v401-router-trust-weight", type=float, default=0.0)
    parser.add_argument("--stream-v401-router-anchor-l2-weight", type=float, default=1.0)
    parser.add_argument("--stream-v401-router-max-weight", type=float, default=0.56)
    parser.add_argument("--stream-v401-router-max-penalty-weight", type=float, default=1.0)
    parser.add_argument("--stream-v401-router-entropy-floor", type=float, default=0.0)
    parser.add_argument("--stream-v401-router-entropy-weight", type=float, default=0.0)
    parser.add_argument(
        "--stream-v6-ffn-scope",
        choices=[
            "legacy",
            "full",
            "encoder_last_ffn",
            "decoder_last_ffn",
            "head_last",
            "no_encoder_full",
            "decoder_last_head",
            "encoder_decoder_last",
            "last_all",
        ],
        default="legacy",
    )
    parser.add_argument("--stream-v6-warmup-checkpoint", default="")
    parser.add_argument("--stream-v7-feedback-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stream-v7-feedback-strength", type=float, default=0.35)
    parser.add_argument("--stream-v7-feedback-momentum", type=float, default=0.85)
    parser.add_argument("--stream-v7-feedback-min", type=float, default=0.55)
    parser.add_argument("--stream-v7-feedback-max", type=float, default=1.45)
    parser.add_argument("--stream-v7-count-target", type=float, default=1.25)
    parser.add_argument("--stream-v7-count-penalty", type=float, default=0.20)
    parser.add_argument("--stream-v7-score-gain", type=float, default=1.0)
    parser.add_argument("--stream-v7-encoder-feedback-gain", type=float, default=0.8)
    parser.add_argument("--stream-v7-decoder-feedback-gain", type=float, default=1.0)
    parser.add_argument("--stream-v7-class-feedback-gain", type=float, default=1.1)
    parser.add_argument("--stream-v7-box-feedback-gain", type=float, default=1.0)
    parser.add_argument("--stream-v7-threshold-feedback-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stream-v7-threshold-feedback-strength", type=float, default=0.08)
    parser.add_argument("--stream-v7-threshold-feedback-momentum", type=float, default=0.90)
    parser.add_argument("--stream-v7-threshold-feedback-min", type=float, default=0.96)
    parser.add_argument("--stream-v7-threshold-feedback-max", type=float, default=1.08)
    parser.add_argument("--stream-v8-router-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stream-v8-router-hidden", type=int, default=64)
    parser.add_argument("--stream-v8-router-blend", type=float, default=0.55)
    parser.add_argument("--stream-v8-stage-gate-strength", type=float, default=0.25)
    parser.add_argument("--stream-v8-query-delta-scale", type=float, default=0.25)
    parser.add_argument("--stream-v8-feedback-memory-momentum", type=float, default=0.90)
    parser.add_argument("--stream-v8-scene-aware-nms-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v8-scene-aware-nms-iou", type=float, default=0.70)
    parser.add_argument("--stream-v8-scene-aware-nms-skip-keywords", default="fog,visibility,overcast")
    parser.add_argument("--stream-v9-direct-router-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stream-v9-router-blend", type=float, default=0.70)
    parser.add_argument("--stream-v9-router-temperature", type=float, default=0.26)
    parser.add_argument("--stream-v11-frequency-strength", type=float, default=0.18)
    parser.add_argument("--stream-v11-frequency-radius", type=float, default=1.15)
    parser.add_argument("--stream-v11-edge-strength", type=float, default=0.08)
    parser.add_argument("--stream-v11-dark-boost", type=float, default=0.55)
    parser.add_argument("--stream-v11-max-blend", type=float, default=0.22)
    parser.add_argument("--stream-v12-min-experts", type=int, default=4)
    parser.add_argument("--stream-v30-per-expert-deltas", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v30-init-v-std", type=float, default=0.0)
    parser.add_argument("--stream-v31-expert-alpha-dropout", type=float, default=0.0)
    parser.add_argument("--stream-v31-expert-alpha-temperature", type=float, default=1.0)
    parser.add_argument("--stream-v21-blackbox-coeffs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v21-latent-coeff-strength", type=float, default=0.20)
    parser.add_argument("--stream-v21-train-router-with-grad", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v13-router-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stream-v13-router-hidden", type=int, default=64)
    parser.add_argument("--stream-v13-router-depth", type=int, default=1)
    parser.add_argument(
        "--stream-v13-router-source",
        choices=["pre_ffn", "image", "hybrid", "prompt", "prompt_image", "prompt_hybrid"],
        default="pre_ffn",
    )
    parser.add_argument("--stream-v13-router-prompt", default="source-domain restoration through black-box local expert fusion")
    parser.add_argument("--stream-v13-router-blend", type=float, default=0.70)
    parser.add_argument("--stream-v13-stage-gate-strength", type=float, default=0.20)
    parser.add_argument("--stream-v13-router-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--stream-v25-route-bank-with-pre-ffn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v14-router-hidden", type=int, default=64)
    parser.add_argument("--stream-v14-router-depth", type=int, default=1)
    parser.add_argument("--stream-v14-router-blend", type=float, default=0.70)
    parser.add_argument("--stream-v15-encoder-max-experts", type=int, default=2)
    parser.add_argument("--stream-v15-decoder-max-experts", type=int, default=2)
    parser.add_argument("--stream-v15-class-max-experts", type=int, default=2)
    parser.add_argument("--stream-v15-box-max-experts", type=int, default=2)
    parser.add_argument("--stream-v15-stage-min-experts", type=int, default=2)
    parser.add_argument("--stream-v15-conf-mode", choices=["mean_alpha_max", "stage_mean_max", "stage_max"], default="mean_alpha_max")
    parser.add_argument("--stream-v15-conf-gain", type=float, default=1.0)
    parser.add_argument("--stream-v15-conf-floor", type=float, default=0.0)
    parser.add_argument("--stream-v15-conf-cap", type=float, default=1.0)
    parser.add_argument("--stream-v23-feedback-prior-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v23-prior-similarity-weight", type=float, default=1.0)
    parser.add_argument("--stream-v23-prior-reliability-weight", type=float, default=0.6)
    parser.add_argument("--stream-v23-prior-last-weight", type=float, default=0.25)
    parser.add_argument("--stream-v23-prior-usage-penalty", type=float, default=0.05)
    parser.add_argument("--stream-v23-prior-age-weight", type=float, default=0.04)
    parser.add_argument("--stream-v23-prior-temperature", type=float, default=0.20)
    parser.add_argument("--stream-v23-prototype-jitter", type=float, default=0.0)
    parser.add_argument("--stream-v63-quality-feedback-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v63-quality-score-weight", type=float, default=0.45)
    parser.add_argument("--stream-v63-quality-count-weight", type=float, default=0.25)
    parser.add_argument("--stream-v63-quality-gain-weight", type=float, default=0.20)
    parser.add_argument("--stream-v63-quality-floor", type=float, default=0.20)
    parser.add_argument("--stream-v63-quality-cap", type=float, default=0.90)
    parser.add_argument("--stream-v63-post-feedback-momentum", type=float, default=0.08)
    parser.add_argument("--stream-v48-prefill-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v48-prefill-steps", type=int, default=0)
    parser.add_argument("--stream-v48-prefill-interval", type=int, default=1)
    parser.add_argument("--stream-v48-prefill-quality-floor", type=float, default=0.0)
    parser.add_argument("--stream-v48-creation-tau", type=float, default=0.0)
    parser.add_argument("--stream-v48-low-usage-replace-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v48-low-usage-replace-after", type=int, default=0)
    parser.add_argument("--stream-v48-low-usage-ratio", type=float, default=0.02)
    parser.add_argument("--stream-v74-low-usage-replace-max", type=int, default=0)
    parser.add_argument("--stream-v67-online-expand-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v67-online-expand-until", type=int, default=0)
    parser.add_argument("--stream-v67-online-expand-interval", type=int, default=30)
    parser.add_argument("--stream-v67-online-expand-quality-floor", type=float, default=0.20)
    parser.add_argument("--stream-v99-candidate-pool-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v99-candidate-min-hits", type=int, default=2)
    parser.add_argument("--stream-v99-candidate-match-tau", type=float, default=0.92)
    parser.add_argument("--stream-v99-candidate-activation-quality", type=float, default=0.38)
    parser.add_argument("--stream-v99-candidate-quality-momentum", type=float, default=0.35)
    parser.add_argument("--stream-v99-max-activations", type=int, default=4)
    parser.add_argument("--stream-v99-replace-quality-gap", type=float, default=0.08)
    parser.add_argument("--stream-v99-prior-similarity-reliability-weight", type=float, default=0.0)
    parser.add_argument("--stream-v288-candidate-force-replace-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v288-candidate-force-quality-gap", type=float, default=0.02)
    parser.add_argument("--stream-v288-candidate-force-max-replacements", type=int, default=0)
    parser.add_argument("--stream-v116-quality-write-gate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v116-write-min-quality", type=float, default=0.0)
    parser.add_argument("--stream-v227-protect-warmup-experts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v227-warmup-replace-quality-gap", type=float, default=0.12)
    parser.add_argument("--stream-v281-warmup-extra-cap", type=int, default=0)
    parser.add_argument("--stream-v232-copy-nearest-coeffs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v232-new-coeff-blend", type=float, default=0.20)
    parser.add_argument("--stream-v233-online-candidates-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v236-candidate-pool-online-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v237-periodic-online-candidate-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v237-periodic-candidate-interval", type=int, default=20)
    parser.add_argument("--stream-v237-periodic-candidate-until", type=int, default=0)
    parser.add_argument("--stream-v237-periodic-candidate-quality-floor", type=float, default=0.30)
    parser.add_argument("--stream-v254-quality-router-topk-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v254-quality-router-topk-thr", type=float, default=0.345)
    parser.add_argument("--stream-v254-quality-router-topk", type=int, default=3)
    parser.add_argument("--stream-v270-online-router-train-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v270-online-router-lr", type=float, default=1e-6)
    parser.add_argument("--stream-v270-online-router-weight-decay", type=float, default=0.0)
    parser.add_argument("--stream-v270-online-router-update-every", type=int, default=5)
    parser.add_argument("--stream-v270-online-router-grad-clip", type=float, default=0.25)
    parser.add_argument("--stream-v270-online-router-target-temperature", type=float, default=0.20)
    parser.add_argument("--stream-v270-online-router-entropy-weight", type=float, default=0.01)
    parser.add_argument("--stream-v270-online-router-target-entropy", type=float, default=1.05)
    parser.add_argument("--stream-v270-online-router-min-quality", type=float, default=0.20)
    parser.add_argument("--stream-v270-online-router-reward-weight", type=float, default=0.15)
    parser.add_argument("--stream-v270-online-router-policy-weight", type=float, default=0.0)
    parser.add_argument("--stream-v270-online-router-reward-scale", type=float, default=80.0)
    parser.add_argument("--stream-v440-router-guard-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v440-router-uniform-fallback", type=float, default=0.65)
    parser.add_argument("--stream-v440-router-trust-floor", type=float, default=0.30)
    parser.add_argument("--stream-v440-router-trust-cap", type=float, default=0.58)
    parser.add_argument("--stream-v440-router-confident-topk", type=int, default=3)
    parser.add_argument("--stream-v440-router-uncertain-topk", type=int, default=5)
    parser.add_argument("--stream-v441-uniform-static-alpha-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v441-freeze-stage-bank-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v441-feedback-credit-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v441-credit-momentum", type=float, default=0.12)
    parser.add_argument("--stream-v441-credit-reward-scale", type=float, default=20.0)
    parser.add_argument("--stream-v441-credit-clip", type=float, default=1.0)
    parser.add_argument("--stream-v441-prior-credit-weight", type=float, default=0.0)
    parser.add_argument("--stream-v441-target-similarity-weight", type=float, default=1.0)
    parser.add_argument("--stream-v441-target-reliability-weight", type=float, default=0.85)
    parser.add_argument("--stream-v441-target-last-weight", type=float, default=0.35)
    parser.add_argument("--stream-v441-target-usage-penalty", type=float, default=0.08)
    parser.add_argument("--stream-v441-target-age-penalty", type=float, default=0.04)
    parser.add_argument("--stream-v441-target-credit-weight", type=float, default=0.0)
    parser.add_argument("--stream-v442-teacher-consistency-feedback-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v442-teacher-consistency-weight", type=float, default=0.10)
    parser.add_argument("--stream-v442-teacher-match-iou", type=float, default=0.50)
    parser.add_argument("--stream-v442-prototype-guard-fallback-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v442-prototype-guard-weight", type=float, default=0.65)
    parser.add_argument("--stream-v445-selective-static-anchor-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v445-selective-static-quality-thr", type=float, default=0.30)
    parser.add_argument("--stream-v445-selective-static-trust-thr", type=float, default=0.06)
    parser.add_argument("--stream-v445-selective-static-strength", type=float, default=0.85)
    parser.add_argument("--stream-v448-stage-static-anchor-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v448-encoder-static-strength", type=float, default=1.0)
    parser.add_argument("--stream-v448-decoder-static-strength", type=float, default=1.0)
    parser.add_argument("--stream-v448-class-static-strength", type=float, default=1.0)
    parser.add_argument("--stream-v448-box-static-strength", type=float, default=1.0)
    parser.add_argument("--stream-v449-router-warmup-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v449-router-warmup-lr", type=float, default=2e-6)
    parser.add_argument("--stream-v449-router-warmup-weight-decay", type=float, default=0.0)
    parser.add_argument("--stream-v449-router-warmup-grad-clip", type=float, default=0.20)
    parser.add_argument("--stream-v449-router-warmup-min-quality", type=float, default=0.24)
    parser.add_argument("--stream-v449-router-warmup-max-steps", type=int, default=0)
    parser.add_argument("--stream-v449-router-warmup-entropy-weight", type=float, default=0.006)
    parser.add_argument("--stream-v449-router-warmup-target-entropy", type=float, default=1.08)
    parser.add_argument("--stream-v449-router-warmup-target-temperature", type=float, default=0.85)
    parser.add_argument("--stream-v450-router-target-nearest-boost", type=float, default=0.0)
    parser.add_argument("--stream-v451-router-quality-contrast-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stream-v451-target-similarity-weight", type=float, default=1.20)
    parser.add_argument("--stream-v451-target-reliability-weight", type=float, default=0.90)
    parser.add_argument("--stream-v451-target-credit-weight", type=float, default=0.70)
    parser.add_argument("--stream-v451-target-last-weight", type=float, default=0.25)
    parser.add_argument("--stream-v451-target-usage-penalty", type=float, default=0.12)
    parser.add_argument("--stream-v451-target-age-penalty", type=float, default=0.06)
    parser.add_argument("--stream-v451-target-temperature", type=float, default=0.55)
    parser.add_argument("--stream-v451-target-top-boost", type=float, default=0.25)
    parser.add_argument("--stream-v451-target-uniform-mix", type=float, default=0.04)
    parser.add_argument("--stream-v446-singlepass-quality", type=float, default=0.50)
    parser.add_argument("--stream-v446-initial-route-conf", type=float, default=0.34)
    parser.add_argument("--stream-v446-feedback-momentum", type=float, default=0.03)
    parser.add_argument("--stream-v446-image-query-blend", type=float, default=0.0)
    parser.add_argument("--warmup-images-per-bucket", type=int, default=0)
    parser.add_argument("--warmup-pseudo-conf-thr", type=float, default=0.50)
    parser.add_argument("--warmup-pseudo-topk", type=int, default=20)
    parser.add_argument("--warmup-pseudo-nms-iou", type=float, default=0.50)
    parser.add_argument("--warmup-steps", type=int, default=0, help="Global cap on effective warm-up update steps; 0 disables the cap.")
    parser.add_argument("--warmup-stability-weight", type=float, default=1.0)
    parser.add_argument(
        "--warmup-quality-filter",
        choices=[
            "none",
            "top70",
            "top50",
            "top30",
            "stable_top70",
            "stable_top50",
            "stable_top30",
            "stable_top70_smallmix",
            "stable_top50_smallmix",
            "stable_top30_smallmix",
            "stable_top70_diverse",
            "stable_top50_diverse",
            "stable_top30_diverse",
            "stable_top70_densehard",
            "stable_top50_densehard",
            "stable_top30_densehard",
        ],
        default="none",
        help="Filter warm-up images by frozen-detector prediction quality before taking warmup-images-per-bucket.",
    )
    parser.add_argument(
        "--warmup-quality-min-score",
        type=float,
        default=0.0,
        help="Optional minimum warm-up quality score; if it removes all candidates, falls back to ranked top candidates.",
    )
    parser.add_argument(
        "--warmup-quality-candidate-limit",
        type=int,
        default=0,
        help="Optional cap on warm-up candidates scored per bucket; 0 keeps the historical full-bucket scoring behavior.",
    )
    parser.add_argument(
        "--warmup-quality-cache-dir",
        default="",
        help="Optional directory for reusing warm-up candidate quality scores across repeated filter sweeps.",
    )
    parser.add_argument(
        "--warmup-quality-use-preprocessed-input",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Score warm-up candidates after detector-side input preprocessing so filtering matches the evaluation path.",
    )
    args = parser.parse_args()
    _apply_config_to_args(parser, args, sys.argv[1:])

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if bool(args.global_gpu_profile) and device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    output_dir = Path(args.output_dir)
    model_build_started = time.perf_counter()
    detector = _build_detector(args, device)
    model_build_time_s = time.perf_counter() - model_build_started
    if bool(args.eval_only_no_update):
        _set_retention_eval_mode(detector, True)
    if args.stream_v6_warmup_checkpoint and hasattr(detector, "load_stream_v6_checkpoint"):
        load_result = detector.load_stream_v6_checkpoint(args.stream_v6_warmup_checkpoint)
        print(json.dumps({"stream_v6_warmup_checkpoint": args.stream_v6_warmup_checkpoint, **load_result}, ensure_ascii=False))
    method = args.method_name or args.detector
    rows = []
    class_metric_rows: list[dict[str, Any]] = []
    entries = list(_entries(Path(args.summary), output_dir / "_manifest_annotations", args.source_ann))
    warmup_rows = []
    preadapt_rows = []
    if int(args.preadapt_images_per_bucket) > 0 and str(args.preadapt_summary).strip():
        preadapt_root = str(args.preadapt_image_root or args.image_root)
        preadapt_entries = list(
            _entries(
                Path(args.preadapt_summary),
                output_dir / "_preadapt_manifest_annotations",
                args.source_ann,
            )
        )
        saved_warmup_images = int(args.warmup_images_per_bucket)
        args.warmup_images_per_bucket = int(args.preadapt_images_per_bucket)
        try:
            for entry in preadapt_entries:
                warmup_info = _warmup_ann(
                    detector,
                    entry["ann_file"],
                    preadapt_root,
                    args,
                    bucket=str(entry.get("bucket", "")),
                    dimension=str(entry.get("dimension", "")),
                )
                preadapt_rows.append(
                    {
                        "bucket": entry["bucket"],
                        "dimension": entry.get("dimension", ""),
                        **warmup_info,
                    }
                )
        finally:
            args.warmup_images_per_bucket = saved_warmup_images
        _write_csv(preadapt_rows, output_dir / "preadapt_summary.csv")
        print(
            json.dumps(
                {
                    "preadapt_images": sum(int(row.get("warmup_images", 0)) for row in preadapt_rows),
                    "preadapt_summary": str(args.preadapt_summary),
                    "preadapt_image_root": preadapt_root,
                    "preadapt_csv": str(output_dir / "preadapt_summary.csv"),
                },
                ensure_ascii=False,
            )
        )
    if int(args.warmup_images_per_bucket) > 0:
        for entry in entries:
            warmup_info = _warmup_ann(
                detector,
                entry["ann_file"],
                args.image_root,
                args,
                bucket=str(entry.get("bucket", "")),
                dimension=str(entry.get("dimension", "")),
            )
            warmup_rows.append(
                {
                    "bucket": entry["bucket"],
                    "dimension": entry.get("dimension", ""),
                    **warmup_info,
                }
            )
        _write_csv(warmup_rows, output_dir / "warmup_summary.csv")
        print(
            json.dumps(
                {
                    "warmup_images": sum(int(row.get("warmup_images", 0)) for row in warmup_rows),
                    "warmup_filter": str(args.warmup_quality_filter),
                    "warmup_csv": str(output_dir / "warmup_summary.csv"),
                },
                ensure_ascii=False,
            )
        )
    evaluation_started = time.perf_counter()
    repeat_rounds = max(1, int(args.repeat_rounds))
    round_summary_rows: list[dict[str, Any]] = []
    calibration_bin_rows: list[dict[str, Any]] = []
    continual_stop = {
        "enabled": int(args.stop_if_stable_after_round) > 1,
        "stop_after_round": int(args.stop_if_stable_after_round),
        "tolerance": float(args.stop_if_stable_tolerance),
        "stopped_early": False,
    }
    for round_idx in range(1, repeat_rounds + 1):
        round_rows: list[dict[str, Any]] = []
        if str(args.stream_order) == "bucket":
            for entry in entries:
                metrics = _evaluate_ann(
                    detector,
                    entry["ann_file"],
                    args.image_root,
                    args,
                    device,
                    bucket=str(entry.get("bucket", "")),
                    dimension=str(entry.get("dimension", "")),
                )
                per_class_rows = metrics.pop("_class_rows", [])
                calibration_bins = metrics.pop("_calibration_bins", [])
                evaluated_images = int(metrics.pop("evaluated_images", entry.get("images", 0)))
                row = {
                    "detector": args.detector,
                    "method": method,
                    "round": round_idx,
                    "bucket": entry["bucket"],
                    "dimension": entry.get("dimension", ""),
                    "images": evaluated_images,
                    "manifest_images": entry.get("images", 0),
                    **metrics,
                }
                rows.append(row)
                round_rows.append(row)
                for bin_row in calibration_bins:
                    calibration_bin_rows.append(
                        {
                            "detector": args.detector,
                            "method": method,
                            "round": round_idx,
                            "bucket": entry["bucket"],
                            "dimension": entry.get("dimension", ""),
                            **bin_row,
                        }
                    )
                for class_row in per_class_rows:
                    class_metric_rows.append(
                        {
                            "detector": args.detector,
                            "method": method,
                            "round": round_idx,
                            "bucket": entry["bucket"],
                            "dimension": entry.get("dimension", ""),
                            "images": evaluated_images,
                            **class_row,
                        }
                    )
                print(json.dumps(row, ensure_ascii=False))
        else:
            stream_rows, stream_class_rows = _evaluate_stream_entries(detector, entries, args.image_root, args, device, round_idx)
            for row in stream_rows:
                row.pop("_calibration_bins", None)
                rows.append(row)
                round_rows.append(row)
                print(json.dumps(row, ensure_ascii=False))
            class_metric_rows.extend(stream_class_rows)
        if round_rows:
            round_avg = _average_row(round_rows, args.detector, method, round_idx)
            round_summary_rows.append(round_avg)
            print(json.dumps({"round": round_idx, "average": round_avg}, ensure_ascii=False))
            if (
                int(args.stop_if_stable_after_round) > 1
                and round_idx >= int(args.stop_if_stable_after_round)
                and round_summary_rows
            ):
                first_round = round_summary_rows[0]
                differences = {
                    metric: abs(float(round_avg.get(metric, 0.0)) - float(first_round.get(metric, 0.0)))
                    for metric in ("AP", "AP50", "AP75")
                }
                continual_stop["differences_from_round_1"] = differences
                if all(value < float(args.stop_if_stable_tolerance) for value in differences.values()):
                    continual_stop["stopped_early"] = True
                    continual_stop["stopped_at_round"] = round_idx
                    print(json.dumps({"continual_early_stop": continual_stop}, ensure_ascii=False))
                    break
    if rows:
        rows.append(_average_row(rows, args.detector, method, "all"))
    _write_csv(rows, output_dir / "summary.csv")
    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    _write_csv(round_summary_rows, output_dir / "round_summary.csv")
    (output_dir / "round_summary.json").write_text(json.dumps(round_summary_rows, indent=2))
    (output_dir / "continual_stop_summary.json").write_text(json.dumps(continual_stop, indent=2))
    if bool(args.save_calibration_bins):
        _write_csv(calibration_bin_rows, output_dir / "calibration_bins.csv")
        (output_dir / "calibration_bins.json").write_text(json.dumps(calibration_bin_rows, indent=2))
    record_rounds = {int(item) for item in str(args.record_rounds).split(",") if item.strip().isdigit()}
    _write_csv([row for row in round_summary_rows if int(row.get("round", 0)) in record_rounds], output_dir / "recorded_rounds_summary.csv")
    retention_rows: list[dict[str, Any]] = []
    if str(args.retention_summary).strip():
        retention_root = str(args.retention_image_root or args.image_root)
        retention_source_ann = str(args.retention_source_ann or args.source_ann)
        retention_entries = list(
            _entries(
                Path(args.retention_summary),
                output_dir / "_retention_manifest_annotations",
                retention_source_ann,
            )
        )
        _set_retention_eval_mode(detector, True)
        try:
            for entry in retention_entries:
                metrics = _evaluate_ann(
                    detector,
                    entry["ann_file"],
                    retention_root,
                    args,
                    device,
                    bucket=str(entry.get("bucket", "")),
                    dimension=str(entry.get("dimension", "")),
                )
                metrics.pop("_class_rows", None)
                metrics.pop("_calibration_bins", None)
                evaluated_images = int(metrics.pop("evaluated_images", entry.get("images", 0)))
                row = {
                    "detector": args.detector,
                    "method": method,
                    "round": "retention",
                    "bucket": entry["bucket"],
                    "dimension": entry.get("dimension", ""),
                    "images": evaluated_images,
                    "manifest_images": entry.get("images", 0),
                    **metrics,
                }
                retention_rows.append(row)
                print(json.dumps({"retention": row}, ensure_ascii=False))
        finally:
            _set_retention_eval_mode(detector, False)
        if retention_rows:
            retention_rows.append(_average_row(retention_rows, args.detector, method, "retention"))
        _write_csv(retention_rows, output_dir / "retention_summary.csv")
        (output_dir / "retention_summary.json").write_text(json.dumps(retention_rows, indent=2))
    if args.class_bucket_metrics:
        _write_csv(class_metric_rows, output_dir / "class_bucket_metrics.csv")
        (output_dir / "class_bucket_metrics.json").write_text(json.dumps(class_metric_rows, indent=2))
        _write_csv(_class_wide_rows(class_metric_rows, "AP"), output_dir / "class_bucket_table_AP.csv")
        _write_csv(_class_wide_rows(class_metric_rows, "AP50"), output_dir / "class_bucket_table_AP50.csv")
        _write_csv(_class_wide_rows(class_metric_rows, "AP75"), output_dir / "class_bucket_table_AP75.csv")
    hierarchical = _hierarchical_rows(rows)
    _write_csv(hierarchical, output_dir / "hierarchical_bucket_metrics.csv")
    (output_dir / "hierarchical_bucket_metrics.json").write_text(json.dumps(hierarchical, indent=2))
    _write_csv(_hierarchical_summary_rows(rows), output_dir / "hierarchical_bucket_summary.csv")
    runtime_profile = {
        "model_build_time_s": model_build_time_s,
        "preadapt_time_s": sum(float(row.get("warmup_time_s", 0.0)) for row in preadapt_rows),
        "warmup_time_s": sum(float(row.get("warmup_time_s", 0.0)) for row in warmup_rows),
        "evaluation_and_reporting_time_s": time.perf_counter() - evaluation_started,
        "process_wall_time_s": time.perf_counter() - process_started,
        "peak_ram_mb": _peak_rss_mb(),
    }
    if bool(args.global_gpu_profile) and device.type == "cuda":
        torch.cuda.synchronize(device)
        runtime_profile.update(
            {
                "peak_gpu_allocated_mb": float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)),
                "peak_gpu_reserved_mb": float(torch.cuda.max_memory_reserved(device) / (1024 * 1024)),
                "gpu_allocated_end_mb": float(torch.cuda.memory_allocated(device) / (1024 * 1024)),
                "gpu_reserved_end_mb": float(torch.cuda.memory_reserved(device) / (1024 * 1024)),
            }
        )
    (output_dir / "runtime_profile.json").write_text(json.dumps(runtime_profile, indent=2))
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "summary_csv": str(output_dir / "summary.csv"),
                "retention_csv": str(output_dir / "retention_summary.csv") if retention_rows else "",
                "runtime_profile_json": str(output_dir / "runtime_profile.json"),
                "rows": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
