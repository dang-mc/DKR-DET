"""True gradient warm-up for RT-DETRv2 stream_v6 local MLP delta experts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml
from PIL import Image, ImageEnhance, ImageFilter
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision.ops import generalized_box_iou, nms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.bdd100k import CocoStyleDetectionDataset, collate_detection_batch
from src.utils.metrics import evaluate_map
from tools.paper_protocol_io import entries as _entries
from tools.eval_external_coco_detector import (
    BDD_TO_COCO80,
    HFRTDetrV2StreamV6,
    HFRTDetrV2StreamV7,
    HFRTDetrV2StreamV8,
    HFRTDetrV2StreamV9,
    HFRTDetrV2StreamV10,
    HFRTDetrV2StreamV11,
    HFRTDetrV2StreamV12,
    HFRTDetrV2StreamV13,
    HFRTDetrV2StreamV14,
    HFRTDetrV2StreamV15,
)


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1).clamp(0.0, 1.0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _make_args(cfg: dict[str, Any], cli: argparse.Namespace) -> argparse.Namespace:
    defaults = {
        "model_id": cfg.get("model_id", "PekingU/rtdetr_v2_r50vd"),
        "stream_v2_max_experts": 8,
        "stream_v2_tau_new_expert": 0.72,
        "stream_v2_router_temperature": 0.30,
        "stream_v2_score_strength": 0.05,
        "stream_v2_box_strength": 0.0,
        "stream_v2_threshold_scale": 1.0,
        "stream_v2_nms_iou": 1.0,
        "stream_v2_topk": 0,
        "stream_v2_sparse_count": 20.0,
        "stream_v2_adapt_stage": "pre_postprocess",
        "stream_v2_mapped_class_bias": 0.04,
        "stream_v2_unmapped_class_suppression": 0.04,
        "stream_v2_pre_box_size_strength": 0.0,
        "stream_v2_pre_box_size_clamp": 0.04,
        "stream_v3_input_strength": 0.25,
        "stream_v3_input_sharpness": 0.70,
        "stream_v3_input_contrast": 0.25,
        "stream_v3_input_dark_gamma": 0.86,
        "stream_v3_input_dark_threshold": 0.36,
        "stream_v3_encoder_strength": 0.012,
        "stream_v3_encoder_clamp": 0.018,
        "stream_v4_global_weight": 0.35,
        "stream_v4_local_weight": 0.65,
        "stream_v4_scene_prior_strength": 0.45,
        "stream_v4_scene_score_strength": 0.035,
        "stream_v4_scene_box_strength": 0.025,
        "stream_v4_scene_threshold_relax": 0.06,
        "stream_v4_global_max_experts": 8,
        "stream_v4_local_max_experts": 8,
        "stream_v4_total_max_experts": 8,
        "stream_v4_router_topk": 4,
        "stream_v4_tau_new_expert": 0.68,
        "stream_v4_router_temperature": 0.26,
        "stream_v4_min_quality": 0.18,
        "stream_v4_replace_min_calls": 1,
        "stream_v4_replace_min_age": int(cfg.get("stream_v4_replace_min_age", 0)),
        "stream_v4_replace_quality_gap": float(cfg.get("stream_v4_replace_quality_gap", 0.0)),
        "stream_v4_freeze_initial_experts": int(cfg.get("stream_v4_freeze_initial_experts", 0)),
        "stream_v4_small_box_gain": 0.75,
        "stream_v4_compound_gain": 0.22,
        "stream_v5_encoder_ffn_strength": 0.0008,
        "stream_v5_decoder_ffn_strength": 0.0012,
        "stream_v5_class_head_ffn_strength": 0.006,
        "stream_v5_box_head_ffn_strength": 0.003,
        "stream_v5_ffn_clamp": 0.006,
        "stream_v6_weight_delta_scale": 0.00018,
        "stream_v6_encoder_weight_scale": 0.8,
        "stream_v6_decoder_weight_scale": 1.0,
        "stream_v6_class_weight_scale": 1.0,
        "stream_v6_box_weight_scale": 0.7,
        "stream_v6_bias_scale": 0.15,
        "stream_v6_delta_clamp": 0.0008,
        "stream_v6_trainable_delta_rank": int(cli.rank),
        "stream_v6_trainable_delta_scale": float(cli.delta_scale),
        "stream_v6_trainable_bias": bool(cli.trainable_bias),
        "stream_v6_ffn_scope": str(cli.ffn_scope),
        "stream_v30_per_expert_deltas": bool(cfg.get("stream_v30_per_expert_deltas", False)),
        "stream_v30_init_v_std": float(cfg.get("stream_v30_init_v_std", 0.0)),
        "stream_v31_expert_alpha_dropout": float(cfg.get("stream_v31_expert_alpha_dropout", 0.0)),
        "stream_v31_expert_alpha_temperature": float(cfg.get("stream_v31_expert_alpha_temperature", 1.0)),
        "stream_v21_blackbox_coeffs": bool(cfg.get("stream_v21_blackbox_coeffs", False)),
        "stream_v21_latent_coeff_strength": float(cfg.get("stream_v21_latent_coeff_strength", 0.20)),
        "stream_v21_train_router_with_grad": bool(cfg.get("stream_v21_train_router_with_grad", False)),
        "stream_v12_min_experts": int(cfg.get("stream_v12_min_experts", 4)),
        "stream_v13_router_enabled": bool(cfg.get("stream_v13_router_enabled", True)),
        "stream_v13_router_hidden": int(cfg.get("stream_v13_router_hidden", 64)),
        "stream_v13_router_depth": int(cfg.get("stream_v13_router_depth", 1)),
        "stream_v13_router_source": str(cfg.get("stream_v13_router_source", "pre_ffn")),
        "stream_v13_router_prompt": str(cfg.get("stream_v13_router_prompt", "source-domain restoration through black-box local expert fusion")),
        "stream_v13_router_blend": float(cfg.get("stream_v13_router_blend", 0.70)),
        "stream_v13_stage_gate_strength": float(cfg.get("stream_v13_stage_gate_strength", 0.20)),
        "stream_v25_route_bank_with_pre_ffn": bool(cfg.get("stream_v25_route_bank_with_pre_ffn", False)),
        "stream_v14_router_hidden": int(cfg.get("stream_v14_router_hidden", cfg.get("stream_v13_router_hidden", 64))),
        "stream_v14_router_depth": int(cfg.get("stream_v14_router_depth", cfg.get("stream_v13_router_depth", 1))),
        "stream_v14_router_blend": float(cfg.get("stream_v14_router_blend", cfg.get("stream_v13_router_blend", 0.70))),
        "stream_v15_encoder_max_experts": int(cfg.get("stream_v15_encoder_max_experts", 2)),
        "stream_v15_decoder_max_experts": int(cfg.get("stream_v15_decoder_max_experts", 2)),
        "stream_v15_class_max_experts": int(cfg.get("stream_v15_class_max_experts", 2)),
        "stream_v15_box_max_experts": int(cfg.get("stream_v15_box_max_experts", 2)),
        "stream_v15_stage_min_experts": int(cfg.get("stream_v15_stage_min_experts", 2)),
        "stream_v23_feedback_prior_enabled": bool(cfg.get("stream_v23_feedback_prior_enabled", False)),
        "stream_v23_prior_similarity_weight": float(cfg.get("stream_v23_prior_similarity_weight", 1.0)),
        "stream_v23_prior_reliability_weight": float(cfg.get("stream_v23_prior_reliability_weight", 0.6)),
        "stream_v23_prior_last_weight": float(cfg.get("stream_v23_prior_last_weight", 0.25)),
        "stream_v23_prior_usage_penalty": float(cfg.get("stream_v23_prior_usage_penalty", 0.05)),
        "stream_v23_prior_age_weight": float(cfg.get("stream_v23_prior_age_weight", 0.04)),
        "stream_v23_prior_temperature": float(cfg.get("stream_v23_prior_temperature", 0.20)),
        "stream_v23_prototype_jitter": float(cfg.get("stream_v23_prototype_jitter", 0.0)),
        "stream_v63_quality_feedback_enabled": bool(cfg.get("stream_v63_quality_feedback_enabled", False)),
        "stream_v63_quality_score_weight": float(cfg.get("stream_v63_quality_score_weight", 0.45)),
        "stream_v63_quality_count_weight": float(cfg.get("stream_v63_quality_count_weight", 0.25)),
        "stream_v63_quality_gain_weight": float(cfg.get("stream_v63_quality_gain_weight", 0.20)),
        "stream_v63_quality_floor": float(cfg.get("stream_v63_quality_floor", 0.20)),
        "stream_v63_quality_cap": float(cfg.get("stream_v63_quality_cap", 0.90)),
        "stream_v63_post_feedback_momentum": float(cfg.get("stream_v63_post_feedback_momentum", 0.08)),
        "stream_v7_feedback_enabled": bool(cfg.get("stream_v7_feedback_enabled", True)),
        "stream_v7_feedback_strength": float(cfg.get("stream_v7_feedback_strength", 0.35)),
        "stream_v7_feedback_momentum": float(cfg.get("stream_v7_feedback_momentum", 0.85)),
        "stream_v7_feedback_min": float(cfg.get("stream_v7_feedback_min", 0.55)),
        "stream_v7_feedback_max": float(cfg.get("stream_v7_feedback_max", 1.45)),
        "stream_v7_count_target": float(cfg.get("stream_v7_count_target", 1.25)),
        "stream_v7_count_penalty": float(cfg.get("stream_v7_count_penalty", 0.20)),
        "stream_v7_score_gain": float(cfg.get("stream_v7_score_gain", 1.0)),
        "stream_v7_encoder_feedback_gain": float(cfg.get("stream_v7_encoder_feedback_gain", 0.8)),
        "stream_v7_decoder_feedback_gain": float(cfg.get("stream_v7_decoder_feedback_gain", 1.0)),
        "stream_v7_class_feedback_gain": float(cfg.get("stream_v7_class_feedback_gain", 1.1)),
        "stream_v7_box_feedback_gain": float(cfg.get("stream_v7_box_feedback_gain", 1.0)),
        "stream_v7_threshold_feedback_enabled": bool(cfg.get("stream_v7_threshold_feedback_enabled", True)),
        "stream_v7_threshold_feedback_strength": float(cfg.get("stream_v7_threshold_feedback_strength", 0.08)),
        "stream_v7_threshold_feedback_momentum": float(cfg.get("stream_v7_threshold_feedback_momentum", 0.90)),
        "stream_v7_threshold_feedback_min": float(cfg.get("stream_v7_threshold_feedback_min", 0.96)),
        "stream_v7_threshold_feedback_max": float(cfg.get("stream_v7_threshold_feedback_max", 1.08)),
        "stream_v8_router_enabled": bool(cfg.get("stream_v8_router_enabled", True)),
        "stream_v8_router_hidden": int(cfg.get("stream_v8_router_hidden", 64)),
        "stream_v8_router_blend": float(cfg.get("stream_v8_router_blend", 0.55)),
        "stream_v8_stage_gate_strength": float(cfg.get("stream_v8_stage_gate_strength", 0.25)),
        "stream_v8_query_delta_scale": float(cfg.get("stream_v8_query_delta_scale", 0.25)),
        "stream_v8_feedback_memory_momentum": float(cfg.get("stream_v8_feedback_memory_momentum", 0.90)),
        "stream_v9_direct_router_enabled": bool(cfg.get("stream_v9_direct_router_enabled", True)),
        "stream_v9_router_blend": float(cfg.get("stream_v9_router_blend", 0.70)),
        "stream_v9_router_temperature": float(cfg.get("stream_v9_router_temperature", 0.26)),
        "stream_v11_frequency_strength": float(cfg.get("stream_v11_frequency_strength", 0.18)),
        "stream_v11_frequency_radius": float(cfg.get("stream_v11_frequency_radius", 1.15)),
        "stream_v11_edge_strength": float(cfg.get("stream_v11_edge_strength", 0.08)),
        "stream_v11_dark_boost": float(cfg.get("stream_v11_dark_boost", 0.55)),
        "stream_v11_max_blend": float(cfg.get("stream_v11_max_blend", 0.22)),
    }
    for key in list(defaults):
        yaml_key = key.replace("_", "-")
        defaults[key] = cfg.get(key, cfg.get(yaml_key, defaults[key]))
    defaults["stream_v6_trainable_delta_rank"] = int(cli.rank)
    defaults["stream_v6_trainable_delta_scale"] = float(cli.delta_scale)
    defaults["stream_v6_trainable_bias"] = bool(cli.trainable_bias)
    defaults["stream_v6_ffn_scope"] = str(cli.ffn_scope)
    return SimpleNamespace(**defaults)


def _entries_dataset(summary: str, output_dir: Path, source_ann: str) -> list[dict[str, Any]]:
    return list(_entries(Path(summary), output_dir / "_manifest_annotations", source_ann))


def _build_dataset(entries: list[dict[str, Any]], image_root: str, image_size: int, max_images_per_bucket: int) -> torch.utils.data.Dataset:
    datasets = []
    for entry in entries:
        dataset = CocoStyleDetectionDataset(entry["ann_file"], image_root, image_size=(image_size, image_size))
        if max_images_per_bucket > 0 and len(dataset) > max_images_per_bucket:
            dataset = Subset(dataset, list(range(max_images_per_bucket)))
        datasets.append(dataset)
    if not datasets:
        raise RuntimeError("No warm-up annotation entries found.")
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _apply_pil_drift(image: Image.Image, drift_type: str) -> Image.Image:
    if drift_type == "clean":
        return image
    if drift_type == "darkness":
        return ImageEnhance.Brightness(image).enhance(0.45)
    if drift_type == "brightness":
        return ImageEnhance.Brightness(image).enhance(1.25)
    if drift_type == "contrast":
        return ImageEnhance.Contrast(image).enhance(0.55)
    if drift_type == "fog":
        fog = Image.new("RGB", image.size, (205, 205, 205))
        return Image.blend(image.filter(ImageFilter.GaussianBlur(radius=1.2)), fog, 0.38)
    if drift_type == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.6))
    if drift_type == "compound":
        return _apply_pil_drift(_apply_pil_drift(image, "darkness"), "fog")
    return image


def _prepare_teacher_inputs(detector: HFRTDetrV2StreamV6, image: Image.Image) -> dict[str, torch.Tensor]:
    processed, _ = detector._preprocess_image(image)  # type: ignore[attr-defined]
    return detector.processor(images=processed, return_tensors="pt").to(detector.device)  # type: ignore[attr-defined]


def _router_feedback_target(detector: HFRTDetrV2StreamV6, alpha: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    """Build a detached expert-feedback target for the trainable router.

    stream_v13 routes each input by scoring (current pre-FFN latent, expert
    state). This target gives the router an explicit non-random signal: prefer
    experts whose prototype matches the current latent and whose feedback
    metadata says they have been reliable after previous updates.
    """
    bank = getattr(detector, "global_bank", [])
    if not bank or alpha.numel() == 0 or not hasattr(detector, "_v13_router_input"):
        return torch.empty(0, device=alpha.device)
    with torch.no_grad():
        q = getattr(detector, "v13_last_route_q", None)
        if not torch.is_tensor(q) or q.numel() == 0:
            q = detector._v13_router_input(torch.zeros(16, device=alpha.device))  # type: ignore[attr-defined]
        q = torch.nn.functional.normalize(q.to(alpha.device).float(), dim=0)
        n = min(len(bank), int(alpha.numel()))
        total_calls = sum(float(item.get("router_calls", item.get("calls", 0.0))) for item in bank[:n])
        scores = []
        for item in bank[:n]:
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(alpha.device).float()
                if proto.numel() < q.numel():
                    proto = torch.cat((proto, torch.zeros(q.numel() - proto.numel(), device=alpha.device)))
                elif proto.numel() > q.numel():
                    proto = proto[: q.numel()]
                proto = torch.nn.functional.normalize(proto, dim=0)
                similarity = torch.dot(q, proto).clamp(-1.0, 1.0)
            else:
                similarity = torch.zeros((), device=alpha.device)
            reliability = torch.tensor(float(item.get("reliability", 0.5)), device=alpha.device)
            last_weight = torch.tensor(float(item.get("router_last_weight", 0.0)), device=alpha.device)
            usage_ratio = torch.tensor(
                float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0),
                device=alpha.device,
            )
            age = torch.tensor(min(float(getattr(detector, "step", 0) - int(item.get("age", getattr(detector, "step", 0)))) / 500.0, 1.0), device=alpha.device)
            score = (
                similarity / max(float(cfg.get("stream_v13_feedback_temperature", 0.20)), 1e-4)
                + float(cfg.get("stream_v13_feedback_reliability_weight", 1.0)) * (reliability - 0.5)
                + float(cfg.get("stream_v13_feedback_last_weight", 0.25)) * last_weight
                - float(cfg.get("stream_v13_feedback_age_weight", 0.10)) * age
                - float(cfg.get("stream_v13_feedback_usage_penalty", 0.05)) * usage_ratio
            )
            scores.append(score)
        target = torch.softmax(torch.stack(scores), dim=0)
        if alpha.numel() > n:
            padded = torch.zeros_like(alpha)
            padded[:n] = target
            return padded / padded.sum().clamp_min(1e-6)
        return target


def _teacher_pseudo_targets(
    teacher_prob: torch.Tensor,
    teacher_boxes: torch.Tensor,
    mapped: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if teacher_prob.shape[0] != 1 or teacher_boxes.shape[0] != 1:
        return None
    scores, label_pos = teacher_prob[0].max(dim=-1)
    labels = mapped[label_pos]
    boxes = teacher_boxes[0].detach().clamp(0.0, 1.0)
    area = boxes[:, 2].clamp_min(0.0) * boxes[:, 3].clamp_min(0.0)
    conf_thr = float(cfg.get("warmup_pseudo_conf_thr", cfg.get("eftp_tau_conf", 0.35)))
    min_area = float(cfg.get("warmup_pseudo_min_box_area", 1.0e-5))
    max_area = float(cfg.get("warmup_pseudo_max_box_area", 0.95))
    mask = (scores >= conf_thr) & (area >= min_area) & (area <= max_area)
    src = torch.nonzero(mask, as_tuple=False).flatten()
    if src.numel() == 0:
        return None
    topk = int(cfg.get("warmup_pseudo_topk", 40))
    if topk > 0 and src.numel() > topk:
        src = src[scores[src].topk(topk).indices]
    nms_iou = float(cfg.get("warmup_pseudo_nms_iou", 0.65))
    if nms_iou < 1.0 and src.numel() > 1:
        keep = nms(_cxcywh_to_xyxy(boxes[src]), scores[src].detach(), nms_iou)
        src = src[keep]
    min_labels = max(1, int(cfg.get("warmup_pseudo_min_labels", 1)))
    if src.numel() < min_labels:
        return None
    conf = scores[src].detach().clamp(0.0, 1.0)
    conf_power = float(cfg.get("warmup_pseudo_conf_power", 1.0))
    conf_floor = float(cfg.get("warmup_pseudo_conf_floor", 0.20))
    weights = conf_floor + (1.0 - conf_floor) * conf.pow(conf_power)
    return src, boxes[src], labels[src].detach().long(), weights.detach(), conf


def _router_feedback_loss(detector: HFRTDetrV2StreamV6, alpha: torch.Tensor, cfg: dict[str, Any], anchor: torch.Tensor) -> torch.Tensor:
    if hasattr(detector, "v15_stage_banks") and hasattr(detector, "v14_stage_router_alpha"):
        losses = []
        for key, bank in detector.v15_stage_banks.items():  # type: ignore[attr-defined]
            stage_alpha = detector.v14_stage_router_alpha.get(key)  # type: ignore[attr-defined]
            if not torch.is_tensor(stage_alpha) or stage_alpha.numel() == 0 or not bank:
                continue
            target = _router_feedback_target_for_bank(detector, stage_alpha, bank, cfg, key)
            if torch.is_tensor(target) and target.numel() == stage_alpha.numel():
                losses.append(F.kl_div(stage_alpha.clamp_min(1e-8).log(), target.detach(), reduction="sum"))
        if losses:
            return torch.stack(losses).mean()
        return anchor.sum() * 0.0
    target = _router_feedback_target(detector, alpha, cfg)
    if torch.is_tensor(target) and target.numel() == alpha.numel():
        return F.kl_div(alpha.clamp_min(1e-8).log(), target.detach(), reduction="sum")
    return anchor.sum() * 0.0


def _router_policy_log_prob(detector: HFRTDetrV2StreamV6, fallback_alpha: torch.Tensor) -> torch.Tensor:
    """Return a differentiable log-probability for the current routed expert action.

    The router outputs soft expert weights rather than sampling a discrete
    action. For metric-reward warm-up we treat each stage's top routed expert
    as the action while the existing feedback KL still shapes the full mixture.
    """

    log_probs: list[torch.Tensor] = []
    stage_alphas = getattr(detector, "v14_stage_router_alpha", None)
    if isinstance(stage_alphas, dict):
        for stage_alpha in stage_alphas.values():
            if torch.is_tensor(stage_alpha) and stage_alpha.numel() > 1 and stage_alpha.requires_grad:
                selected = stage_alpha.argmax().detach()
                log_probs.append(stage_alpha[selected].clamp_min(1e-8).log())
    if not log_probs and torch.is_tensor(fallback_alpha) and fallback_alpha.numel() > 1 and fallback_alpha.requires_grad:
        selected = fallback_alpha.argmax().detach()
        log_probs.append(fallback_alpha[selected].clamp_min(1e-8).log())
    if log_probs:
        return torch.stack(log_probs).mean()
    return fallback_alpha.sum() * 0.0


def _labels_to_metric_target(labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "labels": labels["class_labels"].detach().cpu().long(),
        "boxes": _cxcywh_to_xyxy(labels["boxes"].detach().cpu().float()),
    }


def _metric_score(metrics: dict[str, float], cfg: dict[str, Any]) -> float:
    return (
        float(cfg.get("stream_v19_metric_rl_ap_weight", 1.0)) * float(metrics.get("AP", 0.0))
        + float(cfg.get("stream_v19_metric_rl_ap50_weight", 0.25)) * float(metrics.get("AP50", 0.0))
        + float(cfg.get("stream_v19_metric_rl_ap75_weight", 0.50)) * float(metrics.get("AP75", 0.0))
    )


def _metric_router_reward(
    detector: HFRTDetrV2StreamV6,
    student: Any,
    base_pred: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    width: int,
    height: int,
    threshold: float,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Compute an evaluator-metric reward for router RL during warm-up.

    This intentionally uses the same mapped prediction/target format as the
    bucket evaluator. It is still a lightweight per-image metric, so it is used
    as a policy reward and not as a differentiable detection loss.
    """

    with torch.no_grad():
        student_pred = detector._postprocess_and_map(student, width, height, threshold)  # type: ignore[attr-defined]
        target = _labels_to_metric_target(labels)
        student_metrics = evaluate_map([student_pred], [target], num_classes=10)
        base_metrics = evaluate_map([base_pred], [target], num_classes=10)
        student_score = _metric_score(student_metrics, cfg)
        base_score = _metric_score(base_metrics, cfg)
        mode = str(cfg.get("stream_v19_metric_rl_reward_mode", "delta")).lower()
        if mode in {"absolute", "student", "score"}:
            reward = student_score
        elif mode in {"clipped_delta", "positive_delta"}:
            reward = max(student_score - base_score, 0.0)
        else:
            reward = student_score - base_score
        scale = float(cfg.get("stream_v19_metric_rl_reward_scale", 1.0))
        reward = max(min(reward * scale, float(cfg.get("stream_v19_metric_rl_reward_clip", 1.0))), -float(cfg.get("stream_v19_metric_rl_reward_clip", 1.0)))
        return {
            "metric_reward": float(reward),
            "metric_student_score": float(student_score),
            "metric_base_score": float(base_score),
            "metric_student_AP": float(student_metrics.get("AP", 0.0)),
            "metric_student_AP50": float(student_metrics.get("AP50", 0.0)),
            "metric_student_AP75": float(student_metrics.get("AP75", 0.0)),
            "metric_base_AP": float(base_metrics.get("AP", 0.0)),
            "metric_base_AP50": float(base_metrics.get("AP50", 0.0)),
            "metric_base_AP75": float(base_metrics.get("AP75", 0.0)),
        }


def _router_feedback_target_for_bank(detector: HFRTDetrV2StreamV6, alpha: torch.Tensor, bank: list[dict[str, Any]], cfg: dict[str, Any], key: str = "") -> torch.Tensor:
    if not bank or alpha.numel() == 0 or not hasattr(detector, "_v13_router_input"):
        return torch.empty(0, device=alpha.device)
    with torch.no_grad():
        stage_q = getattr(detector, "v15_last_stage_q", {})
        q = stage_q.get(key) if isinstance(stage_q, dict) else None
        if not torch.is_tensor(q) or q.numel() == 0:
            q = getattr(detector, "v13_last_route_q", None)
        if not torch.is_tensor(q) or q.numel() == 0:
            q = detector._v13_router_input(torch.zeros(16, device=alpha.device))  # type: ignore[attr-defined]
        q = torch.nn.functional.normalize(q.to(alpha.device).float(), dim=0)
        n = min(len(bank), int(alpha.numel()))
        total_calls = sum(float(item.get("router_calls", item.get("calls", 0.0))) for item in bank[:n])
        scores = []
        for item in bank[:n]:
            proto = item.get("prototype")
            if torch.is_tensor(proto):
                proto = proto.to(alpha.device).float()
                if proto.numel() < q.numel():
                    proto = torch.cat((proto, torch.zeros(q.numel() - proto.numel(), device=alpha.device)))
                elif proto.numel() > q.numel():
                    proto = proto[: q.numel()]
                proto = torch.nn.functional.normalize(proto, dim=0)
                similarity = torch.dot(q, proto).clamp(-1.0, 1.0)
            else:
                similarity = torch.zeros((), device=alpha.device)
            reliability = torch.tensor(float(item.get("reliability", 0.5)), device=alpha.device)
            last_weight = torch.tensor(float(item.get("router_last_weight", 0.0)), device=alpha.device)
            usage_ratio = torch.tensor(float(item.get("router_calls", item.get("calls", 0.0))) / max(total_calls, 1.0), device=alpha.device)
            age = torch.tensor(min(float(getattr(detector, "step", 0) - int(item.get("age", getattr(detector, "step", 0)))) / 500.0, 1.0), device=alpha.device)
            score = (
                similarity / max(float(cfg.get("stream_v13_feedback_temperature", 0.20)), 1e-4)
                + float(cfg.get("stream_v13_feedback_reliability_weight", 1.0)) * (reliability - 0.5)
                + float(cfg.get("stream_v13_feedback_last_weight", 0.25)) * last_weight
                - float(cfg.get("stream_v13_feedback_age_weight", 0.10)) * age
                - float(cfg.get("stream_v13_feedback_usage_penalty", 0.05)) * usage_ratio
            )
            scores.append(score)
        target = torch.softmax(torch.stack(scores), dim=0)
        if alpha.numel() > n:
            padded = torch.zeros_like(alpha)
            padded[:n] = target
            return padded / padded.sum().clamp_min(1e-6)
        return target


def _stream_v6_loss(
    detector: HFRTDetrV2StreamV6,
    student: Any,
    teacher: Any,
    labels: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    metric_router_advantage: float | None = None,
) -> dict[str, torch.Tensor | float]:
    logits = student.logits
    boxes = student.pred_boxes.clamp(0.0, 1.0)
    teacher_logits = teacher.logits.detach()
    teacher_boxes = teacher.pred_boxes.detach().clamp(0.0, 1.0)
    mapped = torch.as_tensor(sorted(BDD_TO_COCO80.values()), device=logits.device, dtype=torch.long)
    teacher_prob = torch.sigmoid(teacher_logits[:, :, mapped])
    student_logit = logits[:, :, mapped]
    loss_teacher = F.binary_cross_entropy_with_logits(student_logit, teacher_prob) + F.l1_loss(boxes, teacher_boxes)
    temperature = float(cfg.get("eftp_teacher_cons_temperature", cfg.get("teacher_cons_temperature", 1.0)))
    teacher_soft = torch.softmax(teacher_logits[:, :, mapped].detach() / max(temperature, 1e-6), dim=-1)
    student_log_soft = torch.log_softmax(student_logit / max(temperature, 1e-6), dim=-1)
    per_query_kl = F.kl_div(student_log_soft, teacher_soft, reduction="none").sum(dim=-1) * (temperature**2)
    teacher_conf = teacher_soft.max(dim=-1).values
    kl_conf_thr = float(cfg.get("eftp_teacher_conf_thr", 0.20))
    kl_ce_tau = float(cfg.get("eftp_ce_filter_tau", 10.0))
    kl_mask = (teacher_conf >= kl_conf_thr) & (per_query_kl.detach() <= kl_ce_tau)
    if bool(kl_mask.any()):
        loss_teacher_kl = per_query_kl[kl_mask].mean()
    else:
        loss_teacher_kl = logits.sum() * 0.0
    student_obj = torch.sigmoid(student_logit).amax(dim=-1)
    teacher_obj = teacher_prob.amax(dim=-1).detach()
    use_gt = bool(cfg.get("warmup_use_gt", True))
    matched_mask = torch.zeros_like(student_obj, dtype=torch.bool)
    matched_count = 0.0
    pseudo_label_count = 0.0
    pseudo_label_conf_mean = logits.sum() * 0.0
    pseudo_label_conf_min = logits.sum() * 0.0
    src: torch.Tensor | None = None
    matched_target_boxes: torch.Tensor | None = None
    matched_target_labels: torch.Tensor | None = None
    supervision_weight: torch.Tensor | None = None
    matched_teacher_conf: torch.Tensor | None = None
    use_teacher_match = False
    if use_gt:
        target_boxes = labels["boxes"].to(boxes.device)
        target_labels = labels["class_labels"].to(logits.device).long()
        coco_labels = []
        valid_target_idx = []
        for index, label in enumerate(target_labels.tolist()):
            coco = BDD_TO_COCO80.get(int(label))
            if coco is not None and coco < logits.shape[-1]:
                coco_labels.append(coco)
                valid_target_idx.append(index)
        if coco_labels:
            target_boxes = target_boxes[torch.as_tensor(valid_target_idx, device=target_boxes.device, dtype=torch.long)]
            coco_labels_t = torch.as_tensor(coco_labels, device=logits.device, dtype=torch.long)
            match_anchor = str(cfg.get("warmup_match_anchor", "student")).strip().lower()
            use_teacher_match = match_anchor in {"source", "teacher", "source_teacher", "frozen_source"}
            with torch.no_grad():
                match_logits = teacher_logits if use_teacher_match else logits.detach()
                match_boxes = teacher_boxes if use_teacher_match else boxes.detach()
                probs = torch.sigmoid(match_logits[0])
                cls_cost = -probs[:, coco_labels_t]
                bbox_cost = torch.cdist(match_boxes[0], target_boxes, p=1)
                giou_cost = -generalized_box_iou(_cxcywh_to_xyxy(match_boxes[0]), _cxcywh_to_xyxy(target_boxes))
                cost = cls_cost + 5.0 * bbox_cost + 2.0 * giou_cost
                src_idx, tgt_idx = linear_sum_assignment(cost.detach().cpu().numpy())
            src = torch.as_tensor(src_idx, device=logits.device, dtype=torch.long)
            tgt = torch.as_tensor(tgt_idx, device=logits.device, dtype=torch.long)
            matched_target_boxes = target_boxes[tgt]
            matched_target_labels = coco_labels_t[tgt]
            supervision_weight = torch.ones(matched_target_labels.shape[0], device=logits.device, dtype=logits.dtype)
            matched_teacher_conf = torch.sigmoid(teacher_logits[0, src, matched_target_labels]).detach()
            match_conf_power = float(cfg.get("warmup_match_teacher_conf_power", 0.0))
            if use_teacher_match and match_conf_power > 0.0:
                conf_floor = float(cfg.get("warmup_match_teacher_conf_floor", 0.25))
                confidence_weight = matched_teacher_conf.clamp(0.0, 1.0).pow(match_conf_power)
                supervision_weight = supervision_weight * (conf_floor + (1.0 - conf_floor) * confidence_weight)
    elif bool(cfg.get("stream_v6_pseudo_warmup", False)):
        pseudo = _teacher_pseudo_targets(teacher_prob, teacher_boxes, mapped, cfg)
        if pseudo is not None:
            src, matched_target_boxes, matched_target_labels, supervision_weight, matched_teacher_conf = pseudo
            use_teacher_match = True
            pseudo_label_count = float(matched_target_labels.numel())
            pseudo_label_conf_mean = matched_teacher_conf.mean()
            pseudo_label_conf_min = matched_teacher_conf.min()
    if (
        src is not None
        and matched_target_boxes is not None
        and matched_target_labels is not None
        and supervision_weight is not None
        and matched_teacher_conf is not None
        and matched_target_labels.numel() > 0
    ):
        matched_logits = logits[0, src]
        matched_boxes = boxes[0, src]
        target_one_hot = torch.zeros_like(matched_logits)
        target_one_hot[torch.arange(matched_target_labels.numel(), device=logits.device), matched_target_labels] = 1.0
        smoothing = float(cfg.get("warmup_pseudo_label_smoothing", 0.0)) if not use_gt else 0.0
        if smoothing > 0.0:
            target_one_hot = target_one_hot * (1.0 - smoothing) + smoothing / max(int(target_one_hot.shape[-1]), 1)
        cls_vec = F.binary_cross_entropy_with_logits(matched_logits, target_one_hot, reduction="none").mean(dim=-1)
        loss_cls = (supervision_weight * cls_vec).sum() / supervision_weight.sum().clamp_min(1.0)
        target_area = (matched_target_boxes[:, 2].clamp_min(0.0) * matched_target_boxes[:, 3].clamp_min(0.0)) * float(512 * 512)
        small_weight = 1.0 + float(cfg.get("stream_v8_small_box_weight_boost", 0.0)) * (target_area < 32.0 * 32.0).float()
        box_weight = small_weight * supervision_weight
        box_l1 = (matched_boxes - matched_target_boxes).abs().mean(dim=-1)
        giou_vec = (1.0 - generalized_box_iou(_cxcywh_to_xyxy(matched_boxes), _cxcywh_to_xyxy(matched_target_boxes)).diag()).clamp_min(0.0)
        loss_box = (box_weight * box_l1).sum() / box_weight.sum().clamp_min(1.0)
        loss_giou = (box_weight * giou_vec).sum() / box_weight.sum().clamp_min(1.0)
        matched_mask[:, src] = True
        matched_count = float(matched_target_labels.numel())
        matched_teacher_conf_mean = matched_teacher_conf.mean()
        match_supervision_weight_mean = supervision_weight.mean()
    else:
        loss_cls = logits.sum() * 0.0
        loss_box = logits.sum() * 0.0
        loss_giou = logits.sum() * 0.0
        use_teacher_match = False
        matched_teacher_conf_mean = logits.sum() * 0.0
        match_supervision_weight_mean = logits.sum() * 0.0
    unmatched_student = student_obj[~matched_mask]
    unmatched_teacher = teacher_obj[~matched_mask]
    if unmatched_student.numel():
        margin = float(cfg.get("stream_v8_unmatched_score_margin", 0.02))
        loss_unmatched_score = F.relu(unmatched_student - unmatched_teacher - margin).mean()
    else:
        loss_unmatched_score = logits.sum() * 0.0
    count_margin = float(cfg.get("stream_v8_count_margin", 0.10))
    student_count_proxy = student_obj.sum(dim=1)
    teacher_count_proxy = teacher_obj.sum(dim=1).detach()
    loss_count = F.relu(student_count_proxy - teacher_count_proxy * (1.0 + count_margin)).square().mean() / max(float(logits.shape[1]), 1.0)
    loss_gate = logits.sum() * 0.0
    if hasattr(detector, "v8_last_stage_gates"):
        gate_targets = {
            "encoder": float(cfg.get("stream_v8_encoder_gate_target", 1.0)),
            "decoder": float(cfg.get("stream_v8_decoder_gate_target", 1.0)),
            "class": float(cfg.get("stream_v8_class_gate_target", 1.0)),
            "box": float(cfg.get("stream_v8_box_gate_target", 1.0)),
        }
        for key, target in gate_targets.items():
            gate = detector.v8_last_stage_gates.get(key)
            if torch.is_tensor(gate):
                loss_gate = loss_gate + (gate - target).square()
    loss_router_entropy = logits.sum() * 0.0
    loss_router_feedback = logits.sum() * 0.0
    loss_router_rl = logits.sum() * 0.0
    router_entropy_value = logits.sum() * 0.0
    router_max_weight = logits.sum() * 0.0
    router_effective_experts = logits.sum() * 0.0
    alpha = getattr(detector, "v6_router_alpha", None)
    if torch.is_tensor(alpha) and alpha.numel() > 1 and alpha.requires_grad:
        entropy = -(alpha * alpha.clamp_min(1e-8).log()).sum()
        router_entropy_value = entropy
        router_max_weight = alpha.max()
        router_effective_experts = entropy.exp()
        target_entropy = float(cfg.get("eftp_router_entropy_target", 1.15))
        loss_router_entropy = (entropy - target_entropy) ** 2
        strategy = str(cfg.get("stream_v19_router_update_strategy", "feedback")).lower()
        if bool(cfg.get("stream_v13_router_feedback_loss", hasattr(detector, "v13_router"))) and strategy not in {"entropy_only"}:
            loss_router_feedback = _router_feedback_loss(detector, alpha, cfg, logits)
        if strategy in {"metric_rl", "metric_feedback_rl", "feedback_metric_rl", "ap_rl", "feedback_ap_rl"}:
            advantage = torch.tensor(float(metric_router_advantage or 0.0), device=alpha.device, dtype=alpha.dtype)
            loss_router_rl = -advantage * _router_policy_log_prob(detector, alpha)
        elif strategy in {"rl", "rl_like", "feedback_rl"}:
            reward = torch.exp(-(loss_teacher_kl.detach() + 0.1 * loss_box.detach() + 0.1 * loss_giou.detach())).clamp(0.0, 1.0)
            loss_router_rl = -reward * _router_policy_log_prob(detector, alpha)
    teacher_feature = getattr(detector, "v19_teacher_feature_vector", None)
    student_feature = getattr(detector, "v19_student_feature_vector", None)
    if torch.is_tensor(teacher_feature) and torch.is_tensor(student_feature) and teacher_feature.numel() == student_feature.numel():
        loss_source_domain = F.mse_loss(student_feature.float(), teacher_feature.detach().float())
    else:
        loss_source_domain = logits.sum() * 0.0
    loss_reg = sum(p.square().mean() for p in detector.stream_v6_trainable_parameters())
    stability = (
        float(cfg.get("warmup_stability_source_weight", 1.0)) * loss_teacher
        + float(cfg.get("warmup_stability_router_entropy_weight", 0.02)) * loss_router_entropy
        + float(cfg.get("warmup_stability_parameter_shift_weight", 0.0025)) * loss_reg
    )
    total = (
        float(cfg.get("warmup_cls_weight", 1.0)) * loss_cls
        + float(cfg.get("warmup_box_weight", 5.0)) * loss_box
        + float(cfg.get("warmup_giou_weight", 2.0)) * loss_giou
        + float(cfg.get("warmup_stability_weight", 0.20)) * stability
        + float(cfg.get("eftp_teacher_kl_weight", 0.20)) * loss_teacher_kl
        + float(cfg.get("stream_v8_unmatched_score_weight", 0.0)) * loss_unmatched_score
        + float(cfg.get("stream_v8_count_loss_weight", 0.0)) * loss_count
        + float(cfg.get("stream_v8_gate_reg_weight", 0.0)) * loss_gate
        + float(cfg.get("stream_v13_router_feedback_weight", 0.05)) * loss_router_feedback
        + float(cfg.get("stream_v19_router_rl_weight", 0.0)) * loss_router_rl
        + float(cfg.get("stream_v19_source_domain_weight", 0.0)) * loss_source_domain
    )
    return {
        "total": total,
        "loss_cls": loss_cls,
        "loss_box": loss_box,
        "loss_giou": loss_giou,
        "loss_teacher": loss_teacher,
        "loss_stability": stability,
        "loss_teacher_kl": loss_teacher_kl,
        "loss_unmatched_score": loss_unmatched_score,
        "loss_count": loss_count,
        "loss_gate": loss_gate,
        "loss_router_entropy": loss_router_entropy,
        "loss_router_feedback": loss_router_feedback,
        "loss_router_rl": loss_router_rl,
        "loss_source_domain": loss_source_domain,
        "router_entropy_value": router_entropy_value,
        "router_max_weight": router_max_weight,
        "router_effective_experts": router_effective_experts,
        "matched": matched_count,
        "warmup_match_teacher": float(use_teacher_match),
        "matched_teacher_conf_mean": matched_teacher_conf_mean,
        "match_supervision_weight_mean": match_supervision_weight_mean,
        "pseudo_label_count": pseudo_label_count,
        "pseudo_label_conf_mean": pseudo_label_conf_mean,
        "pseudo_label_conf_min": pseudo_label_conf_min,
    }


def _save_checkpoint(path: Path, detector: HFRTDetrV2StreamV6, cfg: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stream_v6_state": detector.stream_v6_state_dict(), "config": cfg, "warmup_rows": rows[-20:]}, path)


def _unique_parameters(
    parameters: list[torch.nn.Parameter],
    *,
    trainable_only: bool = True,
) -> list[torch.nn.Parameter]:
    unique: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for parameter in parameters:
        if (trainable_only and not parameter.requires_grad) or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        unique.append(parameter)
    return unique


def _router_parameters(detector: HFRTDetrV2StreamV6) -> list[torch.nn.Parameter]:
    parameters: list[torch.nn.Parameter] = []
    for name in (
        "v14_stage_expert_routers",
        "v13_stage_router",
        "v13_router",
        "v8_router",
    ):
        module = getattr(detector, name, None)
        if isinstance(module, torch.nn.Module):
            parameters.extend(list(module.parameters()))
    return _unique_parameters(parameters, trainable_only=False)


def _parameter_fingerprint(parameters: list[torch.Tensor]) -> tuple[str, float]:
    digest = hashlib.sha256()
    norm_sq = 0.0
    for parameter in parameters:
        tensor = parameter.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
        norm_sq += float(tensor.float().square().sum())
    return digest.hexdigest(), norm_sq**0.5


def main() -> None:
    process_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtdetrv2_stream_v6.yaml")
    parser.add_argument("--bucket-summary", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--source-ann", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-images-per-bucket", type=int, default=120)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--delta-scale", type=float, default=1.0)
    parser.add_argument("--trainable-bias", action="store_true")
    parser.add_argument(
        "--ffn-scope",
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
    parser.add_argument("--drift-types", default="clean,darkness,fog,blur,compound")
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Initialize local deltas, expert banks, and routers from an existing stream checkpoint.",
    )
    parser.add_argument(
        "--router-only",
        action="store_true",
        help="Freeze local delta experts and update only router parameters.",
    )
    parser.add_argument(
        "--skip-empty-targets",
        action="store_true",
        help="Skip samples that have no supported/matched target and count max-steps as effective update steps.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    detector_args = _make_args(cfg, args)
    detector_name = str(cfg.get("detector", cfg.get("detector_type", "rtdetrv2_stream_v6")))
    detector_cls = HFRTDetrV2StreamV6
    if detector_name == "rtdetrv2_stream_v7":
        detector_cls = HFRTDetrV2StreamV7
    elif detector_name == "rtdetrv2_stream_v8":
        detector_cls = HFRTDetrV2StreamV8
    elif detector_name == "rtdetrv2_stream_v9":
        detector_cls = HFRTDetrV2StreamV9
    elif detector_name == "rtdetrv2_stream_v10":
        detector_cls = HFRTDetrV2StreamV10
    elif detector_name == "rtdetrv2_stream_v11":
        detector_cls = HFRTDetrV2StreamV11
    elif detector_name == "rtdetrv2_stream_v12":
        detector_cls = HFRTDetrV2StreamV12
    elif detector_name == "rtdetrv2_stream_v13":
        detector_cls = HFRTDetrV2StreamV13
    elif detector_name == "rtdetrv2_stream_v14":
        detector_cls = HFRTDetrV2StreamV14
    elif detector_name == "rtdetrv2_stream_v15":
        detector_cls = HFRTDetrV2StreamV15
    detector = detector_cls(detector_args.model_id, device, detector_args)
    load_result: dict[str, int] = {}
    if args.init_checkpoint:
        init_checkpoint = Path(args.init_checkpoint)
        if not init_checkpoint.exists():
            raise FileNotFoundError(f"Router warm-up init checkpoint not found: {init_checkpoint}")
        load_result = detector.load_stream_v6_checkpoint(init_checkpoint)
        print(
            json.dumps(
                {
                    "init_checkpoint": str(init_checkpoint),
                    "checkpoint_loaded": True,
                    **load_result,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if bool(cfg.get("stream_v66_warmup_bank_cap_enabled", False)) and hasattr(detector, "v15_stage_max_experts"):
        warmup_caps = {
            "encoder": int(cfg.get("stream_v66_warmup_encoder_experts", cfg.get("stream_v15_stage_min_experts", 2))),
            "decoder": int(cfg.get("stream_v66_warmup_decoder_experts", cfg.get("stream_v15_stage_min_experts", 2))),
            "class": int(cfg.get("stream_v66_warmup_class_experts", cfg.get("stream_v15_stage_min_experts", 2))),
            "box": int(cfg.get("stream_v66_warmup_box_experts", cfg.get("stream_v15_stage_min_experts", 2))),
        }
        detector.v15_stage_max_experts = {key: max(1, value) for key, value in warmup_caps.items()}  # type: ignore[attr-defined]
        detector.v15_stage_min_experts = min(detector.v15_stage_max_experts.values())  # type: ignore[attr-defined]
    all_adaptive_params = _unique_parameters(
        detector.stream_v6_trainable_parameters(),
        trainable_only=False,
    )
    if args.router_only:
        for parameter in all_adaptive_params:
            parameter.requires_grad_(False)
        for parameter in _router_parameters(detector):
            parameter.requires_grad_(True)
        params = _router_parameters(detector)
    else:
        params = _unique_parameters(detector.stream_v6_trainable_parameters())
    if not params:
        mode = "router-only" if args.router_only else "adaptive"
        raise RuntimeError(f"stream_v6 {mode} warm-up found no trainable parameters.")
    if args.router_only:
        optimizer = torch.optim.AdamW(
            params,
            lr=args.lr * float(cfg.get("stream_v13_router_lr_multiplier", 1.0)),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    elif hasattr(detector, "v14_stage_expert_routers"):
        delta_params = [p for p in detector.v6_trainable_deltas.parameters() if p.requires_grad]
        router_params = [p for p in detector.v14_stage_expert_routers.parameters() if p.requires_grad]
        if hasattr(detector, "v13_stage_router"):
            router_params.extend([p for p in detector.v13_stage_router.parameters() if p.requires_grad])
        optimizer = torch.optim.AdamW(
            [
                {"params": delta_params, "lr": args.lr},
                {"params": router_params, "lr": args.lr * float(cfg.get("stream_v13_router_lr_multiplier", 5.0))},
            ],
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    elif hasattr(detector, "v13_router"):
        delta_params = [p for p in detector.v6_trainable_deltas.parameters() if p.requires_grad]
        router_params = [p for p in detector.v13_router.parameters() if p.requires_grad]
        if hasattr(detector, "v13_stage_router"):
            router_params.extend([p for p in detector.v13_stage_router.parameters() if p.requires_grad])
        optimizer = torch.optim.AdamW(
            [
                {"params": delta_params, "lr": args.lr},
                {"params": router_params, "lr": args.lr * float(cfg.get("stream_v13_router_lr_multiplier", 5.0))},
            ],
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    elif hasattr(detector, "v8_router"):
        delta_params = [p for p in detector.v6_trainable_deltas.parameters() if p.requires_grad]
        router_params = [p for p in detector.v8_router.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": delta_params, "lr": args.lr},
                {"params": router_params, "lr": args.lr * float(cfg.get("stream_v8_router_lr_multiplier", 5.0))},
            ],
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=float(cfg.get("weight_decay", 0.01)))
    entries = _entries_dataset(args.bucket_summary, Path(args.output_dir), args.source_ann)
    dataset = _build_dataset(entries, args.image_root, args.image_size, args.max_images_per_bucket)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_detection_batch,
        generator=loader_generator,
    )
    drift_types = [item.strip() for item in args.drift_types.split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    save_every_steps = int(cfg.get("warmup_save_every_steps", 0) or 0)
    snapshot_dir = Path(args.output_dir) / "snapshots"
    initial_parameter_state = [parameter.detach().cpu().clone() for parameter in params]
    initial_parameter_sha256, initial_parameter_norm = _parameter_fingerprint(initial_parameter_state)
    print(
        json.dumps(
            {
                "train_images": len(dataset),
                "entries": len(entries),
                "trainable_params": sum(p.numel() for p in params),
                "router_only": args.router_only,
                "init_checkpoint": args.init_checkpoint,
                "checkpoint_load_result": load_result,
                "save_path": args.save_path,
                "skip_empty_targets": args.skip_empty_targets,
                "seed": args.seed,
                "initial_parameter_sha256": initial_parameter_sha256,
                "initial_parameter_norm": initial_parameter_norm,
            },
            ensure_ascii=False,
        )
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    warmup_started = time.perf_counter()
    global_step = 0
    update_step = 0
    skipped_empty = 0
    metric_reward_ema: float | None = None
    strategy = str(cfg.get("stream_v19_router_update_strategy", "feedback")).lower()
    metric_rl_enabled = strategy in {"metric_rl", "metric_feedback_rl", "feedback_metric_rl", "ap_rl", "feedback_ap_rl"}
    metric_rl_every = max(int(cfg.get("stream_v19_metric_rl_every_steps", 1)), 1)
    metric_rl_start = max(int(cfg.get("stream_v19_metric_rl_start_step", 1)), 1)
    metric_rl_threshold = float(cfg.get("stream_v19_metric_rl_threshold", args.threshold))
    metric_rl_momentum = float(cfg.get("stream_v19_metric_rl_ema_momentum", 0.90))
    for epoch in range(1, args.epochs + 1):
        for batch in loader:
            if args.max_steps and update_step >= args.max_steps:
                break
            global_step += 1
            meta = batch["meta"][0]
            clean_image = Image.open(Path(args.image_root) / meta["file_name"]).convert("RGB")
            drift_type = drift_types[(global_step - 1) % len(drift_types)]
            image = _apply_pil_drift(clean_image, drift_type)
            detector.set_scene_context(str(meta.get("primary_bucket", "")), drift_type)
            detector.model.eval()
            train_router_with_grad = bool(cfg.get("stream_v21_train_router_with_grad", False))
            inputs, route_info, _, _ = detector.prepare_stream_v6_route(
                image,
                args.threshold,
                update_bank=not train_router_with_grad,
            )
            if train_router_with_grad and hasattr(detector, "_route_scene_aware"):
                base_pred = route_info["base_pred"]
                z = detector._drift_embedding(base_pred["scores"], base_pred["boxes"], base_pred["labels"])  # type: ignore[attr-defined]
                quality = detector._prediction_quality(base_pred["scores"])  # type: ignore[attr-defined]
                route_override = detector._route_scene_aware(z, quality)  # type: ignore[attr-defined]
                detector.v6_router_alpha = route_override[0]  # type: ignore[attr-defined]
                detector.v5_route_conf = float(route_override[3].get("fused_router_conf", 0.0))  # type: ignore[attr-defined]
                if detector.v5_route_conf <= 0:  # type: ignore[attr-defined]
                    detector.v5_route_conf = float(route_override[0].max().item()) if route_override[0].numel() else 0.0  # type: ignore[attr-defined]
                detector.v5_scene_factor = float(route_override[3].get("scene_factor", 1.0))  # type: ignore[attr-defined]
            teacher_feature = getattr(detector, "v13_last_feature_vector", torch.zeros(16, device=device)).detach().clone()
            teacher_view = str(cfg.get("warmup_teacher_view", "student")).lower()
            with torch.no_grad():
                detector.v6_hooks_enabled = False
                if teacher_view in {"clean", "original", "source"}:
                    teacher_inputs = _prepare_teacher_inputs(detector, clean_image)
                    teacher = detector.model(**teacher_inputs)
                else:
                    teacher = detector.model(**inputs)
            if hasattr(detector, "_reset_v13_feature_stats"):
                detector._reset_v13_feature_stats()
                detector.v13_feature_capture_enabled = True
            student = detector.forward_stream_v6_student(inputs)
            if hasattr(detector, "_finalize_v13_feature_vector"):
                detector.v13_feature_capture_enabled = False
                student_feature = detector._finalize_v13_feature_vector()
                detector.v19_teacher_feature_vector = teacher_feature
                detector.v19_student_feature_vector = student_feature
            metric_info: dict[str, float] = {}
            metric_advantage: float | None = None
            next_update_step = update_step + 1
            if metric_rl_enabled and next_update_step >= metric_rl_start and (next_update_step - metric_rl_start) % metric_rl_every == 0:
                metric_info = _metric_router_reward(
                    detector,
                    student,
                    route_info["base_pred"],
                    batch["labels"][0],
                    int(route_info["width"]),
                    int(route_info["height"]),
                    metric_rl_threshold,
                    cfg,
                )
                reward = float(metric_info["metric_reward"])
                if metric_reward_ema is None:
                    metric_reward_ema = 0.0 if bool(cfg.get("stream_v19_metric_rl_ema_init_zero", True)) else reward
                metric_advantage = reward - metric_reward_ema
                adv_clip = float(cfg.get("stream_v19_metric_rl_advantage_clip", 0.50))
                metric_advantage = max(min(metric_advantage, adv_clip), -adv_clip)
                metric_reward_ema = metric_rl_momentum * metric_reward_ema + (1.0 - metric_rl_momentum) * reward
                metric_info["metric_reward_ema"] = float(metric_reward_ema)
                metric_info["metric_advantage"] = float(metric_advantage)
                metric_info["metric_rl_threshold"] = float(metric_rl_threshold)
            loss_pack = _stream_v6_loss(detector, student, teacher, batch["labels"][0], cfg, metric_router_advantage=metric_advantage)
            matched = float(loss_pack["matched"])
            if args.skip_empty_targets and matched <= 0.0:
                skipped_empty += 1
                if global_step == 1 or global_step % 20 == 0:
                    print(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "attempt_step": global_step,
                                "update_step": update_step,
                                "drift_type": drift_type,
                                "matched": matched,
                                "skipped_empty": skipped_empty,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                continue
            update_step += 1
            optimizer.zero_grad(set_to_none=True)
            loss_pack["total"].backward()  # type: ignore[union-attr]
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float(cfg.get("grad_clip", 1.0)))
            optimizer.step()
            row = {
                "epoch": epoch,
                "step": update_step,
                "attempt_step": global_step,
                "drift_type": drift_type,
                "loss": float(loss_pack["total"].detach().cpu()),  # type: ignore[union-attr]
                "loss_cls": float(loss_pack["loss_cls"].detach().cpu()),  # type: ignore[union-attr]
                "loss_box": float(loss_pack["loss_box"].detach().cpu()),  # type: ignore[union-attr]
                "loss_giou": float(loss_pack["loss_giou"].detach().cpu()),  # type: ignore[union-attr]
                "loss_teacher": float(loss_pack["loss_teacher"].detach().cpu()),  # type: ignore[union-attr]
                "loss_stability": float(loss_pack["loss_stability"].detach().cpu()),  # type: ignore[union-attr]
                "loss_teacher_kl": float(loss_pack["loss_teacher_kl"].detach().cpu()),  # type: ignore[union-attr]
                "loss_unmatched_score": float(loss_pack["loss_unmatched_score"].detach().cpu()),  # type: ignore[union-attr]
                "loss_count": float(loss_pack["loss_count"].detach().cpu()),  # type: ignore[union-attr]
                "loss_gate": float(loss_pack["loss_gate"].detach().cpu()),  # type: ignore[union-attr]
                "loss_router_entropy": float(loss_pack["loss_router_entropy"].detach().cpu()),  # type: ignore[union-attr]
                "loss_router_feedback": float(loss_pack["loss_router_feedback"].detach().cpu()),  # type: ignore[union-attr]
                "loss_router_rl": float(loss_pack["loss_router_rl"].detach().cpu()),  # type: ignore[union-attr]
                "loss_source_domain": float(loss_pack["loss_source_domain"].detach().cpu()),  # type: ignore[union-attr]
                "router_entropy_value": float(loss_pack["router_entropy_value"].detach().cpu()),  # type: ignore[union-attr]
                "router_max_weight": float(loss_pack["router_max_weight"].detach().cpu()),  # type: ignore[union-attr]
                "router_effective_experts": float(loss_pack["router_effective_experts"].detach().cpu()),  # type: ignore[union-attr]
                "warmup_match_teacher": float(loss_pack["warmup_match_teacher"]),
                "matched_teacher_conf_mean": float(loss_pack["matched_teacher_conf_mean"].detach().cpu()),  # type: ignore[union-attr]
                "match_supervision_weight_mean": float(loss_pack["match_supervision_weight_mean"].detach().cpu()),  # type: ignore[union-attr]
                "pseudo_label_count": float(loss_pack["pseudo_label_count"]),
                "pseudo_label_conf_mean": float(loss_pack["pseudo_label_conf_mean"].detach().cpu()),  # type: ignore[union-attr]
                "pseudo_label_conf_min": float(loss_pack["pseudo_label_conf_min"].detach().cpu()),  # type: ignore[union-attr]
                **metric_info,
                "matched": matched,
                "grad_norm": float(grad_norm),
                "skipped_empty": skipped_empty,
                **detector.v6_diag,
            }
            if hasattr(detector, "v14_stage_expert_routers"):
                v14_router_params = [p for p in detector.v14_stage_expert_routers.parameters() if p.requires_grad]
                if hasattr(detector, "v13_stage_router"):
                    v14_router_params.extend([p for p in detector.v13_stage_router.parameters() if p.requires_grad])
                router_grad_sq = sum(float(p.grad.detach().float().square().sum().cpu()) for p in v14_router_params if p.grad is not None)
                row.update(
                    {
                        "v14_stage_router_param_norm": float(sum(p.detach().norm().cpu() for p in detector.v14_stage_expert_routers.parameters())),
                        "v14_router_grad_norm": router_grad_sq ** 0.5,
                        "v14_router_lr_multiplier": float(cfg.get("stream_v13_router_lr_multiplier", 5.0)),
                    }
                )
            elif hasattr(detector, "v13_router"):
                v13_router_params = [p for p in detector.v13_router.parameters() if p.requires_grad]
                if hasattr(detector, "v13_stage_router"):
                    v13_router_params.extend([p for p in detector.v13_stage_router.parameters() if p.requires_grad])
                router_grad_sq = sum(float(p.grad.detach().float().square().sum().cpu()) for p in v13_router_params if p.grad is not None)
                row.update(
                    {
                        "v13_router_param_norm": float(sum(p.detach().norm().cpu() for p in detector.v13_router.parameters())),
                        "v13_stage_router_param_norm": float(sum(p.detach().norm().cpu() for p in detector.v13_stage_router.parameters())) if hasattr(detector, "v13_stage_router") else 0.0,
                        "v13_router_grad_norm": router_grad_sq ** 0.5,
                        "v13_router_lr_multiplier": float(cfg.get("stream_v13_router_lr_multiplier", 5.0)),
                    }
                )
            if hasattr(detector, "v8_router"):
                row.update(
                    {
                        "v8_router_param_norm": float(sum(p.detach().norm().cpu() for p in detector.v8_router.parameters())),
                        "v8_router_lr_multiplier": float(cfg.get("stream_v8_router_lr_multiplier", 5.0)),
                    }
                )
            rows.append(row)
            if save_every_steps > 0 and update_step % save_every_steps == 0:
                snapshot_path = snapshot_dir / f"step_{update_step:04d}.pth"
                _save_checkpoint(snapshot_path, detector, cfg, rows)
                row["snapshot_path"] = str(snapshot_path)
            if update_step == 1 or update_step % 20 == 0:
                print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.max_steps and update_step >= args.max_steps:
            break
    parameter_update_sq = 0.0
    for initial, parameter in zip(initial_parameter_state, params):
        parameter_update_sq += float((parameter.detach().cpu() - initial).float().square().sum())
    parameter_update_norm = parameter_update_sq ** 0.5
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    warmup_elapsed_s = time.perf_counter() - warmup_started
    process_elapsed_s = time.perf_counter() - process_started
    warmup_peak_allocated_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    warmup_peak_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    _save_checkpoint(Path(args.save_path), detector, cfg, rows)
    _write_csv(Path(args.output_dir) / "warmup_log.csv", rows)
    warmup_summary = {
        "save_path": args.save_path,
        "steps": update_step,
        "attempt_steps": global_step,
        "skipped_empty": skipped_empty,
        "router_only": args.router_only,
        "trainable_params": sum(p.numel() for p in params),
        "seed": args.seed,
        "initial_parameter_sha256": initial_parameter_sha256,
        "initial_parameter_norm": initial_parameter_norm,
        "parameter_update_norm": parameter_update_norm,
        "warmup_peak_allocated_mb": warmup_peak_allocated_mb,
        "warmup_peak_reserved_mb": warmup_peak_reserved_mb,
        "warmup_elapsed_s": warmup_elapsed_s,
        "process_elapsed_s": process_elapsed_s,
        "ms_per_update": 1000.0 * warmup_elapsed_s / max(update_step, 1),
        "ms_per_attempt": 1000.0 * warmup_elapsed_s / max(global_step, 1),
        "last": rows[-1] if rows else {},
    }
    (Path(args.output_dir) / "summary.json").write_text(json.dumps(warmup_summary, indent=2))
    print(
        json.dumps(
            {
                "saved": args.save_path,
                "steps": update_step,
                "attempt_steps": global_step,
                "skipped_empty": skipped_empty,
                "parameter_update_norm": parameter_update_norm,
                "warmup_peak_allocated_mb": warmup_peak_allocated_mb,
                "warmup_peak_reserved_mb": warmup_peak_reserved_mb,
                "warmup_elapsed_s": warmup_elapsed_s,
                "process_elapsed_s": process_elapsed_s,
                "log": str(Path(args.output_dir) / "warmup_log.csv"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
