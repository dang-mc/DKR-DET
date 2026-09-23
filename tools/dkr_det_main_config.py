from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_config_path(path: str | Path, parent: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    root_candidate = ROOT / candidate
    if root_candidate.exists():
        return root_candidate
    if parent is not None:
        parent_candidate = parent / candidate
        if parent_candidate.exists():
            return parent_candidate
    return root_candidate


def load_dkr_det_config(path: str | Path) -> dict[str, Any]:
    cfg_path = _resolve_config_path(path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    inherited = cfg.get("inherits")
    if not inherited:
        return cfg
    parent_cfg = load_dkr_det_config(_resolve_config_path(str(inherited), cfg_path.parent))
    local = {key: value for key, value in cfg.items() if key != "inherits"}
    return _deep_update(parent_cfg, local)


def get_nested(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = cfg
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_nested(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    current = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def parse_override_value(value: str) -> Any:
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def apply_config_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected key=value.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid override {item!r}; empty key.")
        if "." in key:
            set_nested(out, key, parse_override_value(value))
        else:
            out[key] = parse_override_value(value)
    return out


def _setdefault(out: dict[str, Any], key: str, value: Any) -> None:
    if key not in out:
        out[key] = value


def expand_dkr_det_main_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)

    _setdefault(out, "detector", get_nested(cfg, "method.detector_entry", "rtdetrv2_stream_v15"))
    _setdefault(out, "method_name", get_nested(cfg, "method.name", "DKR-Det"))
    _setdefault(out, "model_id", get_nested(cfg, "model.model_id", "PekingU/rtdetr_v2_r50vd"))
    _setdefault(out, "image_size", int(get_nested(cfg, "evaluation.image_size", 512)))
    _setdefault(out, "threshold", float(get_nested(cfg, "evaluation.threshold", 0.2)))
    _setdefault(out, "seed", int(get_nested(cfg, "evaluation.seed", 2026)))

    units = int(get_nested(cfg, "knowledge_bank.units_per_position", 5))
    total_units = int(get_nested(cfg, "knowledge_bank.total_units", units * 4))
    router_hidden = int(get_nested(cfg, "knowledge_router.hidden_dim", 128))
    router_depth = int(get_nested(cfg, "knowledge_router.depth", 2))
    router_temperature = float(get_nested(cfg, "knowledge_router.temperature", 0.12))
    router_top_k = int(get_nested(cfg, "knowledge_router.top_k", 2))
    router_blend = float(get_nested(cfg, "knowledge_router.blend", 0.60))
    module_router_blend = float(get_nested(cfg, "knowledge_router.module_blend", 0.55))
    feedback_enabled = bool(get_nested(cfg, "knowledge_router.feedback.enabled", True))

    _setdefault(out, "stream_v2_max_experts", int(get_nested(cfg, "knowledge_bank.global_units", 8)))
    _setdefault(out, "stream_v2_tau_new_expert", float(get_nested(cfg, "knowledge_bank.new_unit_threshold", 0.72)))
    _setdefault(out, "stream_v2_router_temperature", router_temperature)
    _setdefault(out, "stream_v2_adapt_stage", str(get_nested(cfg, "adaptation.stage", "pre_postprocess")))
    _setdefault(out, "stream_v2_score_strength", float(get_nested(cfg, "adaptation.score_strength", 0.056)))
    _setdefault(out, "stream_v2_mapped_class_bias", float(get_nested(cfg, "adaptation.mapped_class_bias", 0.042)))
    _setdefault(out, "stream_v2_unmapped_class_suppression", float(get_nested(cfg, "adaptation.unmapped_class_suppression", 0.04)))
    _setdefault(out, "stream_v2_sparse_count", int(get_nested(cfg, "adaptation.sparse_count", 18)))
    _setdefault(out, "stream_v2_pre_box_size_strength", float(get_nested(cfg, "adaptation.pre_box_size_strength", 0.0)))
    _setdefault(out, "stream_v2_nms_iou", float(get_nested(cfg, "postprocess.nms_iou", 0.805)))

    input_enabled = bool(get_nested(cfg, "input_drift_cues.enabled", True))
    _setdefault(out, "stream_v3_input_strength", float(get_nested(cfg, "input_drift_cues.strength", 0.25)) if input_enabled else 0.0)
    _setdefault(out, "stream_v3_input_sharpness", float(get_nested(cfg, "input_drift_cues.sharpness", 0.70)) if input_enabled else 0.0)
    _setdefault(out, "stream_v3_input_contrast", float(get_nested(cfg, "input_drift_cues.contrast", 0.25)) if input_enabled else 0.0)
    _setdefault(out, "stream_v3_input_dark_gamma", float(get_nested(cfg, "input_drift_cues.dark_gamma", 0.86)) if input_enabled else 1.0)
    _setdefault(out, "stream_v3_input_dark_threshold", float(get_nested(cfg, "input_drift_cues.dark_threshold", 0.36)))
    _setdefault(out, "stream_v3_encoder_strength", float(get_nested(cfg, "input_drift_cues.encoder_strength", 0.012)) if input_enabled else 0.0)
    _setdefault(out, "stream_v3_encoder_clamp", float(get_nested(cfg, "input_drift_cues.encoder_clamp", 0.018)) if input_enabled else 0.0)
    _setdefault(out, "stream_v360_luminance_adaptive_input_enabled", bool(get_nested(cfg, "input_drift_cues.luminance_adaptive", False)))
    _setdefault(out, "stream_v360_nondark_input_floor", float(get_nested(cfg, "input_drift_cues.nondark_input_floor", 0.65)))
    _setdefault(out, "stream_v365_split_luminance_input_enabled", bool(get_nested(cfg, "input_drift_cues.split_luminance", False)))

    _setdefault(out, "stream_v4_global_weight", float(get_nested(cfg, "adaptation.global_weight", 1.0)))
    _setdefault(out, "stream_v4_local_weight", float(get_nested(cfg, "adaptation.local_weight", 0.0)))
    _setdefault(out, "stream_v4_scene_prior_strength", float(get_nested(cfg, "adaptation.scene_prior_strength", 0.0)))
    _setdefault(out, "stream_v4_scene_score_strength", float(get_nested(cfg, "adaptation.scene_score_strength", 0.024)))
    _setdefault(out, "stream_v4_scene_box_strength", float(get_nested(cfg, "adaptation.scene_box_strength", 0.017)))
    _setdefault(out, "stream_v4_scene_threshold_relax", float(get_nested(cfg, "adaptation.threshold_relax", 0.068)))
    _setdefault(out, "stream_v4_global_max_experts", int(get_nested(cfg, "knowledge_bank.global_units", 8)))
    _setdefault(out, "stream_v4_local_max_experts", int(get_nested(cfg, "knowledge_bank.local_units", 0)))
    _setdefault(out, "stream_v4_total_max_experts", total_units)
    _setdefault(out, "stream_v4_router_topk", router_top_k)
    _setdefault(out, "stream_v4_tau_new_expert", float(get_nested(cfg, "knowledge_bank.module_new_unit_threshold", 0.82)))
    _setdefault(out, "stream_v4_router_temperature", router_temperature)
    _setdefault(out, "stream_v4_min_quality", float(get_nested(cfg, "knowledge_bank.min_quality", 0.18)))
    _setdefault(out, "stream_v4_replace_min_calls", int(get_nested(cfg, "knowledge_bank.replacement.min_calls", 1)))
    _setdefault(out, "stream_v4_replace_min_age", int(get_nested(cfg, "knowledge_bank.replacement.min_age", 0)))
    _setdefault(out, "stream_v4_replace_quality_gap", float(get_nested(cfg, "knowledge_bank.replacement.quality_gap", 0.0)))
    _setdefault(out, "stream_v4_freeze_initial_experts", int(get_nested(cfg, "knowledge_bank.freeze_initial_units", 0)))
    _setdefault(out, "stream_v4_small_box_gain", float(get_nested(cfg, "adaptation.small_box_gain", 0.70)))
    _setdefault(out, "stream_v4_compound_gain", float(get_nested(cfg, "adaptation.compound_gain", 0.0)))
    _setdefault(out, "stream_v12_min_experts", int(get_nested(cfg, "knowledge_bank.min_units", 8)))

    _setdefault(out, "stream_v13_router_enabled", bool(get_nested(cfg, "knowledge_router.enabled", True)))
    _setdefault(out, "stream_v13_router_hidden", router_hidden)
    _setdefault(out, "stream_v13_router_depth", router_depth)
    _setdefault(out, "stream_v13_router_source", str(get_nested(cfg, "knowledge_router.source", "pre_ffn")) if feedback_enabled else "image")
    _setdefault(out, "stream_v13_router_prompt", str(get_nested(cfg, "knowledge_router.prompt", "source_prompt")))
    _setdefault(out, "stream_v13_router_blend", router_blend if feedback_enabled else 0.0)
    _setdefault(out, "stream_v13_stage_gate_strength", float(get_nested(cfg, "knowledge_router.stage_gate_strength", 0.16)) if feedback_enabled else 0.0)
    _setdefault(out, "stream_v13_router_lr_multiplier", float(get_nested(cfg, "knowledge_router.lr_multiplier", 5.0)))
    _setdefault(out, "stream_v13_router_feedback_loss", bool(get_nested(cfg, "knowledge_router.feedback.loss", True)) and feedback_enabled)
    _setdefault(out, "stream_v13_router_feedback_weight", float(get_nested(cfg, "knowledge_router.feedback.weight", 0.05)) if feedback_enabled else 0.0)
    _setdefault(out, "stream_v13_feedback_temperature", float(get_nested(cfg, "knowledge_router.feedback.temperature", 0.20)))
    _setdefault(out, "stream_v13_feedback_reliability_weight", float(get_nested(cfg, "knowledge_router.feedback.reliability_weight", 1.0)))
    _setdefault(out, "stream_v13_feedback_last_weight", float(get_nested(cfg, "knowledge_router.feedback.last_weight", 0.25)))
    _setdefault(out, "stream_v13_feedback_age_weight", float(get_nested(cfg, "knowledge_router.feedback.age_weight", 0.10)))
    _setdefault(out, "stream_v13_feedback_usage_penalty", float(get_nested(cfg, "knowledge_router.feedback.usage_penalty", 0.05)))
    _setdefault(out, "stream_v14_router_hidden", router_hidden)
    _setdefault(out, "stream_v14_router_depth", router_depth)
    _setdefault(out, "stream_v14_router_blend", module_router_blend if feedback_enabled else 0.0)

    positions = get_nested(cfg, "knowledge_bank.positions", {})
    _setdefault(out, "stream_v15_encoder_max_experts", int(get_nested(positions, "encoder.units", units)))
    _setdefault(out, "stream_v15_decoder_max_experts", int(get_nested(positions, "decoder.units", units)))
    _setdefault(out, "stream_v15_class_max_experts", int(get_nested(positions, "class_head.units", units)))
    _setdefault(out, "stream_v15_box_max_experts", int(get_nested(positions, "box_head.units", units)))
    _setdefault(out, "stream_v15_stage_min_experts", units)
    _setdefault(out, "stream_v15_conf_mode", str(get_nested(cfg, "knowledge_router.confidence.mode", "stage_mean_max")))
    _setdefault(out, "stream_v15_conf_gain", float(get_nested(cfg, "knowledge_router.confidence.gain", 1.45)))
    _setdefault(out, "stream_v15_conf_floor", float(get_nested(cfg, "knowledge_router.confidence.floor", 0.68)))
    _setdefault(out, "stream_v15_conf_cap", float(get_nested(cfg, "knowledge_router.confidence.cap", 0.88)))

    _setdefault(out, "stream_v21_blackbox_coeffs", bool(get_nested(cfg, "knowledge_bank.blackbox_coefficients", True)) and feedback_enabled)
    _setdefault(out, "stream_v21_latent_coeff_strength", float(get_nested(cfg, "knowledge_bank.latent_coeff_strength", 0.24)) if feedback_enabled else 0.0)

    _setdefault(out, "stream_v6_weight_delta_scale", float(get_nested(cfg, "local_delta.weight_delta_scale", 0.00031)))
    _setdefault(out, "stream_v6_encoder_weight_scale", float(get_nested(cfg, "local_delta.encoder_weight_scale", 0.75)))
    _setdefault(out, "stream_v6_decoder_weight_scale", float(get_nested(cfg, "local_delta.decoder_weight_scale", 1.05)))
    _setdefault(out, "stream_v6_class_weight_scale", float(get_nested(cfg, "local_delta.class_weight_scale", 1.02)))
    _setdefault(out, "stream_v6_box_weight_scale", float(get_nested(cfg, "local_delta.box_weight_scale", 0.82)))
    _setdefault(out, "stream_v6_bias_scale", float(get_nested(cfg, "local_delta.bias_scale", 0.15)))
    _setdefault(out, "stream_v6_delta_clamp", float(get_nested(cfg, "local_delta.clamp", 0.0017)))
    _setdefault(out, "stream_v6_trainable_delta_rank", int(get_nested(cfg, "local_delta.rank", 20)))
    _setdefault(out, "stream_v6_trainable_delta_scale", float(get_nested(cfg, "local_delta.scale", 3.0)))
    _setdefault(out, "stream_v6_ffn_scope", str(get_nested(cfg, "local_delta.scope", "full")))
    warmup_enabled = bool(get_nested(cfg, "warmup.enabled", True))
    _setdefault(out, "stream_v6_supervised_warmup", warmup_enabled and bool(get_nested(cfg, "warmup.supervised", True)))
    _setdefault(out, "stream_v6_pseudo_warmup", warmup_enabled and bool(get_nested(cfg, "warmup.pseudo", False)))
    _setdefault(out, "stream_v6_warmup_lr", float(get_nested(cfg, "warmup.learning_rate", 5.0e-5)))
    _setdefault(out, "stream_v6_warmup_weight_decay", float(get_nested(cfg, "warmup.weight_decay", 0.01)))
    _setdefault(out, "stream_v6_warmup_grad_clip", float(get_nested(cfg, "warmup.grad_clip", 1.0)))
    warmup_box_weight = float(get_nested(cfg, "warmup.loss.lambda_box", 5.0))
    warmup_giou_weight = float(get_nested(cfg, "warmup.loss.lambda_giou", 2.0))
    _setdefault(out, "stream_v6_warmup_box_weight", warmup_box_weight)
    _setdefault(out, "stream_v6_warmup_giou_weight", warmup_giou_weight)
    _setdefault(out, "warmup_box_weight", warmup_box_weight)
    _setdefault(out, "warmup_giou_weight", warmup_giou_weight)
    _setdefault(out, "warmup_steps", int(get_nested(cfg, "warmup.steps", 1400)))
    _setdefault(out, "warmup_stability_weight", float(get_nested(cfg, "warmup.loss.lambda_stability", 0.20)))

    _setdefault(out, "stream_v183_quality_gate_enabled", bool(get_nested(cfg, "quality_gate.enabled", True)))
    _setdefault(out, "stream_v183_quality_target", float(get_nested(cfg, "quality_gate.target", 0.54)))
    _setdefault(out, "stream_v183_quality_gain", float(get_nested(cfg, "quality_gate.gain", 1.55)))
    _setdefault(out, "stream_v183_quality_high_damp", float(get_nested(cfg, "quality_gate.high_damp", 0.65)))
    _setdefault(out, "stream_v183_quality_min", float(get_nested(cfg, "quality_gate.min", 0.78)))
    _setdefault(out, "stream_v183_quality_max", float(get_nested(cfg, "quality_gate.max", 1.45)))
    _setdefault(out, "stream_v183_box_gain_mul", float(get_nested(cfg, "quality_gate.box_gain_mul", 0.80)))
    _setdefault(out, "stream_v183_threshold_relax_gain", float(get_nested(cfg, "quality_gate.threshold_relax_gain", 0.0)))

    _setdefault(out, "stream_v99_candidate_pool_enabled", bool(get_nested(cfg, "online_update.candidate_pool_enabled", True)))
    _setdefault(out, "stream_v99_candidate_min_hits", int(get_nested(cfg, "online_update.candidate_min_hits", 1)))
    _setdefault(out, "stream_v99_candidate_match_tau", float(get_nested(cfg, "online_update.candidate_match_tau", 0.54)))
    _setdefault(out, "stream_v99_candidate_activation_quality", float(get_nested(cfg, "online_update.candidate_activation_quality", 0.26)))
    _setdefault(out, "stream_v99_candidate_quality_momentum", float(get_nested(cfg, "online_update.candidate_quality_momentum", 0.45)))
    _setdefault(out, "stream_v99_max_activations", int(get_nested(cfg, "online_update.max_activations", 1)))
    _setdefault(out, "stream_v99_replace_quality_gap", float(get_nested(cfg, "online_update.replace_quality_gap", 0.0)))
    _setdefault(out, "stream_v227_protect_warmup_experts", bool(get_nested(cfg, "online_update.protect_warmup_units", True)))
    _setdefault(out, "stream_v227_warmup_replace_quality_gap", float(get_nested(cfg, "online_update.warmup_replace_quality_gap", 0.30)))
    _setdefault(out, "stream_v232_copy_nearest_coeffs", bool(get_nested(cfg, "online_update.copy_nearest_coefficients", True)))
    _setdefault(out, "stream_v232_new_coeff_blend", float(get_nested(cfg, "online_update.new_coeff_blend", 0.25)))
    _setdefault(out, "stream_v236_candidate_pool_online_only", bool(get_nested(cfg, "online_update.candidate_pool_online_only", True)))
    _setdefault(out, "stream_v237_periodic_online_candidate_enabled", bool(get_nested(cfg, "online_update.periodic_candidate_enabled", True)))
    _setdefault(out, "stream_v237_periodic_candidate_interval", int(get_nested(cfg, "online_update.periodic_candidate_interval", 5)))
    _setdefault(out, "stream_v237_periodic_candidate_until", int(get_nested(cfg, "online_update.periodic_candidate_until", 280)))
    _setdefault(out, "stream_v237_periodic_candidate_quality_floor", float(get_nested(cfg, "online_update.periodic_candidate_quality_floor", 0.30)))
    _setdefault(out, "stream_v281_warmup_extra_cap", int(get_nested(cfg, "online_update.warmup_extra_cap", 1)))

    _setdefault(out, "stream_v349_small_score_gain", float(get_nested(cfg, "adaptation.small_score_gain", 0.10)))
    _setdefault(out, "stream_v376_warmup_stability_enabled", bool(get_nested(cfg, "warmup.stability_enabled", True)))
    _setdefault(out, "stream_v376_warmup_anchor_weight", float(get_nested(cfg, "warmup.anchor_weight", 0.005)))
    _setdefault(out, "stream_v376_warmup_small_box_gain", float(get_nested(cfg, "warmup.small_box_gain", 0.0)))
    _setdefault(out, "stream_v426_soft_nms_enabled", bool(get_nested(cfg, "postprocess.soft_nms.enabled", True)))
    _setdefault(out, "stream_v426_soft_nms_sigma", float(get_nested(cfg, "postprocess.soft_nms.sigma", 0.30)))
    _setdefault(out, "stream_v426_soft_nms_min_score", float(get_nested(cfg, "postprocess.soft_nms.min_score", 0.005)))

    _setdefault(out, "warmup_images_per_bucket", int(get_nested(cfg, "warmup.images_per_bucket", 180)) if warmup_enabled else 0)
    _setdefault(out, "warmup_quality_filter", str(get_nested(cfg, "warmup.quality_filter", "stable_top50")) if warmup_enabled else "none")
    _setdefault(out, "warmup_quality_min_score", float(get_nested(cfg, "warmup.quality_min_score", 0.0)))
    _setdefault(out, "warmup_quality_cache_dir", str(get_nested(cfg, "warmup.quality_cache_dir", "outputs/warmup_quality_cache/dkr_det_main")))

    return out
