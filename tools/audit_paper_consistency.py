"""Fail closed when the released DKR-Det protocol diverges from the paper contract."""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


COMMON_EXPECTED = {
    "detector": "rtdetrv2_stream_v15",
    "model_id": "PekingU/rtdetr_v2_r50vd",
    "image_size": 512,
    "threshold": 0.02,
    "paper_protocol": "DKR-Det_R1_Appendix_A",
    "paper_test_then_update": True,
    "paper_final_threshold": 0.05,
    "paper_random_seeds": [42, 1024, 2026],
    "bucket_seed": 2026,
    "evaluation_images_per_bucket": 500,
    "warmup_images_per_bucket": 180,
    "warmup_steps": 1400,
    "ua_detrac_rounds": 7,
    "stream_v13_router_hidden": 128,
    "stream_v13_router_depth": 2,
    "stream_v14_router_hidden": 128,
    "stream_v14_router_depth": 2,
    "stream_v2_router_temperature": 0.28,
    "stream_v4_router_temperature": 0.28,
    "stream_v440_router_guard_enabled": True,
    "stream_v440_router_confident_topk": 3,
    "stream_v440_router_uncertain_topk": 4,
    "stream_v15_encoder_max_experts": 5,
    "stream_v15_decoder_max_experts": 5,
    "stream_v15_class_max_experts": 5,
    "stream_v15_box_max_experts": 5,
    "stream_v4_total_max_experts": 20,
    "stream_v6_trainable_delta_rank": 20,
    "stream_v6_ffn_scope": "full",
    "stream_v6_warmup_lr": 5.0e-5,
    "stream_v6_warmup_weight_decay": 0.01,
    "stream_v6_warmup_grad_clip": 1.0,
    "warmup_cls_weight": 1.0,
    "warmup_box_weight": 5.0,
    "warmup_giou_weight": 2.0,
    "warmup_stability_weight": 0.20,
    "warmup_stability_source_weight": 1.0,
    "warmup_stability_router_entropy_weight": 0.02,
    "warmup_stability_parameter_shift_weight": 0.0025,
    "stream_v270_online_router_train_enabled": True,
    "stream_v270_online_router_lr": 5.0e-7,
    "stream_v270_online_router_weight_decay": 0.0,
    "stream_v270_online_router_update_every": 12,
    "stream_v270_online_router_grad_clip": 0.1,
    "stream_v270_online_router_min_quality": 0.32,
    "stream_v116_write_min_quality": 0.28,
    "stream_v99_candidate_activation_quality": 0.34,
    "stream_v232_new_coeff_blend": 0.18,
    "stream_v67_online_expand_enabled": False,
}

VARIANT_EXPECTED = {
    "S": {
        "method_name": "DKR-Det-S",
        "warmup_use_gt": True,
        "stream_v6_supervised_warmup": True,
        "stream_v6_pseudo_warmup": False,
    },
    "U": {
        "method_name": "DKR-Det-U",
        "warmup_use_gt": False,
        "stream_v6_supervised_warmup": False,
        "stream_v6_pseudo_warmup": True,
    },
}


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _assert_equal(actual, expected, label: str) -> None:
    if isinstance(actual, float) and isinstance(expected, (int, float)):
        if math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1e-12):
            return
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, found {actual!r}")


def audit() -> dict:
    contract = _load(ROOT / "PAPER_IMPLEMENTATION_CONTRACT.yaml")
    configs = {variant: _load(CONFIG_DIR / f"DKR-Det-{variant}.yaml") for variant in ("U", "S")}
    checks = 0
    for variant, cfg in configs.items():
        for key, expected in COMMON_EXPECTED.items():
            _assert_equal(cfg.get(key), expected, f"DKR-Det-{variant}.{key}")
            checks += 1
        for key, expected in VARIANT_EXPECTED[variant].items():
            _assert_equal(cfg.get(key), expected, f"DKR-Det-{variant}.{key}")
            checks += 1

    differing = {
        key
        for key in set(configs["U"]) | set(configs["S"])
        if configs["U"].get(key) != configs["S"].get(key)
    }
    allowed_differences = set(VARIANT_EXPECTED["U"])
    _assert_equal(differing, allowed_differences, "U/S configuration differences")
    checks += 1

    _assert_equal(
        1.0 - configs["U"]["stream_v232_new_coeff_blend"],
        contract["knowledge_bank"]["retained_coefficient_weight"],
        "coefficient blend complement",
    )
    checks += 1

    evaluator = (ROOT / "tools" / "eval_external_coco_detector.py").read_text(encoding="utf-8")
    tree = ast.parse(evaluator)
    builder = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_build_detector"
    )
    returned_classes = {
        node.value.func.id
        for node in ast.walk(builder)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
    }
    _assert_equal(returned_classes, {"HFRTDetrV2StreamV15"}, "public detector constructor")
    checks += 1

    runner = (ROOT / "tools" / "run_paper_protocol.py").read_text(encoding="utf-8")
    required_runner_fragments = (
        '"--max-steps", "1400"',
        '"--max-images-per-bucket", "180"',
        '"--paper-test-then-update"',
        '"--paper-final-threshold", "0.05"',
        'rounds = 7 if args.dataset == "ua_detrac" else 1',
        'verify_protocol(args.bucket_dir, args.dataset, args.bucket_seed)',
    )
    for fragment in required_runner_fragments:
        if fragment not in runner:
            raise AssertionError(f"paper launcher fragment missing: {fragment}")
        checks += 1

    unexpected_yaml = sorted(
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*.yaml")
        if path.parent != CONFIG_DIR and path.name != "PAPER_IMPLEMENTATION_CONTRACT.yaml"
    )
    _assert_equal(unexpected_yaml, [], "configuration surface")
    checks += 1

    return {
        "status": "PASS",
        "scope": contract["scope"],
        "checks": checks,
        "variants": ["DKR-Det-U", "DKR-Det-S"],
        "public_detector": "HFRTDetrV2StreamV15",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit()
    print(json.dumps(result, indent=2) if args.json else f"{result['status']}: {result['checks']} checks")


if __name__ == "__main__":
    main()
