"""Create inspectable candidate tags from the dataset attributes named in the paper.

The paper does not publish keyword lists, statistic thresholds, or priority.
These explicit rules are an operationalization; save and report this script's
version and the candidate CSV when comparing results.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

COCO_PATTERNS = {
    "rainy": r"\b(rain|rainy|raining|umbrella|wet|storm|puddle)\b",
    "snowy": r"\b(snow|snowy|ski|skis|skiing|snowboard|winter)\b",
    "fog_haze": r"\b(fog|foggy|haze|hazy|mist|smog|smoke|cloudy|overcast)\b",
    "dusk": r"\b(sunset|sunrise|dusk|dawn|evening|twilight)\b",
    "night": r"\b(night|nighttime|dark|darkness|lighted)\b",
}


def coco(ann: dict, captions: Path):
    source = json.loads(captions.read_text())
    by_image = defaultdict(list)
    for item in source["annotations"]:
        by_image[int(item["image_id"])].append(item["caption"].lower())
    for image in ann["images"]:
        image_id = int(image["id"])
        text = " ".join(by_image[image_id])
        for bucket, pattern in COCO_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                yield image_id, bucket, f"COCO Captions keyword: {match.group(0)}"


def _label(sample: dict, field: str) -> str:
    value = sample.get(field) or {}
    return str(value.get("label", "")).lower() if isinstance(value, dict) else str(value).lower()


def bdd(ann: dict, samples_path: Path):
    samples = json.loads(samples_path.read_text())["samples"]
    by_path = {str(item["filepath"]): item for item in samples}
    by_base = {Path(key).name: item for key, item in by_path.items()}
    for image in ann["images"]:
        image_id = int(image["id"])
        sample = by_path.get(str(image["file_name"])) or by_base.get(Path(image["file_name"]).name)
        if sample is None:
            continue
        weather, tod, scene = (_label(sample, key) for key in ("weather", "timeofday", "scene"))
        if weather in {"rainy", "snowy", "foggy"}:
            yield image_id, {"foggy": "fog"}.get(weather, weather), f"BDD100K official weather: {weather}"
        if weather == "overcast":
            yield image_id, "overcast", "BDD100K official weather: overcast (fog fallback only)"
        if tod == "night":
            yield image_id, "night", "BDD100K official timeofday: night"
        detections = sample.get("detections", {}).get("detections", []) or []
        if scene in {"city street", "parking lot", "tunnel"} and len(detections) >= 10:
            yield image_id, "complex", f"BDD100K scene={scene}, object count={len(detections)}"
        if detections:
            small = sum(float(d["bounding_box"][2]) * float(d["bounding_box"][3]) < 0.002 for d in detections)
            if small / len(detections) >= 0.5:
                yield image_id, "small", f"BDD100K small object fraction: {small}/{len(detections)}"


def ua(ann: dict, weather_csv: Path):
    with weather_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    weather = {row["sequence"].lower(): row["weather"].lower() for row in rows}
    for image in ann["images"]:
        name = str(image["file_name"]).lower()
        match = re.search(r"mvi_\d+", name)
        if match:
            bucket = weather.get(match.group())
            if bucket in {"sunny", "cloudy", "rainy", "night"}:
                yield int(image["id"]), bucket, f"UA-DETRAC official sequence weather: {match.group()}={bucket}"


def visdrone(ann: dict, image_root: Path, per_bucket: int = 680):
    import numpy as np
    from PIL import Image

    anns = defaultdict(list)
    for item in ann.get("annotations", []):
        anns[int(item["image_id"])].append(item)
    records = []
    for image in ann["images"]:
        image_id = int(image["id"])
        width, height = float(image["width"]), float(image["height"])
        objects = anns[image_id]
        if not objects:
            continue
        areas = [float(a["bbox"][2]) * float(a["bbox"][3]) / max(width * height, 1) for a in objects]
        small = sum(a < 0.01 for a in areas) / len(areas)
        large = sum(a > 0.10 for a in areas) / len(areas)
        with Image.open(image_root / image["file_name"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
        gray = rgb.mean(axis=2)
        lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
        blur_score = float(lap.var())
        brightness = float(gray.mean())
        green = float(((rgb[:, :, 1] > rgb[:, :, 0] * 1.12) &
                       (rgb[:, :, 1] > rgb[:, :, 2] * 1.10)).mean())
        records.append({"id": image_id, "small": small, "large": large,
                        "blur": blur_score, "brightness": brightness,
                        "green": green, "count": len(objects)})
    if len(records) < 6 * per_bucket:
        raise ValueError(f"VisDrone has {len(records)} annotated images; {6 * per_bucket} required")
    scores = {
        "blur": lambda r: -r["blur"],
        "shadow": lambda r: -r["brightness"],
        "high_altitude": lambda r: r["small"],
        "low_altitude": lambda r: r["large"],
        "rural": lambda r: r["green"],
        "urban": lambda r: r["count"] * (1.0 - r["green"]),
    }
    used = set()
    for bucket, score in scores.items():
        ranked = sorted((r for r in records if r["id"] not in used),
                        key=lambda r: (-score(r), r["id"]))
        for rank, row in enumerate(ranked[:per_bucket], 1):
            used.add(row["id"])
            yield row["id"], bucket, (f"{bucket} statistic rank={rank}/{len(ranked)}; "
                                      f"score={score(row):.6f}; small={row['small']:.4f}; "
                                      f"large={row['large']:.4f}; blur={row['blur']:.6f}; "
                                      f"brightness={row['brightness']:.4f}; green={row['green']:.4f}; "
                                      f"objects={row['count']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("coco_env", "bdd100k", "visdrone", "ua_detrac"), required=True)
    parser.add_argument("--ann", required=True, type=Path)
    parser.add_argument("--metadata", type=Path, help="COCO captions, BDD samples.json, or UA weather CSV")
    parser.add_argument("--image-root", type=Path, help="VisDrone image root")
    parser.add_argument("--visdrone-per-bucket", type=int, default=680,
                        help="Deterministic disjoint statistic ranks per VisDrone bucket (500 evaluation + 180 warm-up).")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    ann = json.loads(args.ann.read_text())
    if args.dataset == "visdrone":
        if not args.image_root:
            parser.error("VisDrone requires --image-root")
        rows = visdrone(ann, args.image_root, args.visdrone_per_bucket)
    else:
        if not args.metadata:
            parser.error(f"{args.dataset} requires --metadata")
        rows = {"coco_env": coco, "bdd100k": bdd, "ua_detrac": ua}[args.dataset](ann, args.metadata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "bucket", "evidence"))
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
