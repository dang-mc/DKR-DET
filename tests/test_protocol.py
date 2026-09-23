from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.build_paper_buckets import PRIORITY, build, primary, select_bucket
from tools.audit_paper_consistency import audit
from tools.run_paper_protocol import entries, prepare_config, strip_gt


def source(path: Path, start: int, count: int):
    images = [{"id": start + i, "file_name": f"image_{start+i}.jpg"} for i in range(count)]
    payload = {"images": images,
               "annotations": [{"image_id": im["id"], "category_id": 1, "bbox": [0, 0, 1, 1]}
                               for im in images],
               "categories": [{"id": 1, "name": "object"}]}
    path.write_text(json.dumps(payload))


def tags(path: Path, start: int, count: int):
    names = ("rainy", "snowy", "fog_haze", "dusk", "night")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "bucket", "evidence"))
        for i in range(count):
            writer.writerow((start + i, names[i % 5], "synthetic fixture"))
            if i == 0:
                writer.writerow((start + i, "night", "tests priority"))


class ProtocolTest(unittest.TestCase):
    def test_paper_implementation_contract(self):
        result = audit()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["public_detector"], "HFRTDetrV2StreamV15")

    def test_disjoint_selection_and_unlabeled_warmup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for split, start in (("eval", 0), ("warmup", 100)):
                source(root / f"{split}.json", start, 15)
                tags(root / f"{split}.csv", start, 15)
            out = root / "buckets"
            build("coco_env", root / "eval.json", root / "eval.csv",
                  root / "warmup.json", root / "warmup.csv", out,
                  eval_count=2, warmup_count=1)
            erows, enames = entries(out / "evaluation.csv", 2)
            wrows, wnames = entries(out / "warmup.csv", 1)
            self.assertEqual(len(erows), 5)
            self.assertEqual(len(wrows), 5)
            self.assertFalse(enames & wnames)
            self.assertIn("image_0.jpg", json.dumps(json.loads(Path(erows[0]["json_path"]).read_text())))
            mapped = json.loads(Path(erows[0]["json_path"]).read_text())
            self.assertEqual(len(mapped["categories"]), 10)
            self.assertTrue(all(a["category_id"] == 0 for a in mapped["annotations"]))
            stripped = strip_gt(out / "warmup.csv", root / "unlabeled", expected=1)
            with stripped.open() as handle:
                for row in csv.DictReader(handle):
                    self.assertEqual(json.loads(Path(row["json_path"]).read_text())["annotations"], [])

    def test_one_source_is_partitioned_without_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source(root / "all.json", 0, 20)
            tags(root / "all.csv", 0, 20)
            out = root / "buckets"
            build("coco_env", root / "all.json", root / "all.csv",
                  root / "all.json", root / "all.csv", out,
                  eval_count=2, warmup_count=1)
            self.assertFalse(entries(out / "evaluation.csv", 2)[1] &
                             entries(out / "warmup.csv", 1)[1])

    def test_insufficient_bucket_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source(root / "eval.json", 0, 15)
            tags(root / "eval.csv", 0, 15)
            source(root / "warm.json", 100, 15)
            tags(root / "warm.csv", 100, 15)
            with self.assertRaisesRegex(ValueError, "eligible images"):
                build("coco_env", root / "eval.json", root / "eval.csv",
                      root / "warm.json", root / "warm.csv", root / "out", eval_count=4)

    def test_variant_config(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            template = Path(__file__).resolve().parents[1] / "configs/backend_template.yaml"
            for variant, use_gt in (("U", False), ("S", True)):
                cfg = prepare_config(template, variant, "model", root / f"{variant}.yaml")
                self.assertEqual(cfg["warmup_use_gt"], use_gt)
                self.assertEqual(cfg["stream_v4_router_temperature"], 0.28)
                self.assertEqual([cfg[f"stream_v15_{p}_max_experts"] for p in
                                  ("encoder", "decoder", "class", "box")], [5] * 4)

    def test_bdd_fog_prefers_exact_then_overcast(self):
        tags = {1: {"fog"}, 2: {"overcast"}, 3: {"overcast", "night"},
                4: {"complex", "small"}}
        groups = primary(tags, PRIORITY["bdd100k"])
        self.assertEqual(set(groups["fog"]), {1, 2, 3})
        self.assertEqual(groups["complex"], [4])
        self.assertIn(1, select_bucket(groups, tags, "fog", 2, 2026, "bdd100k", "evaluation"))


if __name__ == "__main__":
    unittest.main()
