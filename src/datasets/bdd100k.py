"""BDD100K dataset wrappers built on COCO-style annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def _xywh_to_cxcywh(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Convert absolute xywh boxes to normalized cxcywh."""
    result = boxes.clone().float()
    result[:, 0] = (boxes[:, 0] + boxes[:, 2] * 0.5) / max(width, 1)
    result[:, 1] = (boxes[:, 1] + boxes[:, 3] * 0.5) / max(height, 1)
    result[:, 2] = boxes[:, 2] / max(width, 1)
    result[:, 3] = boxes[:, 3] / max(height, 1)
    return result.clamp(0.0, 1.0)


class CocoStyleDetectionDataset(Dataset):
    """Minimal COCO-format detection dataset with tensor conversion."""

    def __init__(
        self,
        ann_file: str | Path,
        image_root: str | Path,
        image_size: tuple[int, int] = (512, 512),
        weak: bool = False,
        strong: bool = False,
        preserve_category_ids: bool = False,
    ) -> None:
        self.ann_file = Path(ann_file)
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.weak = weak
        self.strong = strong
        self.preserve_category_ids = preserve_category_ids
        data = json.loads(self.ann_file.read_text())
        self.images = data["images"]
        self.categories = data["categories"]
        self.category_id_map = {category["id"]: idx for idx, category in enumerate(self.categories)}
        self.annotations_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in data["annotations"]:
            self.annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def _load_image(self, file_name: str) -> Image.Image:
        return Image.open(self.image_root / file_name).convert("RGB")

    def _apply_aug(self, image: Image.Image) -> tuple[Image.Image, bool]:
        flipped = False
        if self.strong:
            image = TF.adjust_brightness(image, 0.8)
            image = TF.adjust_contrast(image, 1.1)
        if self.weak:
            image = TF.adjust_brightness(image, 0.95)
        if self.strong and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            flipped = True
        return image, flipped

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_info = self.images[index]
        image = self._load_image(image_info["file_name"])
        orig_w, orig_h = image.size
        image, flipped = self._apply_aug(image)
        image = TF.resize(image, self.image_size)
        tensor = TF.to_tensor(image)
        anns = self.annotations_by_image.get(image_info["id"], [])
        boxes = torch.tensor([ann["bbox"] for ann in anns], dtype=torch.float32) if anns else torch.zeros((0, 4), dtype=torch.float32)
        if self.preserve_category_ids:
            labels = torch.tensor([ann["category_id"] for ann in anns], dtype=torch.int64) if anns else torch.zeros((0,), dtype=torch.int64)
        else:
            labels = torch.tensor([self.category_id_map[ann["category_id"]] for ann in anns], dtype=torch.int64) if anns else torch.zeros((0,), dtype=torch.int64)
        if boxes.numel() and flipped:
            boxes[:, 0] = orig_w - boxes[:, 0] - boxes[:, 2]
        labels_dict = {
            "class_labels": labels,
            "boxes": _xywh_to_cxcywh(boxes, orig_w, orig_h),
            "image_id": torch.tensor([image_info["id"]]),
            "orig_size": torch.tensor([orig_h, orig_w]),
            "size": torch.tensor(list(self.image_size)),
        }
        return {
            "pixel_values": tensor,
            "pixel_mask": torch.ones(self.image_size, dtype=torch.long),
            "labels": labels_dict,
            "meta": {"file_name": image_info["file_name"], "flipped": flipped},
        }


def collate_detection_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length labels for detector training."""
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        "pixel_mask": torch.stack([item["pixel_mask"] for item in batch], dim=0),
        "labels": [item["labels"] for item in batch],
        "meta": [item["meta"] for item in batch],
    }
