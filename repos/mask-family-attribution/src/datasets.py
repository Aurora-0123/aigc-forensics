from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass
class SampleMeta:
    image_path: str
    mask_path: str
    label: str


def load_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def load_mask(path: str) -> np.ndarray:
    m = Image.open(path).convert("L")
    arr = np.array(m)
    return (arr > 0).astype(np.uint8)


def mask_to_bbox(mask: np.ndarray, min_box_size: int = 32) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        h, w = mask.shape[:2]
        cx, cy = w // 2, h // 2
        half = min_box_size // 2
        return max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)
    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_box_size:
        pad = (min_box_size - bw) // 2 + 1
        x1 -= pad
        x2 += pad
    if bh < min_box_size:
        pad = (min_box_size - bh) // 2 + 1
        y1 -= pad
        y2 += pad
    return x1, y1, x2, y2


def expand_bbox(bbox: Tuple[int, int, int, int], h: int, w: int, ratio: float) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    padx = int(bw * ratio)
    pady = int(bh * ratio)
    x1 = max(0, x1 - padx)
    y1 = max(0, y1 - pady)
    x2 = min(w, x2 + padx)
    y2 = min(h, y2 + pady)
    return x1, y1, x2, y2


def crop_by_bbox(img: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return img[y1:y2, x1:x2]


def masked_crop(img: np.ndarray, mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    patch = crop_by_bbox(img, bbox).copy()
    m = crop_by_bbox(mask, bbox)
    patch[m == 0] = 0
    return patch


class MaskFamilyDataset(Dataset):
    def __init__(self, csv_path: str, label2id: Dict[str, int], image_size: int, context_ratio: float, min_box_size: int):
        self.df = pd.read_csv(csv_path)
        self.label2id = label2id
        self.image_size = image_size
        self.context_ratio = context_ratio
        self.min_box_size = min_box_size
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = load_rgb(row["image_path"])
        mask = load_mask(row["mask_path"])
        h, w = mask.shape
        bbox = mask_to_bbox(mask, self.min_box_size)
        bbox = expand_bbox(bbox, h, w, self.context_ratio)
        context = crop_by_bbox(img, bbox)
        masked = masked_crop(img, mask, bbox)

        context_t = self.tf(context)
        masked_t = self.tf(masked)
        label_id = self.label2id[str(row["label"])]
        return {
            "context": context_t,
            "masked": masked_t,
            "label": torch.tensor(label_id, dtype=torch.long),
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
        }


def prepare_infer_inputs(image_path: str, mask_path: str, image_size: int, context_ratio: float, min_box_size: int):
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = load_rgb(image_path)
    mask = load_mask(mask_path)
    h, w = mask.shape
    bbox = mask_to_bbox(mask, min_box_size)
    bbox = expand_bbox(bbox, h, w, context_ratio)
    context = crop_by_bbox(img, bbox)
    masked = masked_crop(img, mask, bbox)
    return tf(context).unsqueeze(0), tf(masked).unsqueeze(0)
