from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    seed: int
    train_csv: str
    val_csv: str
    num_workers: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    image_size: int
    context_ratio: float
    min_box_size: int
    backbone: str
    pretrained: bool
    freeze_backbone: bool
    unknown_threshold: float
    output_dir: str
    labels: List[str]

    @property
    def label2id(self) -> Dict[str, int]:
        return {x: i for i, x in enumerate(self.labels)}

    @property
    def id2label(self) -> Dict[int, str]:
        return {i: x for i, x in enumerate(self.labels)}


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(**raw)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 3)) -> List[float]:
    with torch.no_grad():
        maxk = max(ks)
        _, pred = logits.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        res = []
        for k in ks:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append((correct_k / targets.size(0)).item())
        return res
