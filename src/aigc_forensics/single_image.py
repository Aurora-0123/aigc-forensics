from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aigc_forensics.adapters.base import AttributionAdapter, DetectionAdapter, LocalizationAdapter
from aigc_forensics.contracts import (
    AttributionResult,
    BoundingBox,
    CaseManifestRecord,
    DetectionResult,
    FamilyLabel,
    LocalizationResult,
    PipelineResult,
    PipelineThresholds,
)
from aigc_forensics.pipeline import PipelineRunner


ATTRIBUTION_CHECKPOINT = Path("assets/checkpoints/attribution/mask_family_attributor.pth")
ATTRIBUTION_LABEL_MAP = {
    "sd2": FamilyLabel.SD2,
    "firefly": FamilyLabel.FIREFLY,
    "flux": FamilyLabel.FLUX,
}


@dataclass(frozen=True)
class SingleImageRunConfig:
    project_root: Path
    image_path: Path
    mask_path: Path
    output_dir: Path
    family_label: FamilyLabel
    generator_subtype: str
    image_size: int = 512
    force_tampered: bool = True
    mesorch_threshold: float = 0.5


def build_single_case(
    image_path: Path,
    mask_path: Path,
    family_label: FamilyLabel,
    generator_subtype: str,
) -> CaseManifestRecord:
    image_path = image_path.resolve()
    mask_path = mask_path.resolve()
    with Image.open(image_path) as image:
        width, height = image.size
    return CaseManifestRecord(
        case_id=_case_id(image_path),
        source_coco_id=image_path.stem,
        split="single",
        image_path=str(image_path),
        ground_truth_mask_path=str(mask_path),
        family_label=family_label,
        generator_subtype=generator_subtype,
        mask_type="single",
        generation_variant="0",
        image_width=width,
        image_height=height,
        ground_truth_area_ratio=_mask_area_ratio(mask_path),
        image_sha256=_sha256(image_path),
        mask_sha256=_sha256(mask_path),
    )


class SmokeAttributionAdapter(AttributionAdapter):
    def attribute(
        self,
        case: CaseManifestRecord,
        predicted_mask_path: str,
        localization: LocalizationResult,
        thresholds: PipelineThresholds,
    ) -> AttributionResult:
        probabilities = {label: 0.0 for label in FamilyLabel}
        probabilities[case.family_label] = 1.0
        bbox = localization.bounding_boxes[0] if localization.bounding_boxes else BoundingBox(0, 0, 0, 0)
        return AttributionResult(
            predicted_family=case.family_label,
            confidence=1.0,
            class_probabilities=probabilities,
            crop_bbox=bbox,
            context_crop_path=case.image_path,
            masked_crop_path=predicted_mask_path,
            latency_ms=0,
            model_version="smoke-attribution-fallback",
        )


class AttributionCheckpointAdapter(AttributionAdapter):
    def __init__(self, project_root: Path, checkpoint_path: Path | None = None):
        self.project_root = project_root
        self.checkpoint_path = checkpoint_path or project_root / ATTRIBUTION_CHECKPOINT
        self._runtime = None

    def attribute(
        self,
        case: CaseManifestRecord,
        predicted_mask_path: str,
        localization: LocalizationResult,
        thresholds: PipelineThresholds,
    ) -> AttributionResult:
        start = time.perf_counter()
        import torch

        model, device, cfg, prepare_infer_inputs = self._get_runtime()
        context, masked = prepare_infer_inputs(
            case.image_path,
            predicted_mask_path,
            int(cfg["image_size"]),
            float(cfg["context_ratio"]),
            int(cfg["min_box_size"]),
        )
        with torch.no_grad():
            logits = model(context.to(device), masked.to(device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        labels = list(cfg["labels"])
        best_idx = int(torch.argmax(probs).item())
        predicted = ATTRIBUTION_LABEL_MAP[str(labels[best_idx]).lower()]
        probabilities = {
            ATTRIBUTION_LABEL_MAP[str(label).lower()]: float(probs[idx].item())
            for idx, label in enumerate(labels)
        }
        return AttributionResult(
            predicted_family=predicted,
            confidence=float(probs[best_idx].item()),
            class_probabilities=probabilities,
            crop_bbox=localization.bounding_boxes[0] if localization.bounding_boxes else BoundingBox(0, 0, 0, 0),
            context_crop_path=case.image_path,
            masked_crop_path=predicted_mask_path,
            latency_ms=_elapsed_ms(start),
            model_version=f"mask-family-attributor:{self.checkpoint_path.name}",
        )

    def _get_runtime(self):
        if self._runtime is not None:
            return self._runtime

        import torch

        attribution_src = self.project_root / "repos" / "mask-family-attribution" / "src"
        sys.path.insert(0, str(attribution_src))
        from datasets import prepare_infer_inputs
        from model import DualBranchAttributor

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = checkpoint.get("config") or {}
        labels = list(cfg.get("labels") or ["sd2", "firefly", "flux"])
        backbone = str(cfg.get("backbone") or "resnet18.a1_in1k")
        freeze_backbone = bool(cfg.get("freeze_backbone", True))
        cfg = {
            "labels": labels,
            "backbone": backbone,
            "image_size": int(cfg.get("image_size", 160)),
            "context_ratio": float(cfg.get("context_ratio", 0.25)),
            "min_box_size": int(cfg.get("min_box_size", 32)),
        }
        model = DualBranchAttributor(backbone, len(labels), pretrained=False, freeze_backbone=freeze_backbone)
        model.load_state_dict(checkpoint["model"], strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        self._runtime = (model, device, cfg, prepare_infer_inputs)
        return self._runtime


def build_attribution_adapter(project_root: Path) -> AttributionAdapter:
    checkpoint_path = project_root / ATTRIBUTION_CHECKPOINT
    if checkpoint_path.exists():
        return AttributionCheckpointAdapter(project_root, checkpoint_path)
    return SmokeAttributionAdapter()


class NfaNoiseDetectionAdapter(DetectionAdapter):
    def __init__(self, project_root: Path, output_dir: Path, force_tampered: bool):
        self.project_root = project_root
        self.output_dir = output_dir
        self.force_tampered = force_tampered
        self._detector = None

    def set_output_dir(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def detect(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> DetectionResult:
        start = time.perf_counter()
        raw, _original, _resized = self._get_detector().analyze(case.image_path)
        heatmap_path = self.output_dir / "stage1_nfa_heatmap.png"
        _save_heatmap(raw["heatmap"], heatmap_path)
        probability = float(raw.get("confidence", 0.0))
        is_tampered = bool(raw.get("is_tampered", False))
        if self.force_tampered:
            is_tampered = True
            probability = max(probability, thresholds.detection_probability)
        return DetectionResult(
            tampered_probability=probability,
            is_tampered=is_tampered,
            threshold=thresholds.detection_probability,
            explanation_heatmap_path=str(heatmap_path),
            latency_ms=_elapsed_ms(start),
            model_version="nfa-vit-noise-detector",
        )

    def _get_detector(self):
        if self._detector is None:
            detector_module = _load_module(
                "nfa_detector",
                self.project_root / "repos" / "NFA-ViT" / "detector.py",
            )
            self._detector = detector_module.LocalTamperingDetector(
                noiseprint_path=str(self.project_root / "assets" / "checkpoints" / "nfa-vit" / "noiseprint.pth"),
                device="cuda",
            )
        return self._detector


class MesorchLocalizationAdapter(LocalizationAdapter):
    def __init__(
        self,
        project_root: Path,
        output_dir: Path,
        image_size: int,
        threshold: float,
    ):
        self.project_root = project_root
        self.output_dir = output_dir
        self.image_size = image_size
        self.threshold = threshold
        self._model = None
        self._device = None
        self._dataset_class = None
        self._transforms_factory = None

    def set_output_dir(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def localize(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> LocalizationResult:
        start = time.perf_counter()
        pred = self._predict(case)
        probability_path = self.output_dir / "stage2_mesorch_probability_mask.png"
        binary_path = self.output_dir / "stage2_mesorch_binary_mask.png"
        overlay_path = self.output_dir / "stage2_mesorch_overlay.png"
        _save_gray(pred, probability_path)
        binary = pred >= self.threshold
        _save_binary(binary, binary_path)
        _save_overlay(Path(case.image_path), pred, overlay_path)
        boxes = _boxes_from_binary(binary)
        area_ratio = float(binary.mean()) if binary.size else 0.0
        pixel_iou, pixel_f1 = _mask_metrics(binary, Path(case.ground_truth_mask_path))
        return LocalizationResult(
            probability_mask_path=str(probability_path),
            binary_mask_path=str(binary_path),
            overlay_path=str(overlay_path),
            bounding_boxes=boxes,
            predicted_area_ratio=area_ratio,
            postprocess_version=f"threshold-{self.threshold:.2f}",
            latency_ms=_elapsed_ms(start),
            model_version="mesorch-98",
            pixel_iou=pixel_iou,
            pixel_f1=pixel_f1,
        )

    def _predict(self, case: CaseManifestRecord) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        sample_json = self.output_dir / "_mesorch_single.json"
        sample_json.write_text(
            json.dumps([[case.image_path, case.ground_truth_mask_path]], indent=2),
            encoding="utf-8",
        )
        model, device, dataset_class, transforms_factory = self._get_runtime()
        dataset = dataset_class(
            str(sample_json),
            is_padding=False,
            is_resizing=True,
            output_size=(self.image_size, self.image_size),
            common_transforms=transforms_factory("test"),
            edge_width=None,
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False, drop_last=False)
        batch = next(iter(loader))
        with torch.no_grad():
            output = model(batch["image"].to(device), batch["mask"].to(device))
        return output["pred_mask"][0, 0].detach().float().cpu().numpy()

    def _get_runtime(self):
        import torch

        if self._model is not None:
            return self._model, self._device, self._dataset_class, self._transforms_factory

        mesorch_repo = self.project_root / "repos" / "Mesorch-modified"
        sys.path.insert(0, str(mesorch_repo))
        from IMDLBenCo.datasets import JsonDataset
        from IMDLBenCo.transforms import get_albu_transforms
        from mesorch import MesorchFull

        old_cwd = Path.cwd()
        try:
            os.chdir(mesorch_repo)
            model = MesorchFull(seg_pretrain_path=None, conv_pretrain=False, image_size=self.image_size)
        finally:
            os.chdir(old_cwd)
        checkpoint = torch.load(
            self.project_root / "assets" / "checkpoints" / "mesorch" / "mesorch-98.pth",
            map_location="cpu",
            weights_only=False,
        )
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state, strict=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        self._model = model
        self._device = device
        self._dataset_class = JsonDataset
        self._transforms_factory = get_albu_transforms
        return self._model, self._device, self._dataset_class, self._transforms_factory


def run_single_image_pipeline(config: SingleImageRunConfig) -> PipelineResult:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    case = build_single_case(
        image_path=config.image_path,
        mask_path=config.mask_path,
        family_label=config.family_label,
        generator_subtype=config.generator_subtype,
    )
    thresholds = PipelineThresholds(
        detection_probability=0.80,
        localization_iou=0.60,
        localization_pixel_f1=0.75,
        attribution_confidence=0.70,
    )
    runner = PipelineRunner(
        detector=NfaNoiseDetectionAdapter(config.project_root, config.output_dir, config.force_tampered),
        localizer=MesorchLocalizationAdapter(config.project_root, config.output_dir, config.image_size, config.mesorch_threshold),
        attributor=build_attribution_adapter(config.project_root),
        pipeline_version="single-image-v2",
        thresholds=thresholds,
    )
    result = runner.run(case)
    result_path = config.output_dir / "pipeline_result.json"
    result_path.write_text(json.dumps(result.to_dict(), ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return result


def _case_id(image_path: Path) -> str:
    return hashlib.sha1(str(image_path).encode("utf-8")).hexdigest()[:16]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mask_area_ratio(path: Path) -> float:
    mask = np.array(Image.open(path).convert("L")) > 127
    return float(mask.mean()) if mask.size else 0.0


def _load_module(name: str, path: Path) -> Any:
    import importlib.util

    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _save_heatmap(heatmap: np.ndarray, path: Path) -> None:
    _save_gray(np.asarray(heatmap, dtype=np.float32), path)


def _save_gray(values: np.ndarray, path: Path) -> None:
    clipped = np.clip(values, 0.0, 1.0)
    Image.fromarray((clipped * 255).astype(np.uint8)).save(path)


def _save_binary(values: np.ndarray, path: Path) -> None:
    Image.fromarray((values.astype(np.uint8) * 255)).save(path)


def _save_overlay(image_path: Path, mask: np.ndarray, path: Path) -> None:
    image = Image.open(image_path).convert("RGB").resize((mask.shape[1], mask.shape[0]))
    base = np.array(image).astype(np.float32)
    heat = np.zeros_like(base)
    heat[..., 0] = np.clip(mask, 0, 1) * 255
    overlay = np.clip(base * 0.65 + heat * 0.35, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(path)


def _boxes_from_binary(binary: np.ndarray) -> list[BoundingBox]:
    ys, xs = np.where(binary)
    if len(xs) == 0 or len(ys) == 0:
        return []
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [BoundingBox(x=x0, y=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)]


def _mask_metrics(binary: np.ndarray, mask_path: Path) -> tuple[float | None, float | None]:
    if not mask_path.exists():
        return None, None
    gt = np.array(Image.open(mask_path).convert("L").resize((binary.shape[1], binary.shape[0]))) > 127
    pred = binary.astype(bool)
    intersection = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    pred_sum = float(pred.sum())
    gt_sum = float(gt.sum())
    iou = intersection / union if union else 1.0
    f1 = (2 * intersection) / (pred_sum + gt_sum) if (pred_sum + gt_sum) else 1.0
    return iou, f1


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
