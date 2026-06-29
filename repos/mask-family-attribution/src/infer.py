from __future__ import annotations

import argparse
import json

import torch

from .datasets import prepare_infer_inputs
from .model import DualBranchAttributor
from .utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = DualBranchAttributor(cfg.backbone, len(cfg.labels), cfg.pretrained, cfg.freeze_backbone).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    context, masked = prepare_infer_inputs(args.image, args.mask, cfg.image_size, cfg.context_ratio, cfg.min_box_size)
    context = context.to(device)
    masked = masked.to(device)

    with torch.no_grad():
        logits = model(context, masked)
        probs = torch.softmax(logits, dim=1)[0].cpu()

    topk_vals, topk_idx = torch.topk(probs, k=min(3, len(cfg.labels)))
    best_idx = int(topk_idx[0].item())
    best_prob = float(topk_vals[0].item())
    margin = float(topk_vals[0] - topk_vals[1])
    unknown = (best_prob < 0.4) or (margin < 0.1)
    result = {
    "pred_label": "unknown" if unknown else cfg.id2label[best_idx],
    "confidence": best_prob,
    "margin": margin,
    "topk": [[cfg.id2label[int(i)], float(v)] for v, i in zip(topk_vals, topk_idx)],
    "probs": {cfg.id2label[i]: float(probs[i]) for i in range(len(probs))},
    "unknown": unknown,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
