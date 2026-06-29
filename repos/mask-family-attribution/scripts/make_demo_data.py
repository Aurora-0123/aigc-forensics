from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path("demo_data")
LABELS = ["sd2", "sdxl", "flux", "firefly"]


def save_img(arr, path):
    Image.fromarray(arr.astype(np.uint8)).save(path)


def make_one(label: str, idx: int):
    img = Image.new("RGB", (256, 256), color=(220, 220, 220))
    draw = ImageDraw.Draw(img)
    # background pattern
    for x in range(0, 256, 16):
        draw.line((x, 0, x, 255), fill=(180, 180, 180), width=1)
    for y in range(0, 256, 16):
        draw.line((0, y, 255, y), fill=(180, 180, 180), width=1)

    mask = Image.new("L", (256, 256), color=0)
    md = ImageDraw.Draw(mask)
    x1, y1, x2, y2 = 64, 64, 192, 192
    md.rectangle((x1, y1, x2, y2), fill=255)

    # label-specific synthetic texture inside mask
    idraw = ImageDraw.Draw(img)
    if label == "sd2":
        for y in range(y1, y2, 8):
            idraw.line((x1, y, x2, y), fill=(255, 120, 120), width=3)
    elif label == "sdxl":
        for x in range(x1, x2, 8):
            idraw.line((x, y1, x, y2), fill=(120, 255, 120), width=3)
    elif label == "flux":
        for t in range(20):
            idraw.ellipse((x1 + t * 3, y1 + t * 3, x1 + 20 + t * 3, y1 + 20 + t * 3), outline=(120, 120, 255), width=2)
    elif label == "firefly":
        for y in range(y1, y2, 12):
            for x in range(x1, x2, 12):
                idraw.rectangle((x, y, x + 5, y + 5), fill=(255, 255, 120))

    image_path = ROOT / label / "images" / f"{label}_{idx}.png"
    mask_path = ROOT / label / "masks" / f"{label}_{idx}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(image_path)
    mask.save(mask_path)
    return str(image_path.resolve()), str(mask_path.resolve()), label


def main():
    rows = []
    for label in LABELS:
        for i in range(20):
            rows.append(make_one(label, i))
    df = pd.DataFrame(rows, columns=["image_path", "mask_path", "label"])
    train = df.groupby("label").head(16).reset_index(drop=True)
    val = df.groupby("label").tail(4).reset_index(drop=True)
    (ROOT / "manifests").mkdir(parents=True, exist_ok=True)
    train.to_csv(ROOT / "manifests" / "train.csv", index=False)
    val.to_csv(ROOT / "manifests" / "val.csv", index=False)
    print("demo data generated under demo_data/")


if __name__ == "__main__":
    main()
