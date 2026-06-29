from __future__ import annotations

import argparse
import os

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import MaskFamilyDataset
from .model import DualBranchAttributor
from .utils import accuracy_topk, ensure_dir, load_config, save_json, set_seed


def evaluate(model, loader, device, id2label):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_logits, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            context = batch["context"].to(device)
            masked = batch["masked"].to(device)
            targets = batch["label"].to(device)
            logits = model(context, masked)
            loss = criterion(logits, targets)
            total_loss += loss.item() * targets.size(0)
            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    acc1, acc3 = accuracy_topk(logits, targets, ks=(1, min(3, logits.size(1))))
    preds = logits.argmax(dim=1)
    report = classification_report(targets.numpy(), preds.numpy(), target_names=[id2label[i] for i in range(len(id2label))], output_dict=True, zero_division=0)
    cm = confusion_matrix(targets.numpy(), preds.numpy()).tolist()
    return {
        "loss": total_loss / len(loader.dataset),
        "acc1": acc1,
        "acc3": acc3,
        "report": report,
        "confusion_matrix": cm,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    ensure_dir(cfg.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = MaskFamilyDataset(cfg.train_csv, cfg.label2id, cfg.image_size, cfg.context_ratio, cfg.min_box_size)
    val_ds = MaskFamilyDataset(cfg.val_csv, cfg.label2id, cfg.image_size, cfg.context_ratio, cfg.min_box_size)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    model = DualBranchAttributor(cfg.backbone, len(cfg.labels), cfg.pretrained, cfg.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = -1.0
    history = []

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"train epoch {epoch+1}/{cfg.epochs}")
        for batch in pbar:
            context = batch["context"].to(device)
            masked = batch["masked"].to(device)
            targets = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(context, masked)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, device, cfg.id2label)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(cfg.output_dir, "history.csv"), index=False)
        save_json(val_metrics, os.path.join(cfg.output_dir, f"val_metrics_epoch_{epoch+1}.json"))

        if val_metrics["acc1"] > best_acc:
            best_acc = val_metrics["acc1"]
            ckpt = {
                "model": model.state_dict(),
                "config": cfg.__dict__,
                "best_acc1": best_acc,
            }
            torch.save(ckpt, os.path.join(cfg.output_dir, "best.pt"))

        print(f"epoch={epoch+1} train_loss={train_loss:.4f} val_acc1={val_metrics['acc1']:.4f} val_acc3={val_metrics['acc3']:.4f}")

    print(f"best val acc1 = {best_acc:.4f}")


if __name__ == "__main__":
    main()
