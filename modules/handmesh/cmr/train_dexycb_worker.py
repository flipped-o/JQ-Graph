import os.path as osp
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..cmr.datasets.DexYCB import DexYCBSingleFrameDataset
from ..cmr.models.cmr_joint_baseline import CMRJointBaseline
from ..cmr.models.metrics import auc, mpjpe, pa_mpjpe
from ..cmr.models.pose_loss import HandPose3DLoss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, cfg):
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "cmr.backbone" in name or "cmr.conv" in name or "cmr.layer" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    base_lr = cfg.optimizer.get("lr", 1e-4)
    backbone_lr = cfg.optimizer.get("backbone_lr", base_lr)
    head_lr = cfg.optimizer.get("head_lr", base_lr)
    weight_decay = cfg.optimizer.get("weight_decay", 0.01)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
            {"params": head_params, "lr": head_lr, "name": "head"},
        ],
        weight_decay=weight_decay,
    )


def get_cosine_schedule_with_warmup(optimizer, total_epochs, warmup_epochs=5, min_lr_ratio=1e-3):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_dataset(cfg, split):
    data_cfg = dict(cfg.data[split])
    data_cfg.pop("type", None)
    return DexYCBSingleFrameDataset(**data_cfg)


def make_loss(cfg, device):
    loss_cfg = cfg.losses.pose_loss[0].copy()
    loss_cfg.pop("type", None)
    return HandPose3DLoss(**loss_cfg).to(device)


def validate(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_mpjpe = 0.0
    total_pa = 0.0
    total_auc = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in val_loader:
            img = batch["img"].to(device)
            gt = batch["joints_3d"].to(device)
            valid_mask = batch["valid_mask"].to(device)
            K = batch["K"].to(device)
            pred = model(img)
            loss, _ = loss_fn(pred, gt, valid_mask=valid_mask, K=K)

            batch_size = img.size(0)
            total_loss += loss.item() * batch_size
            total_mpjpe += mpjpe(pred, gt, valid_mask) * batch_size
            total_pa += pa_mpjpe(pred, gt, valid_mask) * batch_size
            total_auc += auc(pred, gt, valid_mask) * batch_size
            total_samples += batch_size

    model.train()
    if total_samples == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        total_loss / total_samples,
        total_mpjpe / total_samples,
        total_pa / total_samples,
        total_auc / total_samples,
    )


def save_results(history, show_dir):
    df = pd.DataFrame(history)
    df.to_csv(osp.join(show_dir, "training_history.csv"), index=False)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_total_loss"], label="Train")
    plt.plot(history["epoch"], history["val_total_loss"], label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["val_mpjpe"], label="Val MPJPE")
    plt.xlabel("Epoch")
    plt.ylabel("MPJPE (mm)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(osp.join(show_dir, "loss_mpjpe_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(history["epoch"], history["val_auc"], label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(osp.join(show_dir, "auc_curve.png"), dpi=150)
    plt.close()


def main_worker(local_rank, cfg, args):
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)

    model = CMRJointBaseline(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        total_epochs=cfg.runner.max_epochs,
        warmup_epochs=cfg.optimizer.get("warmup_epochs", 5),
        min_lr_ratio=cfg.optimizer.get("min_lr_ratio", 1e-3),
    )

    train_dataset = make_dataset(cfg, "train")
    val_dataset = make_dataset(cfg, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batchsize_per_gpu,
        shuffle=True,
        num_workers=cfg.thread_per_gpu,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batchsize_per_gpu,
        shuffle=False,
        num_workers=cfg.thread_per_gpu,
        pin_memory=True,
    )

    loss_fn = make_loss(cfg, device)
    scaler = torch.cuda.amp.GradScaler() if cfg.fp16 and torch.cuda.is_available() else None

    log_fp = osp.join(cfg.show_dir, "train.log")
    def log(message):
        print(message)
        with open(log_fp, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    log(f"Training started, saving to {cfg.show_dir}")
    log(f"Train samples: {len(train_dataset)}, val samples: {len(val_dataset)}")
    log(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    start_epoch = 1
    best_val_loss = float("inf")
    best_mpjpe = float("inf")
    if getattr(args, "resume_from", None):
        checkpoint = torch.load(args.resume_from, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_mpjpe = checkpoint.get("best_mpjpe", float("inf"))

    early_cfg = cfg.get("early_stopping", {})
    early_enabled = early_cfg.get("enabled", False)
    patience = early_cfg.get("patience", 10)
    min_delta = early_cfg.get("min_delta", 0.0)
    bad_epochs = 0

    history = {
        "epoch": [],
        "train_total_loss": [],
        "train_pose_l1": [],
        "train_root": [],
        "train_bone": [],
        "train_angle": [],
        "train_reproj_2d": [],
        "val_total_loss": [],
        "val_mpjpe": [],
        "val_pa_mpjpe": [],
        "val_auc": [],
        "train_time_min": [],
        "val_time_min": [],
    }

    for epoch in range(start_epoch, cfg.runner.max_epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        stats = {"pose_l1": 0.0, "root": 0.0, "bone": 0.0, "angle": 0.0, "reproj_2d": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.runner.max_epochs}")

        for batch in pbar:
            img = batch["img"].to(device)
            gt = batch["joints_3d"].to(device)
            valid_mask = batch["valid_mask"].to(device)
            K = batch["K"].to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=cfg.fp16 and torch.cuda.is_available()):
                pred = model(img)
                loss, loss_dict = loss_fn(pred, gt, valid_mask=valid_mask, K=K)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            for key in stats:
                stats[key] += loss_dict.get(key, 0.0)
            pbar.set_postfix(loss=f"{loss.item():.4f}", pose=f"{loss_dict.get('pose_l1', 0):.4f}")

        num_batches = max(1, len(train_loader))
        avg_loss = total_loss / num_batches
        for key in stats:
            stats[key] /= num_batches
        train_time = (time.time() - epoch_start) / 60.0

        val_loss = mpjpe_val = pa_val = auc_val = 0.0
        val_time = 0.0
        if epoch % cfg.eval_interval == 0:
            val_start = time.time()
            val_loss, mpjpe_val, pa_val, auc_val = validate(model, val_loader, loss_fn, device)
            val_time = (time.time() - val_start) / 60.0

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_mpjpe = mpjpe_val
                bad_epochs = 0
                torch.save(model.state_dict(), osp.join(cfg.show_dir, "best_model.pth"))
            else:
                bad_epochs += 1

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_mpjpe": best_mpjpe,
        }
        if epoch % cfg.checkpoint_config.get("interval", 5) == 0:
            torch.save(state, osp.join(cfg.show_dir, f"epoch_{epoch}.pth"))
        torch.save(state, osp.join(cfg.show_dir, "latest.pth"))

        history["epoch"].append(epoch)
        history["train_total_loss"].append(avg_loss)
        history["train_pose_l1"].append(stats["pose_l1"])
        history["train_root"].append(stats["root"])
        history["train_bone"].append(stats["bone"])
        history["train_angle"].append(stats["angle"])
        history["train_reproj_2d"].append(stats["reproj_2d"])
        history["val_total_loss"].append(val_loss)
        history["val_mpjpe"].append(mpjpe_val)
        history["val_pa_mpjpe"].append(pa_val)
        history["val_auc"].append(auc_val)
        history["train_time_min"].append(train_time)
        history["val_time_min"].append(val_time)

        log(
            f"Epoch {epoch:3d} | Train Loss {avg_loss:.4f} | Val Loss {val_loss:.4f} | "
            f"MPJPE {mpjpe_val:.2f} mm | PA {pa_val:.2f} mm | AUC {auc_val:.4f}"
        )
        save_results(history, cfg.show_dir)
        scheduler.step()

        if early_enabled and bad_epochs >= patience:
            log(f"Early stopping triggered at epoch {epoch}")
            break

    log(f"Training finished. Best MPJPE: {best_mpjpe:.2f} mm")
