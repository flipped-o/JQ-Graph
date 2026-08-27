import os
import os.path as osp
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hamer.compare.losses import HandPose3DCameraLoss
from hamer.compare.metrics import auc, mpjpe, pa_mpjpe
from hamer.compare.model import HaMeRSingleFrame
from hamer.compare.single_frame_dataset import DexYCBSingleFrameDataset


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
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    base_lr = cfg.optimizer.get("lr", 1e-4)
    backbone_lr = cfg.optimizer.get("backbone_lr", base_lr * 0.1)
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


def make_dataset(data_cfg):
    dataset_cfg = dict(data_cfg)
    dataset_cfg.pop("type", None)
    dataset_cfg.pop("sequence_length", None)
    dataset_cfg.pop("frame_interval", None)
    return DexYCBSingleFrameDataset(**dataset_cfg)


def validate(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_mpjpe = 0.0
    total_pa = 0.0
    total_auc = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = move_batch(batch, device)
            out = model(batch)
            pred = out["pred_keypoints_3d_cam"]
            gt = batch["keypoints_3d"]
            valid_mask = batch["valid_mask"]
            loss, _ = loss_fn(pred, gt, valid_mask=valid_mask, intrinsics=batch["intrinsics"])

            batch_size = pred.shape[0]
            total_loss += loss.item() * batch_size
            total_mpjpe += mpjpe(pred, gt) * batch_size
            total_pa += pa_mpjpe(pred, gt) * batch_size
            total_auc += auc(pred, gt) * batch_size
            total_samples += batch_size

    model.train()
    denom = max(total_samples, 1)
    return total_loss / denom, total_mpjpe / denom, total_pa / denom, total_auc / denom


def move_batch(batch, device):
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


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
    plt.plot(history["epoch"], history["val_mpjpe"], label="Val AbsCam MPJPE")
    plt.xlabel("Epoch")
    plt.ylabel("Absolute camera MPJPE (mm)")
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


def main_worker(cfg, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    if args.load_from:
        if not cfg.get("allow_pretrained", False):
            raise ValueError(
                "--load-from was provided, but pretrained checkpoint loading is disabled. "
                "Set allow_pretrained=True only for an intentional pretrained baseline."
            )
        cfg.load_from = args.load_from

    os.makedirs(cfg.show_dir, exist_ok=True)
    model = HaMeRSingleFrame(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        total_epochs=cfg.runner.max_epochs,
        warmup_epochs=5,
        min_lr_ratio=cfg.optimizer.get("min_lr_ratio", 1e-3),
    )

    train_dataset = make_dataset(cfg.data.train)
    val_dataset = make_dataset(cfg.data.val)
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

    loss_cfg = cfg.losses.pose_loss[0].copy()
    loss_cfg.pop("type", None)
    loss_fn = HandPose3DCameraLoss(**loss_cfg).to(device)
    scaler = torch.cuda.amp.GradScaler() if cfg.fp16 else None

    best_val_loss = float("inf")
    best_mpjpe = float("inf")
    bad_epochs = 0
    early = cfg.get("early_stopping", {})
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

    for epoch in range(1, cfg.runner.max_epochs + 1):
        model.train()
        start = time.time()
        total_loss = 0.0
        stats = {"pose_l1": 0.0, "root": 0.0, "bone": 0.0, "angle": 0.0, "reproj_2d": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.runner.max_epochs}")
        for batch in pbar:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.fp16):
                out = model(batch)
                pred = out["pred_keypoints_3d_cam"]
                loss, loss_dict = loss_fn(
                    pred,
                    batch["keypoints_3d"],
                    valid_mask=batch["valid_mask"],
                    intrinsics=batch["intrinsics"],
                )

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
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "mp": f"{loss_dict.get('pose_l1', 0.0):.4f}"})

        num_batches = max(len(train_loader), 1)
        avg_loss = total_loss / num_batches
        for key in stats:
            stats[key] /= num_batches
        train_time = (time.time() - start) / 60.0

        if epoch % cfg.eval_interval == 0:
            val_start = time.time()
            val_loss, val_mpjpe, val_pa, val_auc = validate(model, val_loader, loss_fn, device)
            val_time = (time.time() - val_start) / 60.0
            print(
                f"Epoch {epoch:03d} | train {avg_loss:.4f} | val {val_loss:.4f} | "
                f"AbsCam MPJPE {val_mpjpe:.2f} | PA {val_pa:.2f} | AUC {val_auc:.4f}"
            )
            improved = val_loss < best_val_loss - early.get("min_delta", 0.0)
            if improved:
                best_val_loss = val_loss
                best_mpjpe = val_mpjpe
                bad_epochs = 0
                torch.save(model.state_dict(), osp.join(cfg.show_dir, "best_model.pth"))
            else:
                bad_epochs += 1
        else:
            val_loss, val_mpjpe, val_pa, val_auc, val_time = 0.0, 0.0, 0.0, 0.0, 0.0

        history["epoch"].append(epoch)
        history["train_total_loss"].append(avg_loss)
        history["train_pose_l1"].append(stats["pose_l1"])
        history["train_root"].append(stats["root"])
        history["train_bone"].append(stats["bone"])
        history["train_angle"].append(stats["angle"])
        history["train_reproj_2d"].append(stats["reproj_2d"])
        history["val_total_loss"].append(val_loss)
        history["val_mpjpe"].append(val_mpjpe)
        history["val_pa_mpjpe"].append(val_pa)
        history["val_auc"].append(val_auc)
        history["train_time_min"].append(train_time)
        history["val_time_min"].append(val_time)

        scheduler.step()
        if epoch % cfg.checkpoint_config.get("interval", 5) == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_mpjpe": best_mpjpe,
                    "best_val_loss": best_val_loss,
                },
                osp.join(cfg.show_dir, f"epoch_{epoch}.pth"),
            )
            save_results(history, cfg.show_dir)

        if early.get("enabled", False) and bad_epochs >= early.get("patience", 10):
            print(f"Early stopping triggered at epoch {epoch}")
            break

    save_results(history, cfg.show_dir)
    print(f"Training finished. Best MPJPE: {best_mpjpe:.2f} mm")
