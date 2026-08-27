import os
import os.path as osp
import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from tqdm import tqdm

from ...mono.utils.comm import get_rank
from ...mono.utils.logger import setup_logger
from ...mono.model.model_pipelines.HandPose3D import HandPose3D
from ...mono.model.model_pipelines.ComparisonHandPose3D import ComparisonHandPose3D
from ...mono.utils.custom_data import DexYCBSequenceDataset, DexYCBFixedSplitDataset
from ...mono.model.losses import HandPose3DLoss
from ...mono.model.metrics import mpjpe, pa_mpjpe, auc
from ...mono.utils.canonical_transform import inverse_canonical_transform

try:
    from ...mono.utils.tiny_finetune_data import HO3DTinySequenceDataset, InterHandTinySequenceDataset
except Exception:
    HO3DTinySequenceDataset = None
    InterHandTinySequenceDataset = None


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
        if 'encoder' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    base_lr = cfg.optimizer.get('lr', 1e-4)
    backbone_lr = cfg.optimizer.get('backbone_lr', base_lr * 0.1)
    head_lr = cfg.optimizer.get('head_lr', base_lr)
    weight_decay = cfg.optimizer.get('weight_decay', 0.01)

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': backbone_lr, 'name': 'backbone'},
        {'params': head_params, 'lr': head_lr, 'name': 'head'}
    ], weight_decay=weight_decay)
    return optimizer


def get_cosine_schedule_with_warmup(optimizer, total_epochs, warmup_epochs=5, min_lr_ratio=1e-3):
    """
    余弦退火学习率 + 5轮线性预热
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        else:
            progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


def custom_collate(batch):
    rgb_seq = []
    keypoints_3d_seq = []
    keypoints_3d_cam_seq = []
    transform_infos = []
    valid_mask = []

    for item in batch:
        rgb_seq.append(item['rgb_seq'])
        keypoints_3d_seq.append(item['keypoints_3d_seq'])
        keypoints_3d_cam_seq.append(item['keypoints_3d_cam_seq'])
        transform_infos.append(item['transform_infos'])
        valid_mask.append(item['valid_mask'])

    return {
        'rgb_seq': torch.stack(rgb_seq, dim=0),
        'keypoints_3d_seq': torch.stack(keypoints_3d_seq, dim=0),
        'keypoints_3d_cam_seq': torch.stack(keypoints_3d_cam_seq, dim=0),
        'transform_infos': transform_infos,
        'valid_mask': torch.stack(valid_mask, dim=0),
    }


def comparison_collate(batch):
    img_raw = [item['img_raw'] for item in batch]
    joints_3d = torch.stack([item['joints_3d'] for item in batch], dim=0)
    valid_mask = torch.stack([item['valid_mask'] for item in batch], dim=0)
    intrinsics = torch.stack([item['intrinsics'] for item in batch], dim=0)
    K = torch.stack([item['K'] for item in batch], dim=0)
    box_center = torch.stack([item['box_center'] for item in batch], dim=0)
    box_size = torch.stack([item['box_size'] for item in batch], dim=0)
    img_size = torch.stack([item['img_size'] for item in batch], dim=0)
    img_path = [item['img_path'] for item in batch]
    label_path = [item['label_path'] for item in batch]
    return {
        'img_raw': img_raw,
        'joints_3d': joints_3d,
        'valid_mask': valid_mask,
        'intrinsics': intrinsics,
        'K': K,
        'box_center': box_center,
        'box_size': box_size,
        'img_size': img_size,
        'img_path': img_path,
        'label_path': label_path,
    }


def build_model(cfg):
    model_type = cfg.model.get('type', 'HandPose3D')
    if model_type == 'ComparisonHandPose3D':
        return ComparisonHandPose3D(cfg)
    return HandPose3D(cfg)


def build_dataset(cfg_part):
    cfg_part = dict(cfg_part)
    dataset_type = cfg_part.pop('type', 'DexYCBSequenceDataset')
    dataset_map = {
        'DexYCBSequenceDataset': DexYCBSequenceDataset,
        'DexYCBFixedSplitDataset': DexYCBFixedSplitDataset,
        'HO3DTinySequenceDataset': HO3DTinySequenceDataset,
        'InterHandTinySequenceDataset': InterHandTinySequenceDataset,
    }
    dataset_cls = dataset_map.get(dataset_type)
    if dataset_cls is None:
        raise KeyError(f"Unknown dataset type: {dataset_type}")
    return dataset_cls(**cfg_part)


def validate(model, val_loader, loss_fn, device, cfg):
    """
    验证函数：过滤有效样本并计算损失和指标
    """
    model.eval()
    total_loss = 0.0
    total_mpjpe = 0.0
    total_pa = 0.0
    total_auc = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch in val_loader:
            rgb_seq = batch['rgb_seq'].to(device)
            gt_seq = batch['keypoints_3d_seq'].to(device)
            gt_cam_seq = batch['keypoints_3d_cam_seq'].to(device)
            transform_infos = batch['transform_infos']
            valid_mask = batch['valid_mask'].to(device)

            pred_canon = model(rgb_seq, return_full_sequence=True)
            pred_canon_last = pred_canon[:, -1]
            gt_canon_last = gt_seq[:, -1]

            # 确定有效样本索引（transform_infos 长度必须与序列长度一致）
            B = pred_canon_last.shape[0]
            valid_indices = [i for i in range(B)
                             if len(transform_infos[i]) == cfg.data.val.sequence_length]

            if not valid_indices:
                continue

            valid_mask_last = valid_mask[valid_indices, -1]
            loss, _ = loss_fn(
                pred_canon_last[valid_indices],
                gt_canon_last[valid_indices],
                valid_mask=valid_mask_last
            )
            total_loss += loss.item() * len(valid_indices)

            pred_canon_valid = pred_canon_last[valid_indices]
            transform_infos_valid = [transform_infos[i] for i in valid_indices]
            gt_cam_last_valid = gt_cam_seq[:, -1, :, :][valid_indices]

            pred_cam_list = []
            for i in range(len(valid_indices)):
                last_info = transform_infos_valid[i][-1]
                pred_cam_i = inverse_canonical_transform(
                    pred_canon_valid[i].unsqueeze(0), last_info
                ).squeeze(0)
                pred_cam_list.append(pred_cam_i)
            pred_cam = torch.stack(pred_cam_list, dim=0)

            mpjpe_val = mpjpe(pred_cam, gt_cam_last_valid)
            pa_val = pa_mpjpe(pred_cam, gt_cam_last_valid)
            auc_val = auc(pred_cam, gt_cam_last_valid)

            batch_samples = len(valid_indices)
            total_mpjpe += mpjpe_val * batch_samples
            total_pa += pa_val * batch_samples
            total_auc += auc_val * batch_samples
            num_samples += batch_samples

    if cfg.get('distributed', False):
        device_tensor = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tensor_loss = torch.tensor(total_loss, device=device_tensor)
        tensor_mpjpe = torch.tensor(total_mpjpe, device=device_tensor)
        tensor_pa = torch.tensor(total_pa, device=device_tensor)
        tensor_auc = torch.tensor(total_auc, device=device_tensor)
        tensor_samples = torch.tensor(num_samples, device=device_tensor)
        dist.all_reduce(tensor_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_mpjpe, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_pa, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_auc, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_samples, op=dist.ReduceOp.SUM)
        total_loss = tensor_loss.item()
        total_mpjpe = tensor_mpjpe.item()
        total_pa = tensor_pa.item()
        total_auc = tensor_auc.item()
        num_samples = tensor_samples.item()

    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    avg_mpjpe = total_mpjpe / num_samples if num_samples > 0 else 0.0
    avg_pa = total_pa / num_samples if num_samples > 0 else 0.0
    avg_auc = total_auc / num_samples if num_samples > 0 else 0.0
    model.train()
    return avg_loss, avg_mpjpe, avg_pa, avg_auc


def comparison_validate(model, val_loader, loss_fn, device, cfg):
    model.eval()
    total_loss = 0.0
    total_mpjpe = 0.0
    total_pa = 0.0
    total_auc = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch in val_loader:
            gt = batch['joints_3d'].to(device)
            valid_mask = batch['valid_mask'].to(device)
            pred = model(batch)
            loss, _ = loss_fn(pred, gt, valid_mask=valid_mask)
            total_loss += loss.item() * gt.shape[0]

            mpjpe_val = mpjpe(pred, gt)
            pa_val = pa_mpjpe(pred, gt)
            auc_val = auc(pred, gt)

            batch_samples = gt.shape[0]
            total_mpjpe += mpjpe_val * batch_samples
            total_pa += pa_val * batch_samples
            total_auc += auc_val * batch_samples
            num_samples += batch_samples

    if cfg.get('distributed', False):
        device_tensor = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tensor_loss = torch.tensor(total_loss, device=device_tensor)
        tensor_mpjpe = torch.tensor(total_mpjpe, device=device_tensor)
        tensor_pa = torch.tensor(total_pa, device=device_tensor)
        tensor_auc = torch.tensor(total_auc, device=device_tensor)
        tensor_samples = torch.tensor(num_samples, device=device_tensor)
        dist.all_reduce(tensor_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_mpjpe, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_pa, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_auc, op=dist.ReduceOp.SUM)
        dist.all_reduce(tensor_samples, op=dist.ReduceOp.SUM)
        total_loss = tensor_loss.item()
        total_mpjpe = tensor_mpjpe.item()
        total_pa = tensor_pa.item()
        total_auc = tensor_auc.item()
        num_samples = tensor_samples.item()

    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    avg_mpjpe = total_mpjpe / num_samples if num_samples > 0 else 0.0
    avg_pa = total_pa / num_samples if num_samples > 0 else 0.0
    avg_auc = total_auc / num_samples if num_samples > 0 else 0.0
    model.train()
    return avg_loss, avg_mpjpe, avg_pa, avg_auc


def save_results(train_history, cfg, show_dir, best_mpjpe, total_train_time_hours, total_val_time_hours):
    """
    保存训练历史记录并绘制曲线
    """
    if get_rank() != 0:
        return

    df = pd.DataFrame(train_history)
    df.to_csv(osp.join(show_dir, 'training_history.csv'), index=False)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_history['epoch'], train_history['train_total_loss'], label='Train')
    plt.plot(train_history['epoch'], train_history['val_total_loss'], label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_history['epoch'], train_history['val_mpjpe'], label='Val MPJPE')
    plt.xlabel('Epoch')
    plt.ylabel('MPJPE (mm)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(osp.join(show_dir, 'loss_mpjpe_curve.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(train_history['epoch'], train_history['val_auc'], label='Val AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(osp.join(show_dir, 'auc_curve.png'), dpi=150)
    plt.close()


def main_worker(local_rank, cfg, args):
    if cfg.get('distributed', False):
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend=cfg.dist_params.backend,
            init_method=cfg.dist_params.dist_url,
            world_size=cfg.dist_params.world_size,
            rank=cfg.dist_params.global_rank
        )

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg.seed)

    if args.load_from:
        cfg.load_from = args.load_from

    model = build_model(cfg).to(device)
    if cfg.get('distributed', False):
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # 注意：模型已在 __init__ 中自动应用“微调最后 1/4 层”策略，无需额外调用冻结方法
    # 原代码行 base_model.freeze_backbone_except_last_k_layers() 已被移除

    optimizer = build_optimizer(model, cfg)
    total_epochs = cfg.runner.max_epochs
    min_lr_ratio = cfg.optimizer.get('min_lr_ratio', 1e-3)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        total_epochs=total_epochs,
        warmup_epochs=5,
        min_lr_ratio=min_lr_ratio
    )

    train_cfg = dict(cfg.data.train)

    val_cfg = dict(cfg.data.val)

    use_raw_single_frame = cfg.model.get('type', '') == 'ComparisonHandPose3D'
    train_cfg['return_raw'] = use_raw_single_frame
    val_cfg['return_raw'] = use_raw_single_frame
    train_cfg['single_frame'] = use_raw_single_frame
    val_cfg['single_frame'] = use_raw_single_frame

    train_dataset = build_dataset(train_cfg)
    val_dataset = build_dataset(val_cfg)

    if cfg.get('distributed', False):
        train_sampler = DistributedSampler(train_dataset)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batchsize_per_gpu,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.thread_per_gpu,
        pin_memory=True,
        drop_last=True,
        collate_fn=comparison_collate if use_raw_single_frame else custom_collate
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batchsize_per_gpu,
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg.thread_per_gpu,
        pin_memory=True,
        collate_fn=comparison_collate if use_raw_single_frame else custom_collate
    )

    loss_cfg = cfg.losses.pose_loss[0].copy()
    loss_cfg.pop('type', None)
    if use_raw_single_frame:
        # 单帧对比模型不使用时序平滑项，保留其余损失与主实验一致。
        loss_cfg['lambda_smooth'] = 0.0
    loss_fn = HandPose3DLoss(**loss_cfg)

    # 兼容所有 PyTorch 版本的混合精度初始化
    if cfg.fp16:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    logger = None
    if get_rank() == 0:
        log_file = osp.join(cfg.show_dir, 'train.log')
        logger = setup_logger(log_file, distributed_rank=get_rank())
        logger.info(f"Training started, saving to {cfg.show_dir}")
        total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Total trainable parameters: {total_trainable}")

    start_epoch = 1
    best_mpjpe = float('inf')
    best_val_loss = float('inf')
    if args.resume_from:
        checkpoint = torch.load(args.resume_from, map_location='cpu')
        if isinstance(model, DDP):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_mpjpe = checkpoint.get('best_mpjpe', float('inf'))
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))

    early_stop_cfg = cfg.get('early_stopping', {})
    early_stop_enabled = early_stop_cfg.get('enabled', False)
    early_stop_patience = early_stop_cfg.get('patience', 5)
    early_stop_min_delta = early_stop_cfg.get('min_delta', 0.0)
    bad_epochs = 0

    if get_rank() == 0:
        overall_start_time = time.time()
        total_train_time_sec = 0.0
        total_val_time_sec = 0.0

    train_history = {
        'epoch': [],
        'train_total_loss': [], 'train_pose_l1': [], 'train_root': [], 'train_bone': [], 'train_angle': [],
        'train_reproj_2d': [],
        'val_total_loss': [], 'val_pose_l1': [], 'val_root': [], 'val_bone': [], 'val_angle': [], 'val_mpjpe': [],
        'val_pa_mpjpe': [], 'val_auc': [],
        'train_time_min': [], 'val_time_min': []
    }

    for epoch in range(start_epoch, total_epochs + 1):
        if cfg.get('distributed', False):
            train_sampler.set_epoch(epoch)

        if get_rank() == 0 and epoch % 1 == 0:
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            logger.info(f"Epoch {epoch} LRs: backbone={current_lrs[0]:.2e}, head={current_lrs[1]:.2e}")

        if get_rank() == 0:
            epoch_train_start = time.time()

        model.train()
        total_loss = 0.0
        train_epoch_stats = {
            'pose_l1': 0.0, 'root': 0.0, 'bone': 0.0, 'angle': 0.0, 'reproj_2d': 0.0
        }
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}", disable=get_rank() != 0)
        for batch_idx, batch in enumerate(pbar):
            if use_raw_single_frame:
                gt_seq = batch['joints_3d'].to(device)
                valid_mask = batch['valid_mask'].to(device)
                batch_input = batch
            else:
                rgb_seq = batch['rgb_seq'].to(device)
                gt_seq = batch['keypoints_3d_seq'].to(device)
                valid_mask = batch['valid_mask'].to(device)
                batch_input = rgb_seq

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=cfg.fp16):
                if use_raw_single_frame:
                    pred = model(batch)
                    loss, loss_dict = loss_fn(pred, gt_seq, valid_mask=valid_mask)
                else:
                    pred = model(batch_input, return_full_sequence=True)
                    loss, loss_dict = loss_fn(pred, gt_seq, valid_mask=valid_mask)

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
            for k in train_epoch_stats.keys():
                train_epoch_stats[k] += loss_dict.get(k, 0.0)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'pose': f"{loss_dict.get('pose_l1', 0):.4f}",
                'reproj': f"{loss_dict.get('reproj_2d', 0):.4f}"
            })

        num_batches = len(train_loader)
        avg_loss = total_loss / num_batches
        for k in train_epoch_stats.keys():
            train_epoch_stats[k] /= num_batches

        epoch_train_time_min = 0.0
        if get_rank() == 0:
            epoch_train_time_sec = time.time() - epoch_train_start
            epoch_train_time_min = epoch_train_time_sec / 60.0
            total_train_time_sec += epoch_train_time_sec

            train_log_msg = (f"Epoch {epoch:3d} | Train | "
                             f"Loss {avg_loss:.4f} | Pose {train_epoch_stats['pose_l1']:.4f} | "
                             f"Reproj2D {train_epoch_stats['reproj_2d']:.4f} | "
                             f"Time {epoch_train_time_min:.2f} min")
            logger.info(train_log_msg)

        epoch_val_time_min = None
        if epoch % cfg.eval_interval == 0:
            if get_rank() == 0:
                epoch_val_start = time.time()

            if use_raw_single_frame:
                val_loss, mpjpe_val, pa_val, auc_val = comparison_validate(model, val_loader, loss_fn, device, cfg)
            else:
                val_loss, mpjpe_val, pa_val, auc_val = validate(model, val_loader, loss_fn, device, cfg)

            if get_rank() == 0:
                epoch_val_time_sec = time.time() - epoch_val_start
                epoch_val_time_min = epoch_val_time_sec / 60.0
                total_val_time_sec += epoch_val_time_sec

                val_log_msg = (f"Epoch {epoch:3d} | Val | Loss {val_loss:.4f} | MPJPE {mpjpe_val:.2f} mm | "
                               f"Time {epoch_val_time_min:.2f} min")
                logger.info(val_log_msg)

            is_best = val_loss < best_val_loss - early_stop_min_delta
            if is_best:
                best_val_loss = val_loss
                best_mpjpe = mpjpe_val
                bad_epochs = 0
                state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                torch.save(state_dict, osp.join(cfg.show_dir, 'best_model.pth'))
            else:
                if early_stop_enabled:
                    bad_epochs += 1
                    if get_rank() == 0:
                        logger.info(f"early stop {bad_epochs} epochs (patience {early_stop_patience})")
                    if bad_epochs >= early_stop_patience:
                        if get_rank() == 0:
                            logger.info(f"Early stopping triggered after {epoch} epochs")
                        break
        else:
            val_loss, mpjpe_val, pa_val, auc_val = 0.0, 0.0, 0.0, 0.0

        train_history['epoch'].append(epoch)
        train_history['train_total_loss'].append(avg_loss)
        train_history['train_pose_l1'].append(train_epoch_stats['pose_l1'])
        train_history['train_root'].append(train_epoch_stats['root'])
        train_history['train_bone'].append(train_epoch_stats['bone'])
        train_history['train_angle'].append(train_epoch_stats['angle'])
        train_history['train_reproj_2d'].append(train_epoch_stats['reproj_2d'])
        train_history['train_time_min'].append(epoch_train_time_min)
        train_history['val_time_min'].append(epoch_val_time_min)

        if epoch % cfg.eval_interval == 0:
            train_history['val_total_loss'].append(val_loss)
            train_history['val_pose_l1'].append(0.0)
            train_history['val_root'].append(0.0)
            train_history['val_bone'].append(0.0)
            train_history['val_angle'].append(0.0)
            train_history['val_mpjpe'].append(mpjpe_val)
            train_history['val_pa_mpjpe'].append(pa_val)
            train_history['val_auc'].append(auc_val)
        else:
            if train_history['val_mpjpe']:
                train_history['val_total_loss'].append(train_history['val_total_loss'][-1])
                train_history['val_pose_l1'].append(train_history['val_pose_l1'][-1])
                train_history['val_root'].append(train_history['val_root'][-1])
                train_history['val_bone'].append(train_history['val_bone'][-1])
                train_history['val_angle'].append(train_history['val_angle'][-1])
                train_history['val_mpjpe'].append(train_history['val_mpjpe'][-1])
                train_history['val_pa_mpjpe'].append(train_history['val_pa_mpjpe'][-1])
                train_history['val_auc'].append(train_history['val_auc'][-1])
            else:
                train_history['val_total_loss'].append(0.0)
                train_history['val_pose_l1'].append(0.0)
                train_history['val_root'].append(0.0)
                train_history['val_bone'].append(0.0)
                train_history['val_angle'].append(0.0)
                train_history['val_mpjpe'].append(0.0)
                train_history['val_pa_mpjpe'].append(0.0)
                train_history['val_auc'].append(0.0)

        scheduler.step()

        if get_rank() == 0 and epoch % 5 == 0:
            save_results(train_history, cfg, cfg.show_dir, best_mpjpe,
                         total_train_time_sec / 3600, total_val_time_sec / 3600)

    if get_rank() == 0:
        total_overall_time_sec = time.time() - overall_start_time

        save_results(train_history, cfg, cfg.show_dir, best_mpjpe,
                     total_train_time_sec / 3600, total_val_time_sec / 3600)

        logger.info("=" * 50)
        logger.info(f"Training finished!")
        logger.info(f"Best MPJPE: {best_mpjpe:.2f} mm")
        logger.info(f"Total Train Time: {total_train_time_sec / 60:.2f} min ({total_train_time_sec / 3600:.2f} hours)")
        logger.info(f"Total Val Time:   {total_val_time_sec / 60:.2f} min ({total_val_time_sec / 3600:.2f} hours)")
        logger.info(
            f"Total Wall Time:  {total_overall_time_sec / 60:.2f} min ({total_overall_time_sec / 3600:.2f} hours)")
        logger.info("=" * 50)