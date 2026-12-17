#!/usr/bin/env python3
"""
VRAM-optimized and GPU-accelerated UNet 3+ PyTorch training script for 640x640
supercell boundary segmentation using the memmap-ready dataset at:
  /unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset_npy/

Preserves train_unet3plus.py unchanged; checkpoints saved here use the
'preupsample_v2' ScaleBranch architecture (not state-dict compatible with
checkpoints created by train_unet3plus.py).

Performance optimizations compared to train_unet3plus.py:
1. Pre-upsample 1x1 channel compression in ScaleBranch: projects encoder/decoder
     features (e.g. 512 ch bottleneck, 80/160 ch decoder) down to cat_channels
     BEFORE bilinear upsampling to 640x640, slashing peak VRAM and decoder FLOPs
     so batch_size=2 with --no-checkpoint fits safely inside 6 GB VRAM.
2. torch.channels_last (NHWC) memory format on CUDA for faster Ampere FP16
     convolutions, GroupNorm, and Upsample (--no-channels-last to disable).
3. torch.backends.cudnn.benchmark = True + TF32 matrix/conv acceleration on CUDA
     for fixed 640x640 tiles (--no-cudnn-benchmark to disable).
4. Fused CUDA AdamW optimizer (with automatic fallback if unsupported).

Evaluation & Diagnostics:
- Startup split class-balance diagnostics comparing valid-pixel class shares and
  tile presence across train/val/test (--skip-split-diagnostics to skip).
- On-the-fly class ablation via --drop-classes and --drop-class-mode
  (background|ignore) with automatic ce_class_weights slicing & checkpoint sync.
- Optional per-kernel FSS weighting via --fss-kernel-weights (auto-normalized
  to sum to 1.0, skipping pooling on zero-weighted kernels in the loss); both
  --fss-kernels and --fss-kernel-weights also drive FSS verification metrics
  (mean_FSS, per-boundary weighted FSS, val_mean_fss monitoring, and PFI).
- Full metrics (loss, masked CE, per-class IoU/CSI/FAR/Bias/Dice, kernel-weighted
  mean foreground FSS, per-boundary weighted FSS, and per-scale FSS at all
  --fss-kernels) for BOTH training and validation splits every epoch, plus
  held-out test and PFI.
- --train-eval-mode online (default): zero extra forward passes; accumulates
  metrics during training after .backward() to preserve peak VRAM.
- --train-eval-mode post_epoch: runs a frozen end-of-epoch eval pass on the
  training set for exact weight-synchronized train vs. val comparison.
- --steps-per-epoch K: optional sub-epoch validation every K optimizer updates
  (K * accum_steps micro-batches), cycling smoothly across the training split.
- --early-stopping-patience P with --monitor-metric and --early-stopping-min-delta
  (coupled with best_unet3plus.pt saving).
- --eval-train / --eval-val / --eval-test stream {split}_X.npy (float16),
  {split}_y.npy (uint8), {split}_valid_mask.npy (uint8), {split}_preds.npy
  (uint8), {split}_metadata.npz, and {split}_metrics.json to --output-dir for
  offline Jupyter plotting. They run only from --checkpoint or once at the end
  of training using best_unet3plus.pt (zero split arrays retained in RAM during
  training). Add --save-probs to stream float16 softmax probabilities to
  {split}_probs.npy for every requested --eval-train / --eval-val / --eval-test split.

Recommended command for RTX 3070 6 GB laptop:
  python train_unet3plus_fast.py --data-dir /path/to/unet_master_dataset_npy \
      --loss hybrid --alpha 0.6 --batch-size 2 --accum-steps 4 --cat-channels 16 \
      --no-checkpoint --num-workers 0 --log-every 20 --eval-test --feature-importance
"""

import argparse
import csv
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset


ARCH_VARIANT = "preupsample_v2"
DEFAULT_CE_CLASS_WEIGHTS = (0.1, 1.0, 1.5, 1.0)
EvalStats = dict[str, float | np.ndarray | dict[int, float] | dict[int, np.ndarray]]
MONITOR_METRICS = ("val_fg_iou", "val_loss", "val_ce", "val_mean_fss")
LOWER_IS_BETTER_METRICS = {"val_loss", "val_ce"}
MIN_PFI_REPEATS_FOR_QUARTILES = 4


@dataclass
class Config:
    data_dir: Path = Path("/unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset_npy")
    output_dir: Path = Path("./runs/unet3plus_640_fast")

    # Data split across forecast trajectories (group_id)
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42

    # Input / output options
    in_channels: int = 7          # REFL_1KM, REFD_MAX, THETA_RHO, TD, U_100M, V_100M, W_1KM
    num_classes: int = 4          # Derived dynamically after --drop-classes (default: bg, LFCB, FFCB, RFGF)
    append_valid_channel: bool = False  # True -> feeds valid_mask as an 8th input channel
    drop_channels: tuple[str, ...] = ()  # Channel names to exclude for ablation runs
    drop_classes: tuple[str, ...] = ()   # Foreground class names to exclude (e.g. FFCB)
    drop_class_mode: str = "background"  # "background" (remap to 0) or "ignore" (mask out in loss/metrics)

    # UNet3+ capacity & 6 GB VRAM controls
    base_channels: int = 32
    cat_channels: int = 32
    activation: str = "leaky_relu"  # "leaky_relu", "relu", "gelu", or "silu"
    leaky_slope: float = 0.01
    dropout: float = 0.0          # Spatial Dropout2d rate in enc4, enc5, dec4, dec3 (0.0 disables)
    use_checkpoint: bool = True
    deep_supervision: bool = False
    channels_last: bool = True
    cudnn_benchmark: bool = True

    # Loss & FSS verification configuration
    loss_type: str = "hybrid"     # "hybrid" ((1-fss)*alpha + entropy*(1-alpha)), "fss", or "entropy"
    alpha: float = 0.6            # FSS weight in --loss hybrid (entropy weight is 1 - alpha)
    fss_kernels: tuple[int, ...] = (1, 5, 11, 21)
    fss_kernel_weights: tuple[float, ...] | None = None  # None = uniform; normalized to sum to 1.0
    fss_empty_ref_frac: float = 0.0  # >0 replaces eps with valid_pixels * frac on absent-class batches (0.0 disables)
    eval_fss_scales: tuple[int, ...] = (1, 5, 11, 21)  # Synced to fss_kernels

    # Training hyperparameters
    epochs: int = 40
    steps_per_epoch: int = 0      # 0 = full pass over train_loader; >0 = optimizer steps per (pseudo-)epoch
    batch_size: int = 2
    accum_steps: int = 4          # Effective batch size = batch_size * accum_steps = 8
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    num_workers: int = 0
    log_every: int = 25
    train_eval_mode: str = "online"  # "online" (fast, during epoch) or "post_epoch" (extra eval pass)
    skip_split_diagnostics: bool = False

    # Best-checkpoint & early stopping (coupled)
    monitor_metric: str = "val_fg_iou"
    early_stopping_patience: int = 0      # 0 = disabled
    early_stopping_min_delta: float = 0.0

    eval_train: bool = False
    eval_val: bool = False
    eval_test: bool = False
    save_probs: bool = False  # Stream float16 softmax probs to {split}_probs.npy for all requested --eval-* splits
    resume: Path | None = None
    checkpoint: Path | None = None
    feature_importance: bool = False
    pfi_repeats: int = 1


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Fast VRAM-optimized UNet3+ trainer on 640x640 supercell boundary memmap dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Config.data_dir,
        help="Directory containing X.npy, y.npy, valid_mask.npy, and metadata.npz.",
    )
    parser.add_argument("--output-dir", type=Path, default=Config.output_dir, help="Checkpoint output directory.")
    parser.add_argument(
        "--loss",
        choices=("hybrid", "fss", "entropy"),
        default=Config.loss_type,
        help="Loss objective: hybrid ((1-fss)*alpha + entropy*(1-alpha)), pure fss (1-fss), or pure entropy.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=Config.alpha,
        help="Weight on (1 - fss) when --loss hybrid is chosen; entropy gets (1 - alpha).",
    )
    parser.add_argument(
        "--fss-kernels",
        type=int,
        nargs="+",
        default=list(Config.fss_kernels),
        help="Odd neighborhood sizes for Multi-Scale Soft FSS loss and FSS verification metrics (e.g. 1 5 11 21).",
    )
    parser.add_argument(
        "--fss-kernel-weights",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Optional non-negative weights matching --fss-kernels in order (auto-normalized to sum to 1.0), "
            "used in both the FSS loss and weighted FSS verification metrics. Omit for uniform weighting."
        ),
    )
    parser.add_argument(
        "--fss-empty-ref-frac",
        "--fss-empty-ref",
        dest="fss_empty_ref_frac",
        type=float,
        nargs="?",
        const=1e-3,
        default=Config.fss_empty_ref_frac,
        help=(
            "Optional empty-batch stabilization for FSS loss: when > 0, foreground classes with zero "
            "valid target pixels in a micro-batch use valid_pixels * frac as the reference denominator "
            "instead of eps=1e-5. Pass --fss-empty-ref (defaults to 1e-3) or --fss-empty-ref-frac VAL; "
            "0.0 (default) keeps the original FSS loss unchanged."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=Config.epochs,
        help="Total training epochs (or validation cycles when --steps-per-epoch > 0).",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=Config.steps_per_epoch,
        help=(
            "Optional sub-epoch validation interval in optimizer steps per epoch "
            "(each step processes accum_steps micro-batches). 0 = full pass over training split."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--accum-steps", type=int, default=Config.accum_steps)
    parser.add_argument("--base-channels", type=int, default=Config.base_channels)
    parser.add_argument("--cat-channels", type=int, default=Config.cat_channels)
    parser.add_argument(
        "--activation",
        choices=("leaky_relu", "relu", "gelu", "silu"),
        default=Config.activation,
        help="Hidden activation function used in ConvBlock and ScaleBranch.",
    )
    parser.add_argument(
        "--leaky-slope",
        type=float,
        default=Config.leaky_slope,
        help="Negative slope when --activation leaky_relu is selected.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=Config.dropout,
        help="Spatial Dropout2d rate applied after deep stages (enc4, enc5, dec4, dec3). 0.0 disables.",
    )
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument(
        "--log-every",
        type=int,
        default=Config.log_every,
        help="Print training/eval progress every N batches (0 to disable).",
    )
    parser.add_argument(
        "--train-eval-mode",
        choices=("online", "post_epoch"),
        default=Config.train_eval_mode,
        help=(
            "How to compute training evaluation metrics: 'online' accumulates during the "
            "training epoch (no extra pass), 'post_epoch' runs evaluate() on train after each epoch."
        ),
    )
    parser.add_argument(
        "--skip-split-diagnostics",
        action="store_true",
        help="Skip startup scan of train/val/test class pixel balance and tile presence.",
    )
    parser.add_argument(
        "--monitor-metric",
        choices=MONITOR_METRICS,
        default=Config.monitor_metric,
        help="Validation metric monitored for best_unet3plus.pt saving and early stopping.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=Config.early_stopping_patience,
        help="Stop training after N epochs without improvement in --monitor-metric (0 disables).",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=Config.early_stopping_min_delta,
        help="Minimum improvement in --monitor-metric required to save a new best checkpoint and reset patience.",
    )
    parser.add_argument("--append-valid-channel", action="store_true", help="Concatenate valid_mask as channel 8.")
    parser.add_argument(
        "--drop-channels",
        type=str,
        nargs="+",
        default=[],
        help="Channel names to drop for ablation runs (e.g. REFL_1KM REFD_MAX).",
    )
    parser.add_argument(
        "--drop-classes",
        type=str,
        nargs="+",
        default=[],
        help="Foreground class names to drop on the fly (e.g. FFCB). Background (class 0) cannot be dropped.",
    )
    parser.add_argument(
        "--drop-class-mode",
        choices=("background", "ignore"),
        default=Config.drop_class_mode,
        help=(
            "How to handle pixels belonging to --drop-classes: 'background' remaps them to class 0; "
            "'ignore' remaps them to 0 and zeroes valid_mask on those pixels for loss and metrics."
        ),
    )
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable activation checkpointing.")
    parser.add_argument("--deep-supervision", action="store_true", help="Enable UNet3+ multi-scale output heads.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA float16 automatic mixed precision.")
    parser.add_argument("--no-channels-last", action="store_true", help="Disable NHWC channels_last layout on CUDA.")
    parser.add_argument("--no-cudnn-benchmark", action="store_true", help="Disable cuDNN kernel autotuning.")
    parser.add_argument(
        "--eval-train",
        action="store_true",
        help="Evaluate best checkpoint on train split (shuffle=False) and stream train_*.npy exports at end of run or with --checkpoint.",
    )
    parser.add_argument(
        "--eval-val",
        action="store_true",
        help="Evaluate best checkpoint on validation split and stream val_*.npy exports at end of run or with --checkpoint.",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Evaluate best checkpoint on held-out test split and stream test_*.npy exports at end of run or with --checkpoint.",
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="During requested --eval-train/--eval-val/--eval-test exports, also stream float16 softmax probabilities to {split}_probs.npy.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (e.g. last_unet3plus.pt) to resume.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained checkpoint path for standalone --eval-train/--eval-val/--eval-test or --feature-importance.")
    parser.add_argument("--feature-importance", action="store_true", help="Compute single & grouped permutation feature importance.")
    parser.add_argument(
        "--pfi-repeats",
        type=int,
        default=Config.pfi_repeats,
        help=(
            f"Permutation repeats per feature/group. When >= {MIN_PFI_REPEATS_FOR_QUARTILES}, "
            "q25, median, and q75 are also written alongside std in feature_importance_*.csv/.json."
        ),
    )
    args = parser.parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        parser.error(f"--alpha must be in [0.0, 1.0], got {args.alpha}")
    if any(k < 1 or k % 2 == 0 for k in args.fss_kernels):
        parser.error(f"--fss-kernels must all be positive odd integers, got {args.fss_kernels}")
    if args.fss_kernel_weights is not None:
        if len(args.fss_kernel_weights) != len(args.fss_kernels):
            parser.error(
                f"--fss-kernel-weights length ({len(args.fss_kernel_weights)}) "
                f"must match --fss-kernels length ({len(args.fss_kernels)})."
            )
        if any((not math.isfinite(w)) or w < 0.0 for w in args.fss_kernel_weights):
            parser.error(f"--fss-kernel-weights must be finite and >= 0.0, got {args.fss_kernel_weights}")
        if sum(args.fss_kernel_weights) <= 0.0:
            parser.error(f"--fss-kernel-weights must sum to > 0.0, got {args.fss_kernel_weights}")
    if args.fss_empty_ref_frac < 0.0:
        parser.error(f"--fss-empty-ref-frac must be >= 0.0, got {args.fss_empty_ref_frac}")
    if not (0.0 <= args.dropout < 1.0):
        parser.error(f"--dropout must be in [0.0, 1.0), got {args.dropout}")
    if args.steps_per_epoch < 0:
        parser.error(f"--steps-per-epoch must be >= 0, got {args.steps_per_epoch}")
    if args.accum_steps < 1:
        parser.error(f"--accum-steps must be >= 1, got {args.accum_steps}")
    if args.early_stopping_patience < 0:
        parser.error(f"--early-stopping-patience must be >= 0, got {args.early_stopping_patience}")
    if args.early_stopping_min_delta < 0.0:
        parser.error(f"--early-stopping-min-delta must be >= 0.0, got {args.early_stopping_min_delta}")
    if args.save_probs and not (args.eval_train or args.eval_val or args.eval_test):
        parser.error("--save-probs requires at least one of --eval-train, --eval-val, or --eval-test.")

    fss_kernels = tuple(args.fss_kernels)
    return Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        loss_type=args.loss,
        alpha=args.alpha,
        fss_kernels=fss_kernels,
        fss_kernel_weights=(
            tuple(args.fss_kernel_weights) if args.fss_kernel_weights is not None else None
        ),
        fss_empty_ref_frac=args.fss_empty_ref_frac,
        eval_fss_scales=fss_kernels,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        base_channels=args.base_channels,
        cat_channels=args.cat_channels,
        activation=args.activation,
        leaky_slope=args.leaky_slope,
        dropout=args.dropout,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=args.seed,
        log_every=args.log_every,
        train_eval_mode=args.train_eval_mode,
        skip_split_diagnostics=args.skip_split_diagnostics,
        monitor_metric=args.monitor_metric,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        append_valid_channel=args.append_valid_channel,
        drop_channels=tuple(args.drop_channels),
        drop_classes=tuple(args.drop_classes),
        drop_class_mode=args.drop_class_mode,
        use_checkpoint=not args.no_checkpoint,
        deep_supervision=args.deep_supervision,
        use_amp=not args.no_amp,
        channels_last=not args.no_channels_last,
        cudnn_benchmark=not args.no_cudnn_benchmark,
        eval_train=args.eval_train,
        eval_val=args.eval_val,
        eval_test=args.eval_test,
        save_probs=args.save_probs,
        resume=args.resume,
        checkpoint=args.checkpoint,
        feature_importance=args.feature_importance,
        pfi_repeats=max(1, args.pfi_repeats),
    )


def make_group_splits(
    group_ids: np.ndarray,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[str]]]:
    """Split sample indices by unique forecast trajectory (group_id) to prevent leakage."""
    unique_groups = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    shuffled_groups = rng.permutation(unique_groups)

    n_total = len(shuffled_groups)
    n_test = int(round(n_total * test_fraction)) if test_fraction > 0 else 0
    n_val = int(round(n_total * val_fraction)) if val_fraction > 0 else 0
    n_train = n_total - n_val - n_test
    if n_train <= 0 or (val_fraction > 0 and n_val <= 0):
        raise ValueError(f"Invalid split sizes from {n_total} groups: {n_train}/{n_val}/{n_test}")

    train_groups = set(shuffled_groups[:n_train].tolist())
    val_groups = set(shuffled_groups[n_train : n_train + n_val].tolist())
    test_groups = set(shuffled_groups[n_train + n_val :].tolist())

    train_idx = np.where(np.isin(group_ids, list(train_groups)))[0]
    val_idx = np.where(np.isin(group_ids, list(val_groups)))[0]
    test_idx = np.where(np.isin(group_ids, list(test_groups)))[0]

    split_names = {
        "train_groups": sorted(train_groups),
        "val_groups": sorted(val_groups),
        "test_groups": sorted(test_groups),
    }
    return train_idx, val_idx, test_idx, split_names


def _resolve_keep_classes(
    all_class_names: list[str],
    drop_classes: Sequence[str],
    drop_class_mode: str = "background",
    base_ce_weights: Sequence[float] = DEFAULT_CE_CLASS_WEIGHTS,
) -> tuple[list[int], list[str], np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
    """Resolve active classes, contiguous label LUT, optional ignore LUT, and sliced CE weights."""
    if len(all_class_names) < 2:
        raise ValueError(f"Expected at least 2 classes (background + foreground), got {all_class_names}")
    if drop_class_mode not in ("background", "ignore"):
        raise ValueError(f"Unsupported drop_class_mode {drop_class_mode!r}. Expected 'background' or 'ignore'.")

    if not drop_classes:
        keep_idx = list(range(len(all_class_names)))
        active_names = list(all_class_names)
        label_lut = None
        ignore_class_lut = None
    else:
        unknown = sorted(set(drop_classes) - set(all_class_names))
        if unknown:
            raise ValueError(f"Unknown class(es) {unknown}. Valid classes: {all_class_names}")
        bg_name = all_class_names[0]
        drop_set = set(drop_classes)
        if bg_name in drop_set:
            raise ValueError(f"Cannot drop background class {bg_name!r} (index 0).")

        keep_idx = [i for i, name in enumerate(all_class_names) if name not in drop_set]
        if len(keep_idx) < 2:
            raise ValueError("Cannot drop all foreground classes; at least one boundary class must remain.")

        active_names = [all_class_names[i] for i in keep_idx]
        label_lut = np.zeros(len(all_class_names), dtype=np.int64)
        for new_idx, orig_idx in enumerate(keep_idx):
            label_lut[orig_idx] = new_idx

        if drop_class_mode == "ignore":
            ignore_class_lut = np.array([name in drop_set for name in all_class_names], dtype=bool)
        else:
            ignore_class_lut = None

    if len(base_ce_weights) == len(all_class_names):
        active_ce_weights = tuple(float(base_ce_weights[i]) for i in keep_idx)
    else:
        active_ce_weights = tuple(0.1 if i == 0 else 1.0 for i in keep_idx)

    return keep_idx, active_names, label_lut, ignore_class_lut, active_ce_weights


def compute_split_class_diagnostics(
    data_dir: Path,
    split_indices: dict[str, np.ndarray],
    split_groups: dict[str, list[str]],
    class_names: list[str],
    output_dir: Path,
    label_lut: np.ndarray | None = None,
    ignore_class_lut: np.ndarray | None = None,
) -> dict[str, dict]:
    """Scan y.npy & valid_mask.npy to report valid coverage, class pixel %, and tile presence per split."""
    t0 = time.perf_counter()
    y_mm = np.load(data_dir / "y.npy", mmap_mode="r")
    m_mm = np.load(data_dir / "valid_mask.npy", mmap_mode="r")
    num_classes = len(class_names)

    report: dict[str, dict] = {}
    for split_name, indices in split_indices.items():
        n_tiles = int(len(indices))
        n_groups = int(len(split_groups.get(f"{split_name}_groups", [])))
        total_pixels = 0
        valid_pixels = 0
        class_pixels = np.zeros(num_classes, dtype=np.int64)
        tile_presence = np.zeros(num_classes, dtype=np.int64)

        for idx in indices:
            y_tile = y_mm[int(idx)]
            valid = m_mm[int(idx)] > 0.5
            if label_lut is not None:
                raw_y_clipped = np.clip(y_tile, 0, len(label_lut) - 1)
                if ignore_class_lut is not None:
                    valid = valid & (~ignore_class_lut[raw_y_clipped])
                y_mapped = label_lut[raw_y_clipped]
            else:
                y_mapped = np.clip(y_tile, 0, num_classes - 1)

            total_pixels += int(y_tile.size)
            v_cnt = int(valid.sum())
            valid_pixels += v_cnt
            if v_cnt > 0:
                y_valid = y_mapped[valid]
                counts = np.bincount(y_valid.astype(np.int64, copy=False), minlength=num_classes)
                class_pixels += counts
                tile_presence += (counts > 0).astype(np.int64)

        valid_pct = (100.0 * valid_pixels / total_pixels) if total_pixels > 0 else 0.0
        pixel_pct = {
            name: (100.0 * int(class_pixels[c]) / valid_pixels) if valid_pixels > 0 else 0.0
            for c, name in enumerate(class_names)
        }
        presence_pct = {
            name: (100.0 * int(tile_presence[c]) / n_tiles) if n_tiles > 0 else 0.0
            for c, name in enumerate(class_names)
        }
        report[split_name] = {
            "num_tiles": n_tiles,
            "num_groups": n_groups,
            "valid_pixel_pct": valid_pct,
            "class_pixel_counts": {name: int(class_pixels[c]) for c, name in enumerate(class_names)},
            "class_pixel_pct": pixel_pct,
            "class_tile_presence_pct": presence_pct,
        }

    elapsed = time.perf_counter() - t0
    print(f"\n[Split Diagnostics] Class balance over valid_mask == 1 ({_format_duration(elapsed)}):", flush=True)
    fg_names = class_names[1:]
    for split_name in ("train", "val", "test"):
        if split_name not in report or report[split_name]["num_tiles"] == 0:
            continue
        info = report[split_name]
        pix_str = " ".join(f"{name}={info['class_pixel_pct'][name]:.3f}%" for name in class_names)
        pres_str = " ".join(f"{name}={info['class_tile_presence_pct'][name]:.1f}%" for name in fg_names)
        print(
            f"  {split_name:<5} | tiles={info['num_tiles']:>5} | groups={info['num_groups']:>3} | "
            f"valid={info['valid_pixel_pct']:5.1f}% | pix({pix_str}) | tile_presence({pres_str})",
            flush=True,
        )

    if report.get("train", {}).get("num_tiles", 0) > 0 and report.get("val", {}).get("num_tiles", 0) > 0:
        shifts: list[str] = []
        for name in fg_names:
            tr_p = report["train"]["class_pixel_pct"][name]
            va_p = report["val"]["class_pixel_pct"][name]
            if tr_p > 0:
                rel_diff = (va_p - tr_p) / tr_p
                if abs(rel_diff) >= 0.25:
                    shifts.append(f"{name}: val {va_p:.3f}% vs train {tr_p:.3f}% ({rel_diff:+.0%})")
        if shifts:
            print(f"  [Split Check] Warning — >25% relative train/val boundary shift: {'; '.join(shifts)}", flush=True)
        else:
            print("  [Split Check] Train and val foreground pixel shares are within 25% relative balance.", flush=True)

    diag_path = output_dir / "split_diagnostics.json"
    diag_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  Saved split diagnostics to {diag_path}\n", flush=True)
    return report


class MemmapBoundaryDataset(Dataset):
    """Streams z-scored float16 tiles directly from disk without loading all data into RAM."""

    def __init__(
        self,
        data_dir: Path,
        indices: np.ndarray,
        append_valid_channel: bool = False,
        keep_channel_indices: Sequence[int] | None = None,
        perm_raw_channels: Sequence[int] | None = None,
        perm_donor_map: dict[int, int] | None = None,
        label_lut: np.ndarray | None = None,
        ignore_class_lut: np.ndarray | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.append_valid_channel = append_valid_channel
        self.keep_channel_indices = list(keep_channel_indices) if keep_channel_indices is not None else None
        self.perm_raw_channels = set(perm_raw_channels) if perm_raw_channels else set()
        self.perm_donor_map = perm_donor_map
        self.label_lut = np.asarray(label_lut, dtype=np.int64) if label_lut is not None else None
        self.ignore_class_lut = np.asarray(ignore_class_lut, dtype=bool) if ignore_class_lut is not None else None
        self._X = None
        self._y = None
        self._mask = None

    def _ensure_open(self) -> None:
        if self._X is None:
            self._X = np.load(self.data_dir / "X.npy", mmap_mode="r")
            self._y = np.load(self.data_dir / "y.npy", mmap_mode="r")
            self._mask = np.load(self.data_dir / "valid_mask.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_open()
        idx = int(self.indices[item])

        raw_tile = self._X[idx]
        keep = self.keep_channel_indices
        x_np = np.array(raw_tile if keep is None else raw_tile[keep], dtype=np.float32, copy=True)

        if self.perm_raw_channels and self.perm_donor_map is not None:
            donor_idx = int(self.perm_donor_map[idx])
            effective_keep = range(x_np.shape[0]) if keep is None else keep
            for out_pos, raw_ch in enumerate(effective_keep):
                if raw_ch in self.perm_raw_channels:
                    x_np[out_pos] = np.asarray(self._X[donor_idx, raw_ch], dtype=np.float32)

        raw_y = np.asarray(self._y[idx], dtype=np.int64)
        raw_m_np = np.array(self._mask[idx], dtype=np.float32, copy=True)
        # Keep geometric valid_mask separate from ignored-label mask so append_valid_channel cannot leak labels.
        eval_m_np = raw_m_np.copy() if (self.append_valid_channel and self.ignore_class_lut is not None) else raw_m_np

        if self.label_lut is not None:
            raw_y_clipped = np.clip(raw_y, 0, len(self.label_lut) - 1)
            if self.ignore_class_lut is not None:
                eval_m_np[self.ignore_class_lut[raw_y_clipped]] = 0.0
            y_np = np.array(self.label_lut[raw_y_clipped], dtype=np.int64, copy=True)
        else:
            y_np = np.array(raw_y, dtype=np.int64, copy=True)

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        mask = torch.from_numpy(eval_m_np)

        if self.append_valid_channel:
            x = torch.cat([x, torch.from_numpy(raw_m_np).unsqueeze(0)], dim=0)

        return x, y, mask


class _CyclingDataLoader:
    """Continuously yields micro-batches across sub-epoch boundaries, reshuffling each pass."""

    def __init__(self, loader: DataLoader, initial_batches_yielded: int = 0):
        if len(loader) == 0:
            raise ValueError("Cannot cycle an empty DataLoader.")
        self.loader = loader
        self._iter = iter(loader)
        self.batches_yielded = int(initial_batches_yielded)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        try:
            batch = next(self._iter)
        except StopIteration:
            self._iter = iter(self.loader)
            batch = next(self._iter)
        self.batches_yielded += 1
        return batch

    @property
    def data_passes(self) -> float:
        return self.batches_yielded / max(len(self.loader), 1)


def _group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm is batch-size invariant, critical when micro-batch size is small."""
    return nn.GroupNorm(math.gcd(num_channels, max_groups), num_channels)


def _make_activation(name: str, leaky_slope: float = 0.01) -> nn.Module:
    key = name.lower()
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=leaky_slope, inplace=True)
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "silu":
        return nn.SiLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation {name!r}. Choose from: leaky_relu, relu, silu, gelu.")


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_convs: int = 2,
        activation: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_ch
        for _ in range(num_convs):
            layers.extend(
                [
                    nn.Conv2d(ch, out_ch, kernel_size=3, padding=1, bias=False),
                    _group_norm(out_ch),
                    _make_activation(activation, leaky_slope),
                ]
            )
            ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScaleBranch(nn.Module):
    """Maps a skip tensor at another scale to cat_ch, compressing BEFORE upsampling."""

    def __init__(
        self,
        in_ch: int,
        cat_ch: int,
        scale_op: str = "same",
        factor: int = 1,
        activation: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        ops: list[nn.Module] = []
        if scale_op == "up" and factor > 1:
            ops.extend(
                [
                    nn.Conv2d(in_ch, cat_ch, kernel_size=1, bias=False),
                    _group_norm(cat_ch),
                    _make_activation(activation, leaky_slope),
                    nn.Upsample(scale_factor=factor, mode="bilinear", align_corners=False),
                    nn.Conv2d(cat_ch, cat_ch, kernel_size=3, padding=1, bias=False),
                    _group_norm(cat_ch),
                    _make_activation(activation, leaky_slope),
                ]
            )
        else:
            if scale_op == "down" and factor > 1:
                ops.append(nn.MaxPool2d(kernel_size=factor, stride=factor, ceil_mode=True))
            ops.extend(
                [
                    nn.Conv2d(in_ch, cat_ch, kernel_size=3, padding=1, bias=False),
                    _group_norm(cat_ch),
                    _make_activation(activation, leaky_slope),
                ]
            )
        self.net = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet3PlusDecoderStage(nn.Module):
    """Full-scale skip aggregation combining all 5 resolution levels."""

    def __init__(
        self,
        branch_specs: list[tuple[int, str, int]],
        cat_ch: int,
        activation: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                ScaleBranch(
                    in_ch,
                    cat_ch,
                    scale_op=op,
                    factor=fac,
                    activation=activation,
                    leaky_slope=leaky_slope,
                )
                for in_ch, op, fac in branch_specs
            ]
        )
        up_ch = len(branch_specs) * cat_ch
        self.fuse = ConvBlock(up_ch, up_ch, num_convs=1, activation=activation, leaky_slope=leaky_slope)

    def forward(self, *features: torch.Tensor) -> torch.Tensor:
        projected = [branch(feat) for branch, feat in zip(self.branches, features)]
        return self.fuse(torch.cat(projected, dim=1))


class UNet3Plus(nn.Module):
    """UNet 3+ (Huang et al., 2020) adapted with pre-upsample compression & GroupNorm."""

    def __init__(
        self,
        in_channels: int = 7,
        num_classes: int = 4,
        base_channels: int = 32,
        cat_channels: int = 32,
        activation: str = "leaky_relu",
        leaky_slope: float = 0.01,
        dropout: float = 0.0,
        use_checkpoint: bool = True,
        deep_supervision: bool = False,
    ):
        super().__init__()
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        self.use_checkpoint = use_checkpoint
        self.deep_supervision = deep_supervision
        self.dropout = float(dropout)
        self.drop2d: nn.Module = nn.Dropout2d(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        f1, f2, f3, f4, f5 = [base_channels * m for m in (1, 2, 4, 8, 16)]
        up_ch = 5 * cat_channels

        self.enc1 = ConvBlock(in_channels, f1, activation=activation, leaky_slope=leaky_slope)
        self.enc2 = ConvBlock(f1, f2, activation=activation, leaky_slope=leaky_slope)
        self.enc3 = ConvBlock(f2, f3, activation=activation, leaky_slope=leaky_slope)
        self.enc4 = ConvBlock(f3, f4, activation=activation, leaky_slope=leaky_slope)
        self.enc5 = ConvBlock(f4, f5, activation=activation, leaky_slope=leaky_slope)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = UNet3PlusDecoderStage(
            [(f1, "down", 8), (f2, "down", 4), (f3, "down", 2), (f4, "same", 1), (f5, "up", 2)],
            cat_channels,
            activation=activation,
            leaky_slope=leaky_slope,
        )
        self.dec3 = UNet3PlusDecoderStage(
            [(f1, "down", 4), (f2, "down", 2), (f3, "same", 1), (up_ch, "up", 2), (f5, "up", 4)],
            cat_channels,
            activation=activation,
            leaky_slope=leaky_slope,
        )
        self.dec2 = UNet3PlusDecoderStage(
            [(f1, "down", 2), (f2, "same", 1), (up_ch, "up", 2), (up_ch, "up", 4), (f5, "up", 8)],
            cat_channels,
            activation=activation,
            leaky_slope=leaky_slope,
        )
        self.dec1 = UNet3PlusDecoderStage(
            [(f1, "same", 1), (up_ch, "up", 2), (up_ch, "up", 4), (up_ch, "up", 8), (f5, "up", 16)],
            cat_channels,
            activation=activation,
            leaky_slope=leaky_slope,
        )

        self.head1 = nn.Conv2d(up_ch, num_classes, kernel_size=3, padding=1)
        if deep_supervision:
            self.head2 = nn.Sequential(
                nn.Conv2d(up_ch, num_classes, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            )
            self.head3 = nn.Sequential(
                nn.Conv2d(up_ch, num_classes, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            )
            self.head4 = nn.Sequential(
                nn.Conv2d(up_ch, num_classes, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=8, mode="bilinear", align_corners=False),
            )
            self.head5 = nn.Sequential(
                nn.Conv2d(f5, num_classes, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=16, mode="bilinear", align_corners=False),
            )

    def _run_ckpt(self, module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self._run_ckpt(self.enc2, self.pool(e1))
        e3 = self._run_ckpt(self.enc3, self.pool(e2))
        e4 = self.drop2d(self._run_ckpt(self.enc4, self.pool(e3)))
        e5 = self.drop2d(self._run_ckpt(self.enc5, self.pool(e4)))

        d4 = self.drop2d(self._run_ckpt(self.dec4, e1, e2, e3, e4, e5))
        d3 = self.drop2d(self._run_ckpt(self.dec3, e1, e2, e3, d4, e5))
        d2 = self._run_ckpt(self.dec2, e1, e2, d3, d4, e5)
        d1 = self._run_ckpt(self.dec1, e1, d2, d3, d4, e5)

        out1 = self.head1(d1)
        if self.deep_supervision and self.training:
            return [out1, self.head2(d2), self.head3(d3), self.head4(d4), self.head5(e5)]
        return out1


def _masked_fss_batch_sums(
    pred_fg: torch.Tensor,
    target_fg: torch.Tensor,
    valid_mask: torch.Tensor,
    kernel_sizes: tuple[int, ...],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Compute per-scale (fbs, fbs_ref) summed over (batch, H, W) within valid_mask == 1."""
    m = valid_mask.float().unsqueeze(1)
    pred_m = pred_fg.float() * m
    target_m = target_fg.float() * m
    dims = (0, 2, 3)

    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for k in kernel_sizes:
        if k == 1:
            f_pred = pred_m
            f_true = target_m
        else:
            pad = k // 2
            valid_frac = F.avg_pool2d(m, k, stride=1, padding=pad, count_include_pad=True)
            denom = valid_frac.clamp_min(1e-6)
            f_pred = F.avg_pool2d(pred_m, k, stride=1, padding=pad, count_include_pad=True) / denom
            f_true = F.avg_pool2d(target_m, k, stride=1, padding=pad, count_include_pad=True) / denom

        fbs = (((f_pred - f_true) ** 2) * m).sum(dim=dims)
        fbs_ref = ((f_pred ** 2 + f_true ** 2) * m).sum(dim=dims)
        results.append((fbs, fbs_ref))
    return results


def _normalize_fss_kernel_weights(
    kernel_sizes: Sequence[int],
    kernel_weights: Sequence[float] | None,
) -> tuple[float, ...]:
    """Validate and normalize per-kernel FSS weights so they sum to 1.0."""
    if not kernel_sizes:
        raise ValueError("kernel_sizes must contain at least one kernel size.")
    if kernel_weights is None:
        return tuple(1.0 / len(kernel_sizes) for _ in kernel_sizes)
    if len(kernel_weights) != len(kernel_sizes):
        raise ValueError(
            f"Length of kernel_weights ({len(kernel_weights)}) must match "
            f"kernel_sizes ({len(kernel_sizes)})."
        )
    weights = [float(w) for w in kernel_weights]
    if any((not math.isfinite(w)) or w < 0.0 for w in weights):
        raise ValueError(f"All kernel_weights must be finite and >= 0.0, got {kernel_weights}")
    total_w = sum(weights)
    if total_w <= 0.0:
        raise ValueError(f"Sum of kernel_weights must be > 0.0, got {kernel_weights}")
    return tuple(w / total_w for w in weights)


class MaskedBoundaryLoss(nn.Module):
    """
    Masked segmentation loss supporting three modes in float32 within valid_mask == 1:
- 'hybrid':  (1 - fss) * alpha + entropy * (1 - alpha)
- 'fss':     pure multi-scale (1 - fss)
- 'entropy': pure masked weighted cross-entropy
    """

    def __init__(
        self,
        mode: str = "hybrid",
        alpha: float = 0.6,
        num_classes: int = 4,
        kernel_sizes: tuple[int, ...] = (1, 5, 11, 21),
        kernel_weights: Sequence[float] | None = None,
        ce_class_weights: Sequence[float] = DEFAULT_CE_CLASS_WEIGHTS,
        empty_ref_frac: float = 0.0,
        eps: float = 1e-5,
    ):
        super().__init__()
        if mode not in ("hybrid", "fss", "entropy"):
            raise ValueError(f"Unsupported loss mode {mode!r}. Expected 'hybrid', 'fss', or 'entropy'.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if not kernel_sizes or any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError(f"All kernel_sizes must be positive odd integers, got {kernel_sizes}")
        if len(ce_class_weights) != num_classes:
            raise ValueError(
                f"Length of ce_class_weights ({len(ce_class_weights)}) must match num_classes ({num_classes})."
            )
        if empty_ref_frac < 0.0:
            raise ValueError(f"empty_ref_frac must be >= 0.0, got {empty_ref_frac}")
        self.mode = mode
        self.alpha = float(alpha)
        self.num_classes = num_classes
        self.kernel_sizes = tuple(kernel_sizes)
        self.kernel_weights = _normalize_fss_kernel_weights(self.kernel_sizes, kernel_weights)
        active_pairs = [(k, w) for k, w in zip(self.kernel_sizes, self.kernel_weights) if w > 0.0]
        self._active_kernels = tuple(k for k, _ in active_pairs)
        self._active_weights = tuple(w for _, w in active_pairs)
        self.empty_ref_frac = float(empty_ref_frac)
        self.eps = eps
        self.register_buffer("ce_weights", torch.tensor(ce_class_weights, dtype=torch.float32))

    def _compute_ce_loss(
        self,
        logits_f32: torch.Tensor,
        targets: torch.Tensor,
        mask_f32: torch.Tensor,
    ) -> torch.Tensor:
        ce_map = F.cross_entropy(logits_f32, targets, weight=self.ce_weights, reduction="none")
        return (ce_map * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)

    def _compute_fss_loss(
        self,
        logits_f32: torch.Tensor,
        targets: torch.Tensor,
        mask_f32: torch.Tensor,
    ) -> torch.Tensor:
        probs_fg = torch.softmax(logits_f32, dim=1)[:, 1:]
        targets_fg = (
            F.one_hot(targets.clamp(0, self.num_classes - 1), self.num_classes)
            .permute(0, 3, 1, 2)[:, 1:]
            .float()
        )
        scale_stats = _masked_fss_batch_sums(probs_fg, targets_fg, mask_f32, self._active_kernels)
        if self.empty_ref_frac > 0.0:
            valid_pixels = mask_f32.sum().clamp_min(1.0)
            has_target = (targets_fg * mask_f32.unsqueeze(1)).sum(dim=(0, 2, 3)) > 0.0
            empty_ref = (valid_pixels * self.empty_ref_frac).clamp_min(self.eps)
            fss_losses = [
                (fbs / torch.where(has_target, fbs_ref + self.eps, fbs_ref + empty_ref)).mean()
                for fbs, fbs_ref in scale_stats
            ]
        else:
            fss_losses = [
                1.0 - (1.0 - fbs / (fbs_ref + self.eps)).mean()
                for fbs, fbs_ref in scale_stats
            ]
        return sum(w * loss for w, loss in zip(self._active_weights, fss_losses))

    def forward_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (active_loss, masked_weighted_ce_loss) without extra autograd overhead."""
        logits_f32 = logits.float().contiguous()
        mask_f32 = valid_mask.float()

        if self.mode == "fss":
            fss_loss = self._compute_fss_loss(logits_f32, targets, mask_f32)
            with torch.no_grad():
                ce_loss = self._compute_ce_loss(logits_f32.detach(), targets, mask_f32)
            return fss_loss, ce_loss

        ce_loss = self._compute_ce_loss(logits_f32, targets, mask_f32)
        if self.mode == "entropy":
            return ce_loss, ce_loss

        fss_loss = self._compute_fss_loss(logits_f32, targets, mask_f32)
        return fss_loss * self.alpha + ce_loss * (1.0 - self.alpha), ce_loss

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f32 = logits.float().contiguous()
        mask_f32 = valid_mask.float()

        if self.mode == "fss":
            return self._compute_fss_loss(logits_f32, targets, mask_f32)
        if self.mode == "entropy":
            return self._compute_ce_loss(logits_f32, targets, mask_f32)

        fss_loss = self._compute_fss_loss(logits_f32, targets, mask_f32)
        ce_loss = self._compute_ce_loss(logits_f32, targets, mask_f32)
        return fss_loss * self.alpha + ce_loss * (1.0 - self.alpha)


def _fallback_masked_ce(
    criterion: nn.Module,
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        mask_f32 = valid_mask.float()
        ce_weights = getattr(criterion, "ce_weights", None)
        ce_map = F.cross_entropy(logits.detach().float().contiguous(), targets, weight=ce_weights, reduction="none")
        return (ce_map * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)


def compute_loss_and_ce(
    criterion: nn.Module,
    outputs: torch.Tensor | list[torch.Tensor],
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (active_loss, detached_primary_ce_loss)."""
    if isinstance(outputs, list):
        weights = [1.0, 0.5, 0.25, 0.25, 0.25]
        if hasattr(criterion, "forward_components"):
            loss0, ce0 = criterion.forward_components(outputs[0], targets, valid_mask)
        else:
            loss0 = criterion(outputs[0], targets, valid_mask)
            ce0 = _fallback_masked_ce(criterion, outputs[0], targets, valid_mask)
        total = weights[0] * loss0 + sum(
            w * criterion(out, targets, valid_mask) for w, out in zip(weights[1:], outputs[1:])
        )
        return total / sum(weights), ce0.detach()

    if hasattr(criterion, "forward_components"):
        loss, ce_loss = criterion.forward_components(outputs, targets, valid_mask)
        return loss, ce_loss.detach()

    loss = criterion(outputs, targets, valid_mask)
    ce_loss = _fallback_masked_ce(criterion, outputs, targets, valid_mask)
    return loss, ce_loss.detach()


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def _extract_monitor_value(stats: EvalStats, metric_name: str) -> float:
    if metric_name == "val_fg_iou":
        return float(stats["mean_fg_iou"])
    if metric_name == "val_loss":
        return float(stats["loss"])
    if metric_name == "val_ce":
        return float(stats["ce_loss"])
    if metric_name == "val_mean_fss":
        if not stats["fg_fss_by_scale"]:
            raise ValueError("Cannot monitor 'val_mean_fss' when eval_fss_scales is empty.")
        return float(stats["mean_fg_fss"])
    raise ValueError(f"Unsupported monitor metric {metric_name!r}. Choose from {MONITOR_METRICS}.")


def _is_metric_improved(current: float, best: float, metric_name: str, min_delta: float = 0.0) -> bool:
    if math.isnan(current):
        return False
    if math.isinf(best):
        return True
    if metric_name in LOWER_IS_BETTER_METRICS:
        return current < (best - min_delta)
    return current > (best + min_delta)


class _MetricsAccumulator:
    """Accumulates sample-weighted loss/CE, per-class confusion counts, and per-scale/weighted FSS."""

    def __init__(
        self,
        num_classes: int,
        fss_scales: tuple[int, ...],
        device: torch.device,
        fss_weights: Sequence[float] | None = None,
    ):
        self.num_classes = num_classes
        self.fss_scales = tuple(fss_scales)
        self.fss_weights = (
            _normalize_fss_kernel_weights(self.fss_scales, fss_weights)
            if self.fss_scales
            else ()
        )
        self.total_loss = 0.0
        self.total_ce = 0.0
        self.n_samples = 0

        self.tp = torch.zeros(num_classes, dtype=torch.int64, device=device)
        self.fp = torch.zeros(num_classes, dtype=torch.int64, device=device)
        self.fn = torch.zeros(num_classes, dtype=torch.int64, device=device)

        n_fg = num_classes - 1
        self.fbs_accum = [torch.zeros(n_fg, dtype=torch.float64, device=device) for _ in self.fss_scales]
        self.fbs_ref_accum = [torch.zeros(n_fg, dtype=torch.float64, device=device) for _ in self.fss_scales]

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        loss_val: float,
        ce_val: float,
    ) -> torch.Tensor:
        batch_size = int(y.shape[0])
        self.total_loss += loss_val * batch_size
        self.total_ce += ce_val * batch_size
        self.n_samples += batch_size

        preds = logits.argmax(dim=1)
        valid = mask > 0.5
        preds_v = preds[valid]
        y_v = y[valid]
        for c in range(self.num_classes):
            p_c = preds_v == c
            t_c = y_v == c
            self.tp[c] += (p_c & t_c).sum()
            self.fp[c] += (p_c & ~t_c).sum()
            self.fn[c] += (~p_c & t_c).sum()

        if self.fss_scales:
            preds_fg = F.one_hot(preds, self.num_classes).permute(0, 3, 1, 2)[:, 1:].float()
            targets_fg = (
                F.one_hot(y.clamp(0, self.num_classes - 1), self.num_classes)
                .permute(0, 3, 1, 2)[:, 1:]
                .float()
            )
            scale_stats = _masked_fss_batch_sums(preds_fg, targets_fg, mask, self.fss_scales)
            for i, (fbs, fbs_ref) in enumerate(scale_stats):
                self.fbs_accum[i] += fbs.to(torch.float64)
                self.fbs_ref_accum[i] += fbs_ref.to(torch.float64)
        return preds

    @property
    def avg_loss(self) -> float:
        return self.total_loss / max(self.n_samples, 1)

    @property
    def avg_ce(self) -> float:
        return self.total_ce / max(self.n_samples, 1)

    def compute(self) -> EvalStats:
        tp_np = self.tp.cpu().numpy().astype(np.float64)
        fp_np = self.fp.cpu().numpy().astype(np.float64)
        fn_np = self.fn.cpu().numpy().astype(np.float64)

        iou = tp_np / np.maximum(tp_np + fp_np + fn_np, 1.0)
        csi = iou.copy()  # Critical Success Index: TP / (TP + FP + FN)
        far = np.where((tp_np + fp_np) > 0, fp_np / np.maximum(tp_np + fp_np, 1.0), 0.0)
        freq_bias = np.where((tp_np + fn_np) > 0, (tp_np + fp_np) / np.maximum(tp_np + fn_np, 1.0), 0.0)
        dice = (2.0 * tp_np) / np.maximum(2.0 * tp_np + fp_np + fn_np, 1.0)

        fg_fss_by_scale: dict[int, float] = {}
        fg_fss_per_class_by_scale: dict[int, np.ndarray] = {}
        n_fg = self.num_classes - 1
        fg_fss_weighted_per_class = np.zeros(n_fg, dtype=np.float64)
        for k, w, fbs_tot, fbs_ref_tot in zip(
            self.fss_scales, self.fss_weights, self.fbs_accum, self.fbs_ref_accum
        ):
            fbs_np = fbs_tot.cpu().numpy()
            ref_np = np.maximum(fbs_ref_tot.cpu().numpy(), 1e-12)
            per_cls_fss = 1.0 - fbs_np / ref_np
            fg_fss_per_class_by_scale[k] = per_cls_fss
            fg_fss_by_scale[k] = float(per_cls_fss.mean())
            fg_fss_weighted_per_class += w * per_cls_fss

        mean_fg_fss = float(fg_fss_weighted_per_class.mean()) if self.fss_scales else float("nan")

        return {
            "loss": self.avg_loss,
            "ce_loss": self.avg_ce,
            "iou_per_class": iou,
            "csi_per_class": csi,
            "far_per_class": far,
            "bias_per_class": freq_bias,
            "dice_per_class": dice,
            "mean_fg_iou": float(iou[1:].mean()),
            "mean_fg_csi": float(csi[1:].mean()),
            "mean_fg_far": float(far[1:].mean()),
            "mean_fg_bias": float(freq_bias[1:].mean()),
            "mean_fg_dice": float(dice[1:].mean()),
            "mean_fg_fss": mean_fg_fss,
            "fg_fss_weighted_per_class": fg_fss_weighted_per_class,
            "fg_fss_by_scale": fg_fss_by_scale,
            "fg_fss_per_class_by_scale": fg_fss_per_class_by_scale,
        }


class _SplitArrayWriter:
    """Streams split features, labels, masks, predictions, and optional float16 probs to .npy files."""

    def __init__(
        self,
        output_dir: Path,
        num_samples: int,
        num_classes: int,
        split_name: str = "test",
        save_probs: bool = False,
    ):
        self.output_dir = Path(output_dir)
        self.num_samples = int(num_samples)
        self.num_classes = int(num_classes)
        self.split_name = str(split_name)
        self.save_probs = bool(save_probs)
        self.cursor = 0
        self._x_mm: np.memmap | None = None
        self._y_mm: np.memmap | None = None
        self._mask_mm: np.memmap | None = None
        self._preds_mm: np.memmap | None = None
        self._probs_mm: np.memmap | None = None
        self.saved_paths: list[Path] = []

    def _init_files(self, in_channels: int, height: int, width: int) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.split_name
        x_path = self.output_dir / f"{prefix}_X.npy"
        y_path = self.output_dir / f"{prefix}_y.npy"
        m_path = self.output_dir / f"{prefix}_valid_mask.npy"
        p_path = self.output_dir / f"{prefix}_preds.npy"

        self._x_mm = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.float16, shape=(self.num_samples, in_channels, height, width)
        )
        self._y_mm = np.lib.format.open_memmap(
            y_path, mode="w+", dtype=np.uint8, shape=(self.num_samples, height, width)
        )
        self._mask_mm = np.lib.format.open_memmap(
            m_path, mode="w+", dtype=np.uint8, shape=(self.num_samples, height, width)
        )
        self._preds_mm = np.lib.format.open_memmap(
            p_path, mode="w+", dtype=np.uint8, shape=(self.num_samples, height, width)
        )
        self.saved_paths = [x_path, y_path, m_path, p_path]

        if self.save_probs:
            pr_path = self.output_dir / f"{prefix}_probs.npy"
            self._probs_mm = np.lib.format.open_memmap(
                pr_path, mode="w+", dtype=np.float16, shape=(self.num_samples, self.num_classes, height, width)
            )
            self.saved_paths.append(pr_path)

    def write_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        preds: torch.Tensor,
        logits: torch.Tensor | None = None,
    ) -> None:
        bs, in_ch, height, width = (int(v) for v in x.shape)
        if self._x_mm is None:
            self._init_files(in_ch, height, width)

        end = self.cursor + bs
        if end > self.num_samples:
            raise RuntimeError(
                f"Attempted to write {end} {self.split_name} samples into memmap of length {self.num_samples}."
            )

        assert self._x_mm is not None and self._y_mm is not None
        assert self._mask_mm is not None and self._preds_mm is not None

        # Convert channels_last CUDA inputs back to contiguous NCHW before saving.
        self._x_mm[self.cursor:end] = (
            x.detach().to(device="cpu", dtype=torch.float16).contiguous(memory_format=torch.contiguous_format).numpy()
        )
        self._y_mm[self.cursor:end] = y.detach().to(device="cpu", dtype=torch.uint8).numpy()
        self._mask_mm[self.cursor:end] = (mask.detach() > 0.5).to(device="cpu", dtype=torch.uint8).numpy()
        self._preds_mm[self.cursor:end] = preds.detach().to(device="cpu", dtype=torch.uint8).numpy()

        if self._probs_mm is not None:
            if logits is None:
                raise ValueError("logits tensor is required when save_probs=True.")
            # Softmax in float32 first to avoid FP16 precision issues, then cast to float16 for disk streaming.
            probs = torch.softmax(logits.detach().float().contiguous(), dim=1)
            self._probs_mm[self.cursor:end] = probs.to(device="cpu", dtype=torch.float16).numpy()

        self.cursor = end

    def close(self, check_complete: bool = True) -> list[Path]:
        for attr in ("_x_mm", "_y_mm", "_mask_mm", "_preds_mm", "_probs_mm"):
            mm = getattr(self, attr)
            if mm is not None:
                mm.flush()
                setattr(self, attr, None)
        if check_complete and self.cursor != self.num_samples:
            raise RuntimeError(
                f"Wrote {self.cursor} {self.split_name} samples, expected {self.num_samples}."
            )
        return list(self.saved_paths)


def _save_split_metadata(
    output_dir: Path,
    meta: np.lib.npyio.NpzFile,
    split_idx: np.ndarray,
    all_channel_names: list[str],
    keep_channel_indices: list[int],
    active_class_names: list[str],
    append_valid_channel: bool,
    ckpt_path: Path,
    ckpt_epoch: int | str,
    save_probs: bool,
    split_name: str = "test",
) -> Path:
    """Save aligned metadata for {split}_X/y/valid_mask/preds/(probs).npy for easy Jupyter plotting."""
    n_total = len(meta["group_id"])
    n_raw_ch = len(all_channel_names)
    physical_names = [all_channel_names[i] for i in keep_channel_indices]
    input_names = physical_names + (["VALID_MASK"] if append_valid_channel else [])

    payload: dict[str, np.ndarray] = {
        "split": np.asarray(split_name),
        f"{split_name}_indices": np.asarray(split_idx, dtype=np.int64),
        "channel_names": np.asarray(input_names),
        "physical_channel_names": np.asarray(physical_names),
        "class_names": np.asarray(active_class_names),
        "append_valid_channel": np.asarray(append_valid_channel),
        "saved_probs": np.asarray(save_probs),
        "checkpoint_path": np.asarray(str(ckpt_path)),
        "checkpoint_epoch": np.asarray(int(ckpt_epoch) if isinstance(ckpt_epoch, (int, np.integer)) else 0),
    }

    for key in ("channel_units", "channel_mean", "channel_std", "channel_min", "channel_max"):
        if key in meta.files and meta[key].ndim >= 1 and meta[key].shape[0] == n_raw_ch:
            payload[key] = meta[key][keep_channel_indices]

    for key in (
        "group_id",
        "source_file",
        "source_time_index",
        "jitter_label",
        "jitter_dx_km",
        "jitter_dy_km",
        "rotation_deg",
        "dx_m",
        "dy_m",
        "pivot_yx",
    ):
        if key in meta.files and meta[key].ndim >= 1 and meta[key].shape[0] == n_total:
            payload[key] = meta[key][split_idx]

    for key in ("normalization_applied", "wind_frame", "crop_size"):
        if key in meta.files:
            payload[key] = meta[key]

    out_path = output_dir / f"{split_name}_metadata.npz"
    np.savez(out_path, **payload)
    return out_path


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
    fss_scales: tuple[int, ...] = (1, 5, 11, 21),
    fss_weights: Sequence[float] | None = None,
    split_label: str = "Val",
    log_every: int = 25,
    channels_last: bool = False,
    array_writer: _SplitArrayWriter | None = None,
) -> EvalStats:
    model.eval()
    n_batches = len(loader)
    t0 = time.perf_counter()

    metrics = _MetricsAccumulator(
        num_classes=num_classes,
        fss_scales=fss_scales,
        device=device,
        fss_weights=fss_weights,
    )
    amp_enabled = use_amp and device.type == "cuda"
    mem_fmt = torch.channels_last if (channels_last and device.type == "cuda") else torch.contiguous_format

    for step, (x, y, mask) in enumerate(loader, start=1):
        x = x.to(device, memory_format=mem_fmt, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(x)
            if isinstance(logits, list):
                logits = logits[0]
            loss, ce_loss = compute_loss_and_ce(criterion, logits, y, mask)

        preds = metrics.update(logits, y, mask, float(loss.item()), float(ce_loss.item()))
        if array_writer is not None:
            array_writer.write_batch(x, y, mask, preds, logits if array_writer.save_probs else None)

        if log_every > 0 and (step % log_every == 0 or step == n_batches):
            elapsed = time.perf_counter() - t0
            print(
                f"  [{split_label}] batch {step:>{len(str(n_batches))}}/{n_batches} "
                f"({100.0 * step / max(n_batches, 1):5.1f}%) | avg_loss={metrics.avg_loss:.4f} | "
                f"avg_CE={metrics.avg_ce:.4f} | elapsed={_format_duration(elapsed)}",
                flush=True,
            )

    return metrics.compute()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    accum_steps: int,
    grad_clip_norm: float,
    use_amp: bool,
    fss_scales: tuple[int, ...] = (1, 5, 11, 21),
    fss_weights: Sequence[float] | None = None,
    collect_metrics: bool = True,
    steps_per_epoch: int = 0,
    batch_cycler: _CyclingDataLoader | None = None,
    epoch: int = 1,
    total_epochs: int = 1,
    log_every: int = 25,
    channels_last: bool = False,
) -> tuple[float, EvalStats | None]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = use_amp and device.type == "cuda"
    mem_fmt = torch.channels_last if (channels_last and device.type == "cuda") else torch.contiguous_format
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics = (
        _MetricsAccumulator(
            num_classes=num_classes,
            fss_scales=fss_scales,
            device=device,
            fss_weights=fss_weights,
        )
        if collect_metrics
        else None
    )
    total_loss_weighted = 0.0
    total_ce_weighted = 0.0
    total_samples = 0
    window_loss = 0.0
    window_count = 0

    if steps_per_epoch > 0:
        if batch_cycler is None:
            raise ValueError("batch_cycler is required when steps_per_epoch > 0.")
        n_steps = steps_per_epoch * accum_steps
        batch_stream = (batch_cycler.next_batch() for _ in range(n_steps))
    else:
        n_steps = len(loader)
        batch_stream = iter(loader)

    step_width = len(str(max(n_steps, 1)))
    t0 = time.perf_counter()

    for step, (x, y, mask) in enumerate(batch_stream):
        x = x.to(device, memory_format=mem_fmt, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        batch_size = int(y.shape[0])

        remainder = n_steps % accum_steps
        in_tail = remainder != 0 and step >= (n_steps - remainder)
        window_size = remainder if in_tail else accum_steps

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
            outputs = model(x)
            loss, ce_loss = compute_loss_and_ce(criterion, outputs, y, mask)

        loss_val = float(loss.item())
        ce_val = float(ce_loss.item())
        primary_logits = (outputs[0] if isinstance(outputs, list) else outputs).detach() if metrics is not None else None

        scaler.scale(loss / window_size).backward()
        del outputs, loss, ce_loss

        # Accumulate metrics after backward() so metric buffers never stack on peak activation VRAM.
        if metrics is not None and primary_logits is not None:
            metrics.update(primary_logits, y, mask, loss_val, ce_val)
            del primary_logits

        total_loss_weighted += loss_val * batch_size
        total_ce_weighted += ce_val * batch_size
        total_samples += batch_size
        window_loss += loss_val
        window_count += 1

        is_boundary = ((step + 1) % accum_steps == 0) or ((step + 1) == n_steps)
        if is_boundary:
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        cur_step = step + 1
        if log_every > 0 and (cur_step == 1 or cur_step % log_every == 0 or cur_step == n_steps):
            elapsed = time.perf_counter() - t0
            sec_per_batch = elapsed / cur_step
            eta_sec = sec_per_batch * (n_steps - cur_step)
            vram_str = ""
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                vram_str = f" | peak_VRAM={peak_gb:.2f}GB"
            print(
                f"  [Train {epoch:03d}/{total_epochs}] step {cur_step:>{step_width}}/{n_steps} "
                f"({100.0 * cur_step / max(n_steps, 1):5.1f}%) | "
                f"avg_loss={total_loss_weighted / max(total_samples, 1):.4f} | "
                f"avg_CE={total_ce_weighted / max(total_samples, 1):.4f} | "
                f"recent_loss={window_loss / max(window_count, 1):.4f} | "
                f"{sec_per_batch:.2f}s/batch | ETA {_format_duration(eta_sec)}{vram_str}",
                flush=True,
            )
            window_loss = 0.0
            window_count = 0

    opt_loss = total_loss_weighted / max(total_samples, 1)
    return opt_loss, (metrics.compute() if metrics is not None else None)


def _save_checkpoint(path: Path, payload: dict) -> None:
    """Write checkpoint atomically so interrupted runs do not leave corrupted .pt files."""
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _flatten_split_stats(
    prefix: str,
    stats: EvalStats,
    class_names: list[str],
) -> dict[str, float]:
    fg_class_names = class_names[1:]
    row: dict[str, float] = {
        f"{prefix}_loss": float(stats["loss"]),
        f"{prefix}_ce": float(stats["ce_loss"]),
        f"{prefix}_fg_iou": float(stats["mean_fg_iou"]),
        f"{prefix}_fg_csi": float(stats["mean_fg_csi"]),
        f"{prefix}_fg_dice": float(stats["mean_fg_dice"]),
        f"{prefix}_fg_far": float(stats["mean_fg_far"]),
        f"{prefix}_fg_bias": float(stats["mean_fg_bias"]),
    }
    if stats["fg_fss_by_scale"]:
        row[f"{prefix}_mean_fss"] = float(stats["mean_fg_fss"])
    for name, val in zip(class_names, stats["iou_per_class"]):
        row[f"{prefix}_iou_{name}"] = float(val)
    for name, val in zip(class_names, stats["csi_per_class"]):
        row[f"{prefix}_csi_{name}"] = float(val)
    for name, val in zip(class_names, stats["far_per_class"]):
        row[f"{prefix}_far_{name}"] = float(val)
    for name, val in zip(class_names, stats["bias_per_class"]):
        row[f"{prefix}_bias_{name}"] = float(val)
    for name, val in zip(class_names, stats["dice_per_class"]):
        row[f"{prefix}_dice_{name}"] = float(val)
    if stats["fg_fss_by_scale"]:
        for name, val in zip(fg_class_names, stats["fg_fss_weighted_per_class"]):
            row[f"{prefix}_mean_fss_{name}"] = float(val)
    for scale, val in stats["fg_fss_by_scale"].items():
        row[f"{prefix}_fss_{scale}"] = float(val)
    for scale, per_cls_vals in stats["fg_fss_per_class_by_scale"].items():
        for name, val in zip(fg_class_names, per_cls_vals):
            row[f"{prefix}_fss_{scale}_{name}"] = float(val)
    return row


def _stats_to_flat_row(
    epoch: int,
    data_passes: float,
    lr: float,
    train_opt_loss: float,
    train_stats: EvalStats,
    val_stats: EvalStats,
    class_names: list[str],
    train_eval_mode: str = "online",
) -> dict[str, int | float]:
    row: dict[str, int | float] = {
        "epoch": epoch,
        "data_passes": float(data_passes),
        "lr": float(lr),
    }
    if train_eval_mode == "post_epoch":
        row["train_opt_loss"] = float(train_opt_loss)
    row.update(_flatten_split_stats("train", train_stats, class_names))
    row.update(_flatten_split_stats("val", val_stats, class_names))
    return row


def _write_metrics_history(output_dir: Path, history: list[dict[str, int | float]]) -> None:
    if not history:
        return
    json_path = output_dir / "metrics_history.json"
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    csv_path = output_dir / "metrics_history.csv"
    fieldnames = list(dict.fromkeys(k for row in history for k in row.keys()))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(history)


def _format_per_class(values: np.ndarray, class_names: list[str]) -> str:
    return " ".join(f"{name}={val:.4f}" for name, val in zip(class_names, values))


def _format_eval_summary(
    stats: EvalStats,
    class_names: list[str],
    indent: str = "  ",
) -> str:
    fg_names = class_names[1:]
    has_fss = bool(stats["fg_fss_by_scale"])
    fss_scales_str = " ".join(f"FSS@{k}={val:.4f}" for k, val in stats["fg_fss_by_scale"].items())
    fss_header = f" | mean_FSS={stats['mean_fg_fss']:.4f} | {fss_scales_str}" if has_fss else ""
    csi_str = _format_per_class(stats["csi_per_class"], class_names)
    far_str = _format_per_class(stats["far_per_class"], class_names)
    bias_str = _format_per_class(stats["bias_per_class"], class_names)
    fss_per_cls_parts = (
        [f"mean_FSS({_format_per_class(stats['fg_fss_weighted_per_class'], fg_names)})"]
        if has_fss
        else []
    )
    fss_per_cls_parts.extend(
        f"FSS@{k}({_format_per_class(vals, fg_names)})"
        for k, vals in stats["fg_fss_per_class_by_scale"].items()
    )
    fss_per_cls_line = f"\n{indent}{' | '.join(fss_per_cls_parts)}" if fss_per_cls_parts else ""
    return (
        f"fg_CSI={stats['mean_fg_csi']:.4f} | fg_Dice={stats['mean_fg_dice']:.4f} | "
        f"fg_FAR={stats['mean_fg_far']:.4f} | fg_Bias={stats['mean_fg_bias']:.4f}{fss_header}\n"
        f"{indent}CSI({csi_str}) | FAR({far_str}) | Bias({bias_str}){fss_per_cls_line}"
    )


def _serialize_eval_stats(stats: EvalStats, class_names: list[str]) -> dict:
    fg_names = class_names[1:]
    has_fss = bool(stats["fg_fss_by_scale"])
    return {
        "loss": float(stats["loss"]),
        "ce_loss": float(stats["ce_loss"]),
        "mean_fg_iou": float(stats["mean_fg_iou"]),
        "mean_fg_csi": float(stats["mean_fg_csi"]),
        "mean_fg_dice": float(stats["mean_fg_dice"]),
        "mean_fg_far": float(stats["mean_fg_far"]),
        "mean_fg_bias": float(stats["mean_fg_bias"]),
        "mean_fg_fss": float(stats["mean_fg_fss"]) if has_fss else None,
        "iou_per_class": {name: float(val) for name, val in zip(class_names, stats["iou_per_class"])},
        "csi_per_class": {name: float(val) for name, val in zip(class_names, stats["csi_per_class"])},
        "far_per_class": {name: float(val) for name, val in zip(class_names, stats["far_per_class"])},
        "bias_per_class": {name: float(val) for name, val in zip(class_names, stats["bias_per_class"])},
        "dice_per_class": {name: float(val) for name, val in zip(class_names, stats["dice_per_class"])},
        "fg_fss_weighted_per_class": (
            {name: float(val) for name, val in zip(fg_names, stats["fg_fss_weighted_per_class"])}
            if has_fss
            else {}
        ),
        "fg_fss_by_scale": {str(k): float(val) for k, val in stats["fg_fss_by_scale"].items()},
        "fg_fss_per_class_by_scale": {
            str(k): {name: float(val) for name, val in zip(fg_names, vals)}
            for k, vals in stats["fg_fss_per_class_by_scale"].items()
        },
    }


def _save_split_metrics(
    output_dir: Path,
    best_ckpt_path: Path,
    best_epoch: int,
    split_groups: list[str],
    num_samples: int,
    split_stats: EvalStats,
    class_names: list[str],
    fss_kernels: Sequence[int],
    fss_kernel_weights: Sequence[float],
    split_name: str = "test",
) -> Path:
    payload = {
        "split": split_name,
        "checkpoint_path": str(best_ckpt_path),
        "checkpoint_epoch": int(best_epoch),
        f"num_{split_name}_samples": int(num_samples),
        f"{split_name}_groups": split_groups,
        "active_class_names": class_names,
        "fss_kernels": [int(k) for k in fss_kernels],
        "fss_kernel_weights": [float(w) for w in fss_kernel_weights],
        **_serialize_eval_stats(split_stats, class_names),
    }
    out_path = output_dir / f"{split_name}_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def _resolve_keep_channels(
    all_channel_names: list[str],
    drop_channels: Sequence[str],
) -> tuple[list[int], list[str]]:
    if not drop_channels:
        return list(range(len(all_channel_names))), list(all_channel_names)
    unknown = sorted(set(drop_channels) - set(all_channel_names))
    if unknown:
        raise ValueError(f"Unknown channel(s) {unknown}. Valid channels: {all_channel_names}")
    drop_set = set(drop_channels)
    keep_idx = [i for i, name in enumerate(all_channel_names) if name not in drop_set]
    if not keep_idx:
        raise ValueError("Cannot drop all input channels.")
    keep_names = [all_channel_names[i] for i in keep_idx]
    return keep_idx, keep_names


def _build_cross_group_donor_map(
    eval_indices: np.ndarray,
    group_ids: np.ndarray,
    seed: int,
) -> dict[int, int]:
    """Pair each sample with an unrelated donor sample (preferring another forecast group_id)."""
    rng = np.random.default_rng(seed)
    eval_indices = np.asarray(eval_indices, dtype=np.int64)
    if len(eval_indices) < 2:
        return {int(eval_indices[0]): int(eval_indices[0])} if len(eval_indices) == 1 else {}

    eval_groups = group_ids[eval_indices]
    unique_groups = np.unique(eval_groups)
    if len(unique_groups) == 1:
        donors = np.roll(rng.permutation(eval_indices), 1)
        return {int(s): int(d) for s, d in zip(eval_indices, donors)}

    buckets = [rng.permutation(eval_indices[eval_groups == g]) for g in unique_groups]
    max_len = max(len(b) for b in buckets)
    ordered = np.concatenate(buckets)
    donors = np.roll(ordered, max_len)

    same_mask = group_ids[ordered] == group_ids[donors]
    if np.any(same_mask):
        ordered_groups = group_ids[ordered]
        for pos in np.where(same_mask)[0]:
            other_pool = eval_indices[eval_groups != ordered_groups[pos]]
            donors[pos] = int(rng.choice(other_pool))

    return {int(s): int(d) for s, d in zip(ordered, donors)}


def _build_pfi_targets(
    all_channel_names: list[str],
    keep_channel_indices: list[int],
) -> list[tuple[str, list[int]]]:
    active_by_name = {all_channel_names[idx]: idx for idx in keep_channel_indices}
    targets: list[tuple[str, list[int]]] = [
        (name, [idx]) for name, idx in active_by_name.items()
    ]
    physical_groups = [
        ("group:radar", ("REFL_1KM", "REFD_MAX")),
        ("group:thermo", ("THETA_RHO", "TD")),
        ("group:wind_uv", ("U_100M", "V_100M")),
    ]
    for group_label, members in physical_groups:
        present = [active_by_name[m] for m in members if m in active_by_name]
        if len(present) >= 2:
            targets.append((group_label, present))
    return targets


def _record_pfi_stats(
    row: dict[str, str | int | float],
    key: str,
    values: Sequence[float] | np.ndarray,
    ddof: int,
    include_quartiles: bool,
) -> tuple[float, float]:
    """Record mean, std, and optional q25/median/q75 for a 1D sequence of PFI repeat values."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=ddof))
    row[key] = mean_val
    row[f"{key}_std"] = std_val
    if include_quartiles:
        q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        row[f"{key}_q25"] = float(q25)
        row[f"{key}_median"] = float(med)
        row[f"{key}_q75"] = float(q75)
    return mean_val, std_val


def _record_pfi_class_stats(
    row: dict[str, str | int | float],
    key_prefix: str,
    class_names: Sequence[str],
    values: Sequence[np.ndarray],
    ddof: int,
    include_quartiles: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Record per-class mean, std, and optional q25/median/q75 across PFI repeats."""
    stacked = np.stack(values, axis=0).astype(np.float64, copy=False)
    means = np.mean(stacked, axis=0)
    stds = np.std(stacked, axis=0, ddof=ddof)
    quartiles = np.percentile(stacked, [25.0, 50.0, 75.0], axis=0) if include_quartiles else None
    for idx, cname in enumerate(class_names):
        key = f"{key_prefix}_{cname}"
        row[key] = float(means[idx])
        row[f"{key}_std"] = float(stds[idx])
        if quartiles is not None:
            row[f"{key}_q25"] = float(quartiles[0, idx])
            row[f"{key}_median"] = float(quartiles[1, idx])
            row[f"{key}_q75"] = float(quartiles[2, idx])
    return means, stds


def run_permutation_feature_importance(
    model: nn.Module,
    criterion: nn.Module,
    cfg: Config,
    eval_indices: np.ndarray,
    split_name: str,
    group_ids: np.ndarray,
    all_channel_names: list[str],
    keep_channel_indices: list[int],
    class_names: list[str],
    device: torch.device,
    label_lut: np.ndarray | None = None,
    ignore_class_lut: np.ndarray | None = None,
    fss_weights: Sequence[float] | None = None,
) -> Path:
    """Evaluate drop in IoU/Dice/FSS when permuting each channel or physical channel group."""
    pin = device.type == "cuda"
    eval_scales = cfg.eval_fss_scales
    norm_weights = (
        _normalize_fss_kernel_weights(eval_scales, fss_weights if fss_weights is not None else cfg.fss_kernel_weights)
        if eval_scales
        else ()
    )
    base_ds = MemmapBoundaryDataset(
        cfg.data_dir,
        eval_indices,
        append_valid_channel=cfg.append_valid_channel,
        keep_channel_indices=keep_channel_indices,
        label_lut=label_lut,
        ignore_class_lut=ignore_class_lut,
    )
    base_loader = DataLoader(
        base_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=False,
    )
    print(f"\n[PFI] Running unpermuted baseline on '{split_name}' split ({len(eval_indices)} samples)...", flush=True)
    baseline = evaluate(
        model,
        base_loader,
        criterion,
        device,
        cfg.num_classes,
        cfg.use_amp,
        fss_scales=eval_scales,
        fss_weights=norm_weights,
        split_label=f"PFI-{split_name}",
        log_every=cfg.log_every,
        channels_last=cfg.channels_last,
    )
    print(
        f"[PFI] Baseline | loss={baseline['loss']:.4f} | CE={baseline['ce_loss']:.4f} | "
        f"{_format_eval_summary(baseline, class_names)}",
        flush=True,
    )

    pfi_targets = _build_pfi_targets(all_channel_names, keep_channel_indices)
    fg_classes = class_names[1:]
    include_quartiles = cfg.pfi_repeats >= MIN_PFI_REPEATS_FOR_QUARTILES
    if include_quartiles:
        print(
            f"[PFI] pfi_repeats={cfg.pfi_repeats} >= {MIN_PFI_REPEATS_FOR_QUARTILES}: "
            "writing q25, median, and q75 alongside std.",
            flush=True,
        )
    else:
        print(
            f"[PFI] pfi_repeats={cfg.pfi_repeats} < {MIN_PFI_REPEATS_FOR_QUARTILES}: "
            "omitting q25, median, and q75 (std still written).",
            flush=True,
        )
    results: list[dict] = []

    for label, raw_idxs in pfi_targets:
        ch_names_str = "+".join(all_channel_names[i] for i in raw_idxs)
        rep_drops_iou: list[float] = []
        rep_drops_dice: list[float] = []
        rep_loss_inc: list[float] = []
        rep_ce_inc: list[float] = []
        rep_class_iou_drops: list[np.ndarray] = []
        rep_mean_fss_drops: list[float] = []
        rep_mean_fss_cls_drops: list[np.ndarray] = []
        rep_fss_drops: list[dict[int, float]] = []
        rep_fss_cls_drops: list[dict[int, np.ndarray]] = []

        for rep in range(cfg.pfi_repeats):
            donor_map = _build_cross_group_donor_map(eval_indices, group_ids, seed=cfg.seed + 1000 + rep)
            perm_ds = MemmapBoundaryDataset(
                cfg.data_dir,
                eval_indices,
                append_valid_channel=cfg.append_valid_channel,
                keep_channel_indices=keep_channel_indices,
                perm_raw_channels=raw_idxs,
                perm_donor_map=donor_map,
                label_lut=label_lut,
                ignore_class_lut=ignore_class_lut,
            )
            perm_loader = DataLoader(
                perm_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=pin,
                persistent_workers=False,
            )
            perm_stats = evaluate(
                model,
                perm_loader,
                criterion,
                device,
                cfg.num_classes,
                cfg.use_amp,
                fss_scales=eval_scales,
                fss_weights=norm_weights,
                split_label=f"PFI-{label}",
                log_every=0,
                channels_last=cfg.channels_last,
            )
            rep_drops_iou.append(float(baseline["mean_fg_iou"] - perm_stats["mean_fg_iou"]))
            rep_drops_dice.append(float(baseline["mean_fg_dice"] - perm_stats["mean_fg_dice"]))
            rep_loss_inc.append(float(perm_stats["loss"] - baseline["loss"]))
            rep_ce_inc.append(float(perm_stats["ce_loss"] - baseline["ce_loss"]))
            rep_class_iou_drops.append(baseline["iou_per_class"][1:] - perm_stats["iou_per_class"][1:])
            if eval_scales:
                rep_mean_fss_drops.append(float(baseline["mean_fg_fss"] - perm_stats["mean_fg_fss"]))
                rep_mean_fss_cls_drops.append(
                    baseline["fg_fss_weighted_per_class"] - perm_stats["fg_fss_weighted_per_class"]
                )
            rep_fss_drops.append(
                {k: float(baseline["fg_fss_by_scale"][k] - perm_stats["fg_fss_by_scale"][k]) for k in eval_scales}
            )
            rep_fss_cls_drops.append(
                {
                    k: baseline["fg_fss_per_class_by_scale"][k] - perm_stats["fg_fss_per_class_by_scale"][k]
                    for k in eval_scales
                }
            )

        ddof = 1 if len(rep_drops_iou) > 1 else 0
        row: dict[str, str | int | float] = {
            "feature": label,
            "channels": ch_names_str,
            "baseline_fg_iou": float(baseline["mean_fg_iou"]),
            "permuted_fg_iou": float(baseline["mean_fg_iou"] - np.mean(rep_drops_iou)),
        }
        mean_drop_iou, std_drop_iou = _record_pfi_stats(row, "drop_fg_iou", rep_drops_iou, ddof, include_quartiles)
        mean_drop_dice, std_drop_dice = _record_pfi_stats(row, "drop_fg_dice", rep_drops_dice, ddof, include_quartiles)
        mean_loss_inc, std_loss_inc = _record_pfi_stats(row, "loss_increase", rep_loss_inc, ddof, include_quartiles)
        mean_ce_inc, std_ce_inc = _record_pfi_stats(row, "ce_increase", rep_ce_inc, ddof, include_quartiles)
        mean_class_drops, std_class_drops = _record_pfi_class_stats(
            row, "drop_iou", fg_classes, rep_class_iou_drops, ddof, include_quartiles
        )
        if eval_scales:
            _record_pfi_stats(row, "drop_mean_fss", rep_mean_fss_drops, ddof, include_quartiles)
            _record_pfi_class_stats(
                row, "drop_mean_fss", fg_classes, rep_mean_fss_cls_drops, ddof, include_quartiles
            )
        for k in eval_scales:
            _record_pfi_stats(row, f"drop_fss_{k}", [d[k] for d in rep_fss_drops], ddof, include_quartiles)
            _record_pfi_class_stats(
                row, f"drop_fss_{k}", fg_classes, [d[k] for d in rep_fss_cls_drops], ddof, include_quartiles
            )
        results.append(row)

        cls_str = " ".join(
            f"d{cname}={float(cdrop):+.4f}+/-{float(cstd):.4f}"
            for cname, cdrop, cstd in zip(fg_classes, mean_class_drops, std_class_drops)
        )
        fss_parts = [f"dMeanFSS={row['drop_mean_fss']:+.4f}+/-{row['drop_mean_fss_std']:.4f}"] if eval_scales else []
        fss_parts.extend(
            f"dFSS@{k}={row[f'drop_fss_{k}']:+.4f}+/-{row[f'drop_fss_{k}_std']:.4f}"
            for k in eval_scales
        )
        fss_part = f" | {' '.join(fss_parts)}" if fss_parts else ""
        iqr_str = (
            f" [q25={row['drop_fg_iou_q25']:+.4f}, med={row['drop_fg_iou_median']:+.4f}, "
            f"q75={row['drop_fg_iou_q75']:+.4f}]"
            if include_quartiles
            else ""
        )
        print(
            f"[PFI] {label:<14} | drop_fg_IoU={mean_drop_iou:+.4f}+/-{std_drop_iou:.4f}{iqr_str} | "
            f"dDice={mean_drop_dice:+.4f}+/-{std_drop_dice:.4f} | "
            f"dLoss={mean_loss_inc:+.4f}+/-{std_loss_inc:.4f} | "
            f"dCE={mean_ce_inc:+.4f}+/-{std_ce_inc:.4f}\n"
            f"      IoU({cls_str}){fss_part}",
            flush=True,
        )

    results.sort(key=lambda r: float(r["drop_fg_iou"]), reverse=True)
    out_csv = cfg.output_dir / f"feature_importance_{split_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    out_json = cfg.output_dir / f"feature_importance_{split_name}.json"
    out_json.write_text(
        json.dumps(
            {
                "split": split_name,
                "num_samples": int(len(eval_indices)),
                "pfi_repeats": int(cfg.pfi_repeats),
                "quartiles_included": bool(include_quartiles),
                "min_repeats_for_quartiles": int(MIN_PFI_REPEATS_FOR_QUARTILES),
                "active_class_names": class_names,
                "fss_kernels": [int(k) for k in eval_scales],
                "fss_kernel_weights": [float(w) for w in norm_weights],
                "baseline": _serialize_eval_stats(baseline, class_names),
                "rankings": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[PFI] Saved feature importance results to {out_csv} and {out_json}", flush=True)
    return out_csv


def _run_split_evaluation(
    model: nn.Module,
    criterion: nn.Module,
    cfg: Config,
    ckpt_path: Path,
    ckpt_epoch: int | str,
    split_name: str,
    indices: np.ndarray,
    split_groups: list[str],
    meta: np.lib.npyio.NpzFile,
    all_channel_names: list[str],
    keep_channel_indices: list[int],
    class_names: list[str],
    device: torch.device,
    save_probs: bool = False,
    label_lut: np.ndarray | None = None,
    ignore_class_lut: np.ndarray | None = None,
    fss_weights: Sequence[float] | None = None,
) -> None:
    eval_scales = cfg.eval_fss_scales
    norm_weights = (
        _normalize_fss_kernel_weights(eval_scales, fss_weights if fss_weights is not None else cfg.fss_kernel_weights)
        if eval_scales
        else ()
    )
    print(
        f"Exporting {split_name} split ({len(indices)} tiles, save_probs={save_probs}) "
        f"from checkpoint epoch {ckpt_epoch}...",
        flush=True,
    )
    split_ds = MemmapBoundaryDataset(
        cfg.data_dir,
        indices,
        append_valid_channel=cfg.append_valid_channel,
        keep_channel_indices=keep_channel_indices,
        label_lut=label_lut,
        ignore_class_lut=ignore_class_lut,
    )
    split_loader = DataLoader(
        split_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )
    writer = _SplitArrayWriter(
        cfg.output_dir,
        num_samples=len(indices),
        num_classes=cfg.num_classes,
        split_name=split_name,
        save_probs=save_probs,
    )
    split_label = {"train": "Train", "val": "Val", "test": "Test"}.get(split_name, split_name.capitalize())
    completed = False
    try:
        split_stats = evaluate(
            model,
            split_loader,
            criterion,
            device,
            cfg.num_classes,
            cfg.use_amp,
            fss_scales=eval_scales,
            fss_weights=norm_weights,
            split_label=split_label,
            log_every=cfg.log_every,
            channels_last=cfg.channels_last,
            array_writer=writer,
        )
        completed = True
    finally:
        saved_paths = writer.close(check_complete=completed)

    meta_path = _save_split_metadata(
        cfg.output_dir,
        meta,
        indices,
        all_channel_names,
        keep_channel_indices,
        class_names,
        cfg.append_valid_channel,
        ckpt_path,
        ckpt_epoch,
        save_probs,
        split_name=split_name,
    )
    saved_paths.append(meta_path)

    metrics_path = _save_split_metrics(
        cfg.output_dir,
        ckpt_path,
        int(ckpt_epoch) if isinstance(ckpt_epoch, (int, np.integer)) else 0,
        split_groups,
        len(indices),
        split_stats,
        class_names,
        fss_kernels=eval_scales,
        fss_kernel_weights=norm_weights,
        split_name=split_name,
    )
    heading = "Held-out TEST" if split_name == "test" else f"Best-checkpoint {split_name.upper()}"
    print(
        f"{heading} (epoch {ckpt_epoch}) | "
        f"loss={split_stats['loss']:.4f} | CE={split_stats['ce_loss']:.4f} | "
        f"{_format_eval_summary(split_stats, class_names)}",
        flush=True,
    )
    print(f"Saved {split_name} metrics to {metrics_path}", flush=True)
    print(f"Saved {split_name} arrays:", ", ".join(str(p) for p in saved_paths), flush=True)


def _run_requested_split_evaluations(
    model: nn.Module,
    criterion: nn.Module,
    cfg: Config,
    ckpt_path: Path,
    ckpt_epoch: int | str,
    split_indices: dict[str, np.ndarray],
    split_names: dict[str, list[str]],
    meta: np.lib.npyio.NpzFile,
    all_channel_names: list[str],
    keep_channel_indices: list[int],
    class_names: list[str],
    device: torch.device,
    label_lut: np.ndarray | None = None,
    ignore_class_lut: np.ndarray | None = None,
    fss_weights: Sequence[float] | None = None,
) -> None:
    requests = (
        ("train", cfg.eval_train),
        ("val", cfg.eval_val),
        ("test", cfg.eval_test),
    )
    for split_name, enabled in requests:
        if not enabled:
            continue
        indices = split_indices[split_name]
        if len(indices) == 0:
            print(f"[Warn] Skipping --eval-{split_name}: split has 0 samples.", flush=True)
            continue
        _run_split_evaluation(
            model,
            criterion,
            cfg,
            ckpt_path,
            ckpt_epoch,
            split_name,
            indices,
            split_names[f"{split_name}_groups"],
            meta,
            all_channel_names,
            keep_channel_indices,
            class_names,
            device,
            save_probs=cfg.save_probs,
            label_lut=label_lut,
            ignore_class_lut=ignore_class_lut,
            fss_weights=fss_weights,
        )


def _sync_cfg_from_checkpoint(cfg: Config, ckpt: dict) -> None:
    ckpt_cfg = ckpt.get("config", {})
    if not ckpt_cfg:
        return
    ckpt_variant = ckpt_cfg.get("arch_variant")
    if ckpt_variant != ARCH_VARIANT:
        raise ValueError(
            f"Checkpoint uses arch_variant={ckpt_variant!r}, expected {ARCH_VARIANT!r}. "
            "Use train_unet3plus.py for legacy ScaleBranch checkpoints."
        )
    cfg.val_fraction = float(ckpt_cfg.get("val_fraction", cfg.val_fraction))
    cfg.test_fraction = float(ckpt_cfg.get("test_fraction", cfg.test_fraction))
    cfg.seed = int(ckpt_cfg.get("seed", cfg.seed))
    cfg.append_valid_channel = bool(ckpt_cfg.get("append_valid_channel", cfg.append_valid_channel))
    cfg.drop_channels = tuple(ckpt_cfg.get("drop_channels", cfg.drop_channels))
    cfg.drop_classes = tuple(ckpt_cfg.get("drop_classes", cfg.drop_classes))
    cfg.drop_class_mode = str(ckpt_cfg.get("drop_class_mode", cfg.drop_class_mode))
    cfg.base_channels = int(ckpt_cfg.get("base_channels", cfg.base_channels))
    cfg.cat_channels = int(ckpt_cfg.get("cat_channels", cfg.cat_channels))
    cfg.activation = str(ckpt_cfg.get("activation", "relu"))
    cfg.leaky_slope = float(ckpt_cfg.get("leaky_slope", cfg.leaky_slope))
    cfg.dropout = float(ckpt_cfg.get("dropout", cfg.dropout))
    cfg.deep_supervision = bool(ckpt_cfg.get("deep_supervision", cfg.deep_supervision))
    cfg.loss_type = str(ckpt_cfg.get("loss_type", cfg.loss_type))
    cfg.alpha = float(ckpt_cfg.get("alpha", cfg.alpha))
    if "fss_kernels" in ckpt_cfg:
        cfg.fss_kernels = tuple(int(k) for k in ckpt_cfg["fss_kernels"])
    cfg.eval_fss_scales = cfg.fss_kernels
    raw_kw = ckpt_cfg.get("fss_kernel_weights")
    cfg.fss_kernel_weights = tuple(float(w) for w in raw_kw) if raw_kw is not None else None
    cfg.fss_empty_ref_frac = float(ckpt_cfg.get("fss_empty_ref_frac", 0.0))


def _build_optimizer(model: nn.Module, cfg: Config, device: torch.device) -> tuple[torch.optim.Optimizer, bool]:
    if device.type == "cuda":
        try:
            opt = torch.optim.AdamW(
                model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True
            )
            return opt, True
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay), False


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    required = ["X.npy", "y.npy", "valid_mask.npy", "metadata.npz"]
    missing = [name for name in required if not (cfg.data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {cfg.data_dir}. Pass --data-dir pointing to unet_master_dataset_npy."
        )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and cfg.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = np.load(cfg.data_dir / "metadata.npz", allow_pickle=False)
    group_ids = meta["group_id"]
    all_class_names = meta["class_names"].tolist()
    all_channel_names = meta["channel_names"].tolist()

    standalone_ckpt = None
    resume_ckpt = None
    if cfg.checkpoint is not None:
        standalone_ckpt = torch.load(cfg.checkpoint, map_location=device, weights_only=True)
        _sync_cfg_from_checkpoint(cfg, standalone_ckpt)
    elif cfg.resume is not None:
        resume_ckpt = torch.load(cfg.resume, map_location=device, weights_only=True)
        _sync_cfg_from_checkpoint(cfg, resume_ckpt)

    keep_channel_indices, active_channel_names = _resolve_keep_channels(all_channel_names, cfg.drop_channels)
    _, active_class_names, label_lut, ignore_class_lut, active_ce_weights = _resolve_keep_classes(
        all_class_names,
        cfg.drop_classes,
        drop_class_mode=cfg.drop_class_mode,
        base_ce_weights=DEFAULT_CE_CLASS_WEIGHTS,
    )
    cfg.num_classes = len(active_class_names)
    cfg.eval_fss_scales = cfg.fss_kernels
    in_ch = len(keep_channel_indices) + (1 if cfg.append_valid_channel else 0)
    norm_fss_weights = _normalize_fss_kernel_weights(cfg.fss_kernels, cfg.fss_kernel_weights)

    train_idx, val_idx, test_idx, split_names = make_group_splits(
        group_ids, val_fraction=cfg.val_fraction, test_fraction=cfg.test_fraction, seed=cfg.seed
    )

    use_channels_last = cfg.channels_last and device.type == "cuda"
    model = UNet3Plus(
        in_channels=in_ch,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        cat_channels=cfg.cat_channels,
        activation=cfg.activation,
        leaky_slope=cfg.leaky_slope,
        dropout=cfg.dropout,
        use_checkpoint=cfg.use_checkpoint,
        deep_supervision=cfg.deep_supervision,
    )
    if use_channels_last:
        model = model.to(device=device, memory_format=torch.channels_last)
    else:
        model = model.to(device)

    optimizer, using_fused_adamw = _build_optimizer(model, cfg, device)
    act_str = f"{cfg.activation}({cfg.leaky_slope})" if cfg.activation == "leaky_relu" else cfg.activation
    kw_str = ",".join(f"{k}:{w:.3f}" for k, w in zip(cfg.fss_kernels, norm_fss_weights))
    loss_str = f"hybrid(alpha={cfg.alpha})" if cfg.loss_type == "hybrid" else cfg.loss_type
    if cfg.loss_type in ("hybrid", "fss"):
        loss_extras: list[str] = []
        if cfg.fss_kernel_weights is not None:
            loss_extras.append(f"kw={kw_str}")
        if cfg.fss_empty_ref_frac > 0.0:
            loss_extras.append(f"empty_ref={cfg.fss_empty_ref_frac:g}")
        if loss_extras:
            loss_str += f"[{'; '.join(loss_extras)}]"
    es_str = (
        f"patience={cfg.early_stopping_patience}(min_delta={cfg.early_stopping_min_delta})"
        if cfg.early_stopping_patience > 0
        else "off"
    )
    drop_cls_str = (
        f" | dropped_classes={list(cfg.drop_classes)} (mode={cfg.drop_class_mode})"
        if cfg.drop_classes
        else ""
    )
    print(
        f"Using device: {device} | arch={ARCH_VARIANT} | act={act_str} | dropout={cfg.dropout} | loss={loss_str} | "
        f"train_eval={cfg.train_eval_mode} | monitor={cfg.monitor_metric} | early_stop={es_str} | "
        f"channels_last={use_channels_last} | cudnn_benchmark={device.type == 'cuda' and cfg.cudnn_benchmark} | "
        f"fused_adamw={using_fused_adamw} | in_ch={in_ch} {active_channel_names}"
        + (" + valid_mask" if cfg.append_valid_channel else ""),
        flush=True,
    )
    print(
        f"Classes ({cfg.num_classes}): {active_class_names} | ce_weights={active_ce_weights} | "
        f"fss_scales_weights=[{kw_str}]{drop_cls_str}",
        flush=True,
    )
    print(f"Samples -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}", flush=True)
    print(f"Val groups: {split_names['val_groups']}", flush=True)

    if not cfg.skip_split_diagnostics:
        compute_split_class_diagnostics(
            cfg.data_dir,
            {"train": train_idx, "val": val_idx, "test": test_idx},
            split_names,
            active_class_names,
            cfg.output_dir,
            label_lut=label_lut,
            ignore_class_lut=ignore_class_lut,
        )

    criterion: nn.Module = MaskedBoundaryLoss(
        mode=cfg.loss_type,
        alpha=cfg.alpha,
        num_classes=cfg.num_classes,
        kernel_sizes=cfg.fss_kernels,
        kernel_weights=norm_fss_weights,
        ce_class_weights=active_ce_weights,
        empty_ref_frac=cfg.fss_empty_ref_frac,
    ).to(device)

    if standalone_ckpt is not None:
        if "split_names" in standalone_ckpt and standalone_ckpt["split_names"] != split_names:
            raise ValueError("Group splits in checkpoint do not match reconstructed splits.")
        model.load_state_dict(standalone_ckpt["model_state_dict"])
        print(f"Loaded checkpoint {cfg.checkpoint} (epoch {standalone_ckpt.get('epoch', '?')})", flush=True)

        any_split_eval = cfg.eval_train or cfg.eval_val or cfg.eval_test
        if any_split_eval:
            _run_requested_split_evaluations(
                model,
                criterion,
                cfg,
                cfg.checkpoint,
                standalone_ckpt.get("epoch", 0),
                {"train": train_idx, "val": val_idx, "test": test_idx},
                split_names,
                meta,
                all_channel_names,
                keep_channel_indices,
                active_class_names,
                device,
                label_lut=label_lut,
                ignore_class_lut=ignore_class_lut,
                fss_weights=norm_fss_weights,
            )

        if cfg.feature_importance or not any_split_eval:
            eval_split = "test" if (cfg.eval_test and len(test_idx) > 0) else "val"
            eval_indices = test_idx if eval_split == "test" else val_idx
            run_permutation_feature_importance(
                model,
                criterion,
                cfg,
                eval_indices,
                eval_split,
                group_ids,
                all_channel_names,
                keep_channel_indices,
                active_class_names,
                device,
                label_lut=label_lut,
                ignore_class_lut=ignore_class_lut,
                fss_weights=norm_fss_weights,
            )
        return

    train_ds = MemmapBoundaryDataset(
        cfg.data_dir,
        train_idx,
        append_valid_channel=cfg.append_valid_channel,
        keep_channel_indices=keep_channel_indices,
        label_lut=label_lut,
        ignore_class_lut=ignore_class_lut,
    )
    val_ds = MemmapBoundaryDataset(
        cfg.data_dir,
        val_idx,
        append_valid_channel=cfg.append_valid_channel,
        keep_channel_indices=keep_channel_indices,
        label_lut=label_lut,
        ignore_class_lut=ignore_class_lut,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )
    train_eval_loader = (
        DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
        )
        if cfg.train_eval_mode == "post_epoch"
        else None
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )

    if cfg.steps_per_epoch > 0:
        micro_per_epoch = cfg.steps_per_epoch * cfg.accum_steps
        samples_per_epoch = micro_per_epoch * cfg.batch_size
        print(
            f"Sub-epoch schedule -> {cfg.steps_per_epoch} opt steps/epoch "
            f"({micro_per_epoch} micro-batches, ~{samples_per_epoch} tiles/epoch; "
            f"full train split = {len(train_loader)} micro-batches) | "
            f"val: {len(val_loader)} batches (log_every={cfg.log_every})",
            flush=True,
        )
    else:
        opt_steps = math.ceil(len(train_loader) / cfg.accum_steps)
        print(
            f"Batches/epoch -> train: {len(train_loader)} ({opt_steps} opt steps) | "
            f"val: {len(val_loader)} (log_every={cfg.log_every})",
            flush=True,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.use_amp and device.type == "cuda")

    best_ckpt_path = cfg.output_dir / "best_unet3plus.pt"
    last_ckpt_path = cfg.output_dir / "last_unet3plus.pt"
    history_json_path = cfg.output_dir / "metrics_history.json"

    start_epoch = 1
    best_fg_iou = -1.0
    best_monitor_val = math.inf if cfg.monitor_metric in LOWER_IS_BETTER_METRICS else -math.inf
    epochs_no_improve = 0
    initial_batches_seen = 0
    history: list[dict[str, int | float]] = []

    if resume_ckpt is not None:
        if "split_names" in resume_ckpt and resume_ckpt["split_names"] != split_names:
            raise ValueError(
                "Group splits in resume checkpoint do not match current --seed; aborting to avoid data leakage."
            )
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        best_fg_iou = float(resume_ckpt.get("best_fg_iou", resume_ckpt.get("val_fg_iou", -1.0)))
        if resume_ckpt.get("monitor_metric") == cfg.monitor_metric and "best_monitor_val" in resume_ckpt:
            best_monitor_val = float(resume_ckpt["best_monitor_val"])
            epochs_no_improve = int(resume_ckpt.get("epochs_no_improve", 0))
        elif cfg.monitor_metric == "val_fg_iou" and best_fg_iou >= 0.0:
            best_monitor_val = best_fg_iou
        initial_batches_seen = int(resume_ckpt.get("batches_seen", int(resume_ckpt["epoch"]) * len(train_loader)))
        start_epoch = int(resume_ckpt["epoch"]) + 1
        if history_json_path.is_file():
            history = [row for row in json.loads(history_json_path.read_text(encoding="utf-8")) if row["epoch"] < start_epoch]
        print(
            f"Resumed from {cfg.resume} (epoch {start_epoch - 1}, best_fg_iou={best_fg_iou:.4f}, "
            f"best_{cfg.monitor_metric}={best_monitor_val:.4f}, no_improve={epochs_no_improve})",
            flush=True,
        )

    batch_cycler = (
        _CyclingDataLoader(train_loader, initial_batches_yielded=initial_batches_seen)
        if cfg.steps_per_epoch > 0
        else None
    )

    serialized_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()}
    serialized_cfg["arch_variant"] = ARCH_VARIANT
    serialized_cfg["active_class_names"] = active_class_names
    serialized_cfg["ce_class_weights"] = list(active_ce_weights)
    serialized_cfg["fss_kernel_weights"] = list(norm_fss_weights)

    for epoch in range(start_epoch, cfg.epochs + 1):
        epoch_t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_opt_loss, train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            device,
            num_classes=cfg.num_classes,
            accum_steps=cfg.accum_steps,
            grad_clip_norm=cfg.grad_clip_norm,
            use_amp=cfg.use_amp,
            fss_scales=cfg.eval_fss_scales,
            fss_weights=norm_fss_weights,
            collect_metrics=(cfg.train_eval_mode == "online"),
            steps_per_epoch=cfg.steps_per_epoch,
            batch_cycler=batch_cycler,
            epoch=epoch,
            total_epochs=cfg.epochs,
            log_every=cfg.log_every,
            channels_last=cfg.channels_last,
        )
        if train_stats is None:
            assert train_eval_loader is not None
            train_stats = evaluate(
                model,
                train_eval_loader,
                criterion,
                device,
                cfg.num_classes,
                cfg.use_amp,
                fss_scales=cfg.eval_fss_scales,
                fss_weights=norm_fss_weights,
                split_label="TrainEval",
                log_every=cfg.log_every,
                channels_last=cfg.channels_last,
            )

        val_stats = evaluate(
            model,
            val_loader,
            criterion,
            device,
            cfg.num_classes,
            cfg.use_amp,
            fss_scales=cfg.eval_fss_scales,
            fss_weights=norm_fss_weights,
            split_label="Val",
            log_every=cfg.log_every,
            channels_last=cfg.channels_last,
        )
        scheduler.step()
        epoch_elapsed = time.perf_counter() - epoch_t0

        data_passes = batch_cycler.data_passes if batch_cycler is not None else float(epoch)
        batches_seen = batch_cycler.batches_yielded if batch_cycler is not None else epoch * len(train_loader)
        pass_str = f" | passes={data_passes:.2f}" if cfg.steps_per_epoch > 0 else ""
        opt_loss_note = f" (opt_loss={train_opt_loss:.4f})" if cfg.train_eval_mode == "post_epoch" else ""

        print(
            f"Epoch {epoch:03d}/{cfg.epochs} ({_format_duration(epoch_elapsed)}{pass_str}) | lr={current_lr:.2e}\n"
            f"  [Train/{cfg.train_eval_mode}] loss={train_stats['loss']:.4f}{opt_loss_note} | "
            f"CE={train_stats['ce_loss']:.4f} | {_format_eval_summary(train_stats, active_class_names, indent='    ')}\n"
            f"  [Val]          loss={val_stats['loss']:.4f} | "
            f"CE={val_stats['ce_loss']:.4f} | {_format_eval_summary(val_stats, active_class_names, indent='    ')}",
            flush=True,
        )

        history.append(
            _stats_to_flat_row(
                epoch,
                data_passes,
                current_lr,
                train_opt_loss,
                train_stats,
                val_stats,
                active_class_names,
                train_eval_mode=cfg.train_eval_mode,
            )
        )
        _write_metrics_history(cfg.output_dir, history)

        if float(val_stats["mean_fg_iou"]) > best_fg_iou:
            best_fg_iou = float(val_stats["mean_fg_iou"])

        # Coupled checkpoint saving & early-stopping check
        monitor_val = _extract_monitor_value(val_stats, cfg.monitor_metric)
        is_best = _is_metric_improved(
            monitor_val,
            best_monitor_val,
            cfg.monitor_metric,
            min_delta=cfg.early_stopping_min_delta,
        )
        if is_best:
            best_monitor_val = monitor_val
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        ckpt_payload = {
            "epoch": epoch,
            "data_passes": data_passes,
            "batches_seen": batches_seen,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_fg_iou": best_fg_iou,
            "monitor_metric": cfg.monitor_metric,
            "best_monitor_val": best_monitor_val,
            "epochs_no_improve": epochs_no_improve,
            "val_fg_iou": float(val_stats["mean_fg_iou"]),
            "train_fg_iou": float(train_stats["mean_fg_iou"]),
            "split_names": split_names,
            "config": serialized_cfg,
        }
        _save_checkpoint(last_ckpt_path, ckpt_payload)
        if is_best:
            _save_checkpoint(best_ckpt_path, ckpt_payload)
            print(
                f"  -> Saved new best checkpoint ({best_ckpt_path}, "
                f"{cfg.monitor_metric}={best_monitor_val:.4f}, fg_IoU={val_stats['mean_fg_iou']:.4f})",
                flush=True,
            )
        elif cfg.early_stopping_patience > 0:
            print(
                f"  -> No improvement in {cfg.monitor_metric} "
                f"({epochs_no_improve}/{cfg.early_stopping_patience}, best={best_monitor_val:.4f})",
                flush=True,
            )

        if cfg.early_stopping_patience > 0 and epochs_no_improve >= cfg.early_stopping_patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no improvement in {cfg.monitor_metric} for {cfg.early_stopping_patience} epochs; "
                f"best={best_monitor_val:.4f}).",
                flush=True,
            )
            break

    any_split_eval = cfg.eval_train or cfg.eval_val or cfg.eval_test
    if (any_split_eval or cfg.feature_importance) and best_ckpt_path.is_file():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if any_split_eval:
            _run_requested_split_evaluations(
                model,
                criterion,
                cfg,
                best_ckpt_path,
                ckpt["epoch"],
                {"train": train_idx, "val": val_idx, "test": test_idx},
                split_names,
                meta,
                all_channel_names,
                keep_channel_indices,
                active_class_names,
                device,
                label_lut=label_lut,
                ignore_class_lut=ignore_class_lut,
                fss_weights=norm_fss_weights,
            )
        if cfg.feature_importance:
            eval_split = "test" if (cfg.eval_test and len(test_idx) > 0) else "val"
            eval_indices = test_idx if eval_split == "test" else val_idx
            run_permutation_feature_importance(
                model,
                criterion,
                cfg,
                eval_indices,
                eval_split,
                group_ids,
                all_channel_names,
                keep_channel_indices,
                active_class_names,
                device,
                label_lut=label_lut,
                ignore_class_lut=ignore_class_lut,
                fss_weights=norm_fss_weights,
            )


if __name__ == "__main__":
    main()
