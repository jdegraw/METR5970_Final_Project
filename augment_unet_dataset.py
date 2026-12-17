#!/usr/bin/env python3
"""
Augments labeled 800x800 WRF/CM1 buffer NetCDF files in /unsa1/jdegraw/Forecast_Results/ml_data
and compiles all samples into a single UNet-ready master dataset (HDF5, NetCDF4, or
memmap-ready .npy directory) without altering or deleting any original files or symlinks.

For each labeled source timestep:
  - Rotates and shifts on the full 800x800 buffer and crops to 640x640 (preserving the ~10 km
    SW storm displacement in the unshifted sample)
  - Generates 5 cardinal jitters shifting the storm center by 11 km:
      (0, 0) original, +11 km N, -11 km S, +11 km E, -11 km W
  - Applies 2 rotations around the storm center:
      +15 and -30 degrees (5 jitters x 2 rotations = 10 copies/timestep)
  - Rotates horizontal wind vectors (U_100M, V_100M) consistently with the grid rotation
  - Uses bilinear resampling (edge-clamped) for continuous fields and nearest-neighbor
    resampling (zero-padded outside bounds) for categorical BOUNDARY_MASK labels

Recommended conda environment on this host:
  conda activate metenv

Example usage:
  # Preview detected files, label counts, and output tensor shape:
  python augment_unet_dataset.py --dry-run

  # Build master HDF5 file (/unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset.h5):
  python augment_unet_dataset.py

  # Build memmap-ready .npy directory (float32, or compact z-scored float16 for a 6 GB laptop):
  python augment_unet_dataset.py --format npy
  python augment_unet_dataset.py --format npy --dtype float16

  # Convert an existing unet_master_dataset.nc directly to float16 z-scored .npy memmap:
  python augment_unet_dataset.py --from-master /unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset.nc --format npy --dtype float16

Example PyTorch ingestion (from --format npy memmap directory):
  import numpy as np, torch
  X = np.load("/unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset_npy/X.npy", mmap_mode="r")
  y = np.load("/unsa1/jdegraw/Forecast_Results/ml_data/unet_master_dataset_npy/y.npy", mmap_mode="r")
  # Inside Dataset.__getitem__(idx):
  x_t = torch.from_numpy(np.array(X[idx], dtype=np.float32))
  y_t = torch.from_numpy(np.array(y[idx], dtype=np.int64))
"""

import argparse
import os
import re
import shutil
import sys
import time

import h5py
import netCDF4
import numpy as np
import xarray as xr
from numpy.lib.format import open_memmap

DEFAULT_INPUT_DIR = "/unsa1/jdegraw/Forecast_Results/ml_data"
DEFAULT_OUTPUT_STEM = "unet_master_dataset"
DEFAULT_CROP_SIZE = 640
DEFAULT_JITTER_KM = 11.0
DEFAULT_ANGLES = (15.0, -30.0)

BASE_CHANNELS = (
    ("REFL_1KM", "dBZ"),
    ("REFD_MAX", "dBZ"),
    ("THETA_RHO", "K"),
    ("TD", "K"),
    ("U_100M", "m s-1"),
    ("V_100M", "m s-1"),
    ("W_1KM", "m s-1"),
)

CLASS_NAMES = ("background", "LFCB", "FFCB", "RFGF")


def sanitize_field(name, arr2d, warn_list):
    """Replace any non-finite values with physically neutral fill values."""
    arr = np.asarray(arr2d, dtype=np.float32)
    bad = ~np.isfinite(arr)
    if not np.any(bad):
        return np.ascontiguousarray(arr, dtype=np.float32)

    n_bad = int(np.sum(bad))
    if name in ("REFL_1KM", "REFD_MAX"):
        fill = np.float32(-35.0)
    elif name in ("THETA_RHO", "TD"):
        finite_vals = arr[~bad]
        fill = np.float32(np.median(finite_vals)) if finite_vals.size else np.float32(300.0)
    else:
        fill = np.float32(0.0)

    warn_list.append(f"{name}: replaced {n_bad} non-finite pixel(s) with {float(fill):.2f}")
    out = arr.copy()
    out[bad] = fill
    return np.ascontiguousarray(out, dtype=np.float32)


def build_jitter_specs(jitter_km):
    """Return the 5 cardinal jitter specs: (label, dx_km, dy_km)."""
    jk = float(jitter_km)
    return (
        ("orig", 0.0, 0.0),
        ("N", 0.0, jk),
        ("S", 0.0, -jk),
        ("E", jk, 0.0),
        ("W", -jk, 0.0),
    )


def build_resample_plan(ny_in, nx_in, crop_size, piv_j, piv_i, dx_m, dy_m, dx_km, dy_km, angle_deg):
    """
    Precompute bilinear and nearest-neighbor resampling indices/weights for a single
    (jitter, rotation) transform mapping (ny_in, nx_in) -> (crop_size, crop_size).

    Rotation convention: counterclockwise by +angle_deg in (x=east, y=north) around
    (piv_i, piv_j), followed by placing the rotated storm center at its jittered
    position inside the 640x640 crop.
    """
    crop_x0 = 0.5 * (nx_in - crop_size)
    crop_y0 = 0.5 * (ny_in - crop_size)

    jx_px = (dx_km * 1000.0) / float(dx_m)
    jy_px = (dy_km * 1000.0) / float(dy_m)

    out_piv_x = (float(piv_i) - crop_x0) + jx_px
    out_piv_y = (float(piv_j) - crop_y0) + jy_px

    yy_out, xx_out = np.mgrid[0:crop_size, 0:crop_size]
    dx_p = xx_out.astype(np.float64) - out_piv_x
    dy_p = yy_out.astype(np.float64) - out_piv_y

    theta = np.deg2rad(float(angle_deg))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Inverse rotation mapping output (dx_p, dy_p) back to input (x_in, y_in)
    x_in = float(piv_i) + dx_p * cos_t + dy_p * sin_t
    y_in = float(piv_j) - dx_p * sin_t + dy_p * cos_t

    valid_bilin = (
        (y_in >= 0.0) & (y_in <= ny_in - 1.0) &
        (x_in >= 0.0) & (x_in <= nx_in - 1.0)
    )
    valid_nn = (
        (y_in >= -0.5) & (y_in <= ny_in - 0.5) &
        (x_in >= -0.5) & (x_in <= nx_in - 0.5)
    )

    # Bilinear indices/weights with edge-value clamping (equivalent to mode='nearest')
    yc = np.clip(y_in, 0.0, ny_in - 1.0)
    xc = np.clip(x_in, 0.0, nx_in - 1.0)
    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    y1 = np.minimum(y0 + 1, ny_in - 1)
    x1 = np.minimum(x0 + 1, nx_in - 1)
    wy = (yc - y0).astype(np.float32)
    wx = (xc - x0).astype(np.float32)

    w00 = (np.float32(1.0) - wy) * (np.float32(1.0) - wx)
    w01 = (np.float32(1.0) - wy) * wx
    w10 = wy * (np.float32(1.0) - wx)
    w11 = wy * wx

    # Nearest-neighbor indices for categorical BOUNDARY_MASK (zero outside domain)
    ynn = np.clip(np.rint(y_in).astype(np.int32), 0, ny_in - 1)
    xnn = np.clip(np.rint(x_in).astype(np.int32), 0, nx_in - 1)

    return {
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "w00": w00,
        "w01": w01,
        "w10": w10,
        "w11": w11,
        "ynn": ynn,
        "xnn": xnn,
        "valid_bilin": valid_bilin.astype(np.uint8),
        "valid_nn": valid_nn,
        "cos_t": np.float32(cos_t),
        "sin_t": np.float32(sin_t),
        "out_piv_x": np.float32(out_piv_x),
        "out_piv_y": np.float32(out_piv_y),
    }


def apply_resample_plan(plan, field_stack, mask_2d, u_idx, v_idx):
    """Resample (C, H_in, W_in) float32 stack and (H_in, W_in) label mask using a precomputed plan."""
    y0, y1, x0, x1 = plan["y0"], plan["y1"], plan["x0"], plan["x1"]
    out_x = (
        plan["w00"][None, :, :] * field_stack[:, y0, x0]
        + plan["w01"][None, :, :] * field_stack[:, y0, x1]
        + plan["w10"][None, :, :] * field_stack[:, y1, x0]
        + plan["w11"][None, :, :] * field_stack[:, y1, x1]
    ).astype(np.float32, copy=False)

    # Rotate horizontal wind components coherently with the grid rotation
    if u_idx is not None and v_idx is not None:
        u_rot = out_x[u_idx] * plan["cos_t"] - out_x[v_idx] * plan["sin_t"]
        v_rot = out_x[u_idx] * plan["sin_t"] + out_x[v_idx] * plan["cos_t"]
        out_x[u_idx] = u_rot
        out_x[v_idx] = v_rot

    out_y = np.where(plan["valid_nn"], mask_2d[plan["ynn"], plan["xnn"]], np.uint8(0)).astype(np.uint8, copy=False)
    return out_x, out_y, plan["valid_bilin"]


def discover_input_files(input_dir, exclude_paths):
    """Discover all readable NetCDF buffer files (including symlinks) in input_dir without modifying them."""
    if not os.path.isdir(input_dir):
        sys.exit(f"Error: Input directory not found: {input_dir}")

    excluded_abs = {os.path.abspath(p) for p in exclude_paths}
    files = []
    for name in sorted(os.listdir(input_dir)):
        if name.startswith(".") or name.startswith(DEFAULT_OUTPUT_STEM) or ".tmp" in name:
            continue
        if not name.endswith(".nc"):
            continue
        full_path = os.path.join(input_dir, name)
        if os.path.abspath(full_path) in excluded_abs:
            continue
        if os.path.isfile(full_path):
            files.append(full_path)
    return files


def open_nc_readonly(path):
    """Open NetCDF file strictly read-only."""
    try:
        return xr.open_dataset(path, decode_times=False, cache=False, engine="netcdf4")
    except Exception:
        return xr.open_dataset(path, decode_times=False, cache=False)


def derive_group_id(path):
    """
    Build a leak-safe group identifier from the resolved symlink target (or filename)
    so train/validation splits can group all timesteps/augmentations from the same forecast run.
    """
    real_path = os.path.realpath(path)
    parent = os.path.dirname(real_path)
    parts = [p for p in parent.split(os.sep) if p]
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    base = os.path.basename(real_path)
    m = re.match(r"(.+?)_\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2}", base)
    return m.group(1) if m else base


def resolve_uv_var_names(ds):
    u_var = "U_100M" if "U_100M" in ds.data_vars else ("U10" if "U10" in ds.data_vars else None)
    v_var = "V_100M" if "V_100M" in ds.data_vars else ("V10" if "V10" in ds.data_vars else None)
    return u_var, v_var


def inspect_source_files(files, required_base_names, crop_size, skip_unlabeled):
    """Scan all input files read-only to validate schema, shapes, labels, and sample counts."""
    records = []
    wind_frames = set()
    total_class_counts = np.zeros(4, dtype=np.int64)
    unlabeled_warnings = 0

    for path in files:
        with open_nc_readonly(path) as ds:
            u_var, v_var = resolve_uv_var_names(ds)
            missing = []
            for req in required_base_names:
                if req == "U_100M" and u_var is None:
                    missing.append("U_100M")
                elif req == "V_100M" and v_var is None:
                    missing.append("V_100M")
                elif req not in ("U_100M", "V_100M") and req not in ds.data_vars:
                    missing.append(req)
            for req_meta in ("BOUNDARY_MASK", "PIVOT_J", "PIVOT_I"):
                if req_meta not in ds.data_vars:
                    missing.append(req_meta)
            if missing:
                sys.exit(f"Error: File '{path}' is missing required variable(s): {', '.join(missing)}")

            mask_arr = ds["BOUNDARY_MASK"].to_numpy()
            if mask_arr.ndim != 3:
                sys.exit(f"Error: Expected 3D BOUNDARY_MASK (Time, Y, X) in '{path}', got shape {mask_arr.shape}")
            nt, ny, nx = mask_arr.shape
            if ny < crop_size or nx < crop_size:
                sys.exit(f"Error: File '{path}' has shape ({ny}x{nx}) smaller than crop size {crop_size}x{crop_size}")

            dx_m = float(ds.attrs.get("NATIVE_DX_M", 100.0))
            dy_m = float(ds.attrs.get("NATIVE_DY_M", dx_m))
            wind_frame = str(ds.attrs.get("WIND_FRAME", "ground_relative"))
            wind_frames.add(wind_frame)
            group_id = derive_group_id(path)

            for t_idx in range(nt):
                t_mask = np.asarray(mask_arr[t_idx], dtype=np.int64)
                counts = np.bincount(np.clip(t_mask.ravel(), 0, 3), minlength=4)[:4]
                labeled_px = int(counts[1] + counts[2] + counts[3])
                if labeled_px == 0:
                    unlabeled_warnings += 1
                    print(f"   [Warning] {os.path.basename(path)} (Time={t_idx}) has 0 labeled boundary pixels.")
                    if skip_unlabeled:
                        continue
                total_class_counts += counts
                records.append({
                    "path": path,
                    "filename": os.path.basename(path),
                    "real_path": os.path.realpath(path),
                    "group_id": group_id,
                    "time_idx": t_idx,
                    "ny": ny,
                    "nx": nx,
                    "dx_m": dx_m,
                    "dy_m": dy_m,
                    "wind_frame": wind_frame,
                    "u_var": u_var,
                    "v_var": v_var,
                })

    return records, wind_frames, total_class_counts, unlabeled_warnings


def compute_class_weights(class_counts):
    """Compute inverse-frequency class weights normalized so mean non-zero class weight = 1.0."""
    total = float(np.sum(class_counts))
    weights = np.zeros(len(class_counts), dtype=np.float32)
    nonzero = class_counts > 0
    if total > 0 and np.any(nonzero):
        raw = np.zeros(len(class_counts), dtype=np.float64)
        raw[nonzero] = total / (len(class_counts) * class_counts[nonzero].astype(np.float64))
        raw[nonzero] /= np.mean(raw[nonzero])
        weights = raw.astype(np.float32)
    return weights


def generate_record_batch(rec, jitters, angles, channel_names, crop_size, plan_cache):
    """Load one source timestep read-only and generate all (len(jitters)*len(angles)) augmented samples."""
    u_idx = channel_names.index("U_100M") if "U_100M" in channel_names else None
    v_idx = channel_names.index("V_100M") if "V_100M" in channel_names else None

    warns = []
    with open_nc_readonly(rec["path"]) as ds:
        t_idx = rec["time_idx"]
        piv_j = float(ds["PIVOT_J"][t_idx].to_numpy())
        piv_i = float(ds["PIVOT_I"][t_idx].to_numpy())
        raw_mask = np.asarray(ds["BOUNDARY_MASK"][t_idx].to_numpy(), dtype=np.int16)
        mask_2d = np.where((raw_mask >= 0) & (raw_mask <= 3), raw_mask, 0).astype(np.uint8)

        loaded = {}
        for cname, _ in BASE_CHANNELS:
            if cname in channel_names:
                src_var = rec["u_var"] if cname == "U_100M" else (rec["v_var"] if cname == "V_100M" else cname)
                loaded[cname] = sanitize_field(cname, ds[src_var][t_idx].to_numpy(), warns)

    if warns:
        print(f"   [Sanitize] {rec['filename']} (Time={t_idx}): " + "; ".join(warns))

    field_stack = np.stack([loaded[cname] for cname in channel_names], axis=0).astype(np.float32, copy=False)
    n_per_rec = len(jitters) * len(angles)
    n_channels = len(channel_names)

    batch_x = np.empty((n_per_rec, n_channels, crop_size, crop_size), dtype=np.float32)
    batch_y = np.empty((n_per_rec, crop_size, crop_size), dtype=np.uint8)
    batch_v = np.empty((n_per_rec, crop_size, crop_size), dtype=np.uint8)
    batch_piv = np.empty((n_per_rec, 2), dtype=np.float32)
    batch_jlbl, batch_jdx, batch_jdy, batch_rot = [], [], [], []

    k = 0
    for j_lbl, j_dx_km, j_dy_km in jitters:
        for ang in angles:
            cache_key = (
                rec["ny"], rec["nx"], crop_size,
                round(piv_j, 4), round(piv_i, 4),
                round(rec["dx_m"], 4), round(rec["dy_m"], 4),
                j_dx_km, j_dy_km, ang,
            )
            plan = plan_cache.get(cache_key)
            if plan is None:
                plan = build_resample_plan(
                    rec["ny"], rec["nx"], crop_size,
                    piv_j, piv_i, rec["dx_m"], rec["dy_m"],
                    j_dx_km, j_dy_km, ang,
                )
                plan_cache[cache_key] = plan

            sx, sy, sv = apply_resample_plan(plan, field_stack, mask_2d, u_idx, v_idx)
            batch_x[k] = sx
            batch_y[k] = sy
            batch_v[k] = sv
            batch_piv[k] = (plan["out_piv_y"], plan["out_piv_x"])
            batch_jlbl.append(j_lbl)
            batch_jdx.append(j_dx_km)
            batch_jdy.append(j_dy_km)
            batch_rot.append(ang)
            k += 1

    return batch_x, batch_y, batch_v, batch_piv, batch_jlbl, batch_jdx, batch_jdy, batch_rot


class OnlineChannelStats:
    """Shifted-mean float64 accumulator for channel mean/std/min/max and class pixel counts."""

    def __init__(self, n_channels):
        self.n_channels = n_channels
        self.ref_mean = None
        self.sum_c = np.zeros(n_channels, dtype=np.float64)
        self.sumsq_c = np.zeros(n_channels, dtype=np.float64)
        self.min_c = np.full(n_channels, np.inf, dtype=np.float64)
        self.max_c = np.full(n_channels, -np.inf, dtype=np.float64)
        self.valid_px_total = 0
        self.class_counts = np.zeros(4, dtype=np.int64)

    def update_batch(self, batch_x, batch_y, batch_v):
        for k in range(batch_x.shape[0]):
            v_bool = batch_v[k].astype(bool)
            v_cnt = int(np.sum(v_bool))
            if v_cnt > 0:
                self.valid_px_total += v_cnt
                vals = batch_x[k][:, v_bool].astype(np.float64)
                if self.ref_mean is None:
                    self.ref_mean = np.mean(vals, axis=1)
                delta = vals - self.ref_mean[:, None]
                self.sum_c += np.sum(delta, axis=1)
                self.sumsq_c += np.sum(delta * delta, axis=1)
                self.min_c = np.minimum(self.min_c, np.min(vals, axis=1))
                self.max_c = np.maximum(self.max_c, np.max(vals, axis=1))
            self.class_counts += np.bincount(batch_y[k].ravel(), minlength=4)[:4]

    def finalize(self):
        ref = np.zeros(self.n_channels, dtype=np.float64) if self.ref_mean is None else self.ref_mean
        delta_mean = self.sum_c / max(1, self.valid_px_total)
        mean_f64 = ref + delta_mean
        var_f64 = np.maximum(self.sumsq_c / max(1, self.valid_px_total) - (delta_mean * delta_mean), 0.0)
        mean_c = mean_f64.astype(np.float32)
        std_c = np.sqrt(var_f64).astype(np.float32)
        class_weights = compute_class_weights(self.class_counts)
        return mean_c, std_c, self.min_c.astype(np.float32), self.max_c.astype(np.float32), self.class_counts, class_weights


def _normalize_batch(batch_x, normalize_mode, mean_c, std_c, min_c, max_c, target_dtype):
    """Apply channel-wise z-score or [0, 1] min-max normalization in float32 before optional float16 cast."""
    if normalize_mode == "zscore":
        center = mean_c
        scale = np.where(std_c > np.float32(1e-6), std_c, np.float32(1.0))
    elif normalize_mode == "minmax":
        center = min_c
        span = max_c - min_c
        scale = np.where(span > np.float32(1e-6), span, np.float32(1.0))
    else:
        out_dt = np.float16 if target_dtype == "float16" else np.float32
        return batch_x.astype(out_dt, copy=False)

    out = (batch_x.astype(np.float32, copy=False) - center[None, :, None, None]) / scale[None, :, None, None]
    return out.astype(np.float16 if target_dtype == "float16" else np.float32, copy=False)


def stream_augment_and_write(
    records,
    jitters,
    angles,
    channel_specs,
    crop_size,
    normalize_mode,
    target_dtype,
    writer_backend,
):
    """Stream augmented batches into an open HDF5/NetCDF4/memmap writer, track stats, and finalize."""
    n_samples = len(records) * len(jitters) * len(angles)
    n_channels = len(channel_specs)
    channel_names = [c[0] for c in channel_specs]
    n_per_rec = len(jitters) * len(angles)
    out_np_dtype = np.float16 if target_dtype == "float16" else np.float32

    plan_cache = {}
    stats = OnlineChannelStats(n_channels)
    t0 = time.time()

    # When writing float16 + normalization, compute exact float64 stats first so ~300 K values
    # are normalized in float32 before casting to float16 (avoiding 0.25 K truncation).
    if target_dtype == "float16" and normalize_mode in ("zscore", "minmax"):
        print(f"Pass 1/2: Computing exact float64 channel statistics before float16 {normalize_mode} cast...")
        for rec_i, rec in enumerate(records, start=1):
            batch = generate_record_batch(rec, jitters, angles, channel_names, crop_size, plan_cache)
            stats.update_batch(batch[0], batch[1], batch[2])
            if rec_i % 10 == 0 or rec_i == len(records):
                print(f"   [Stats {rec_i}/{len(records)}] Scanned {rec_i * n_per_rec}/{n_samples} samples ({time.time() - t0:.1f}s)")
        mean_c, std_c, min_c, max_c, aug_counts, class_weights = stats.finalize()

        print(f"Pass 2/2: Writing {normalize_mode}-normalized float16 augmented samples...")
        write_idx = 0
        for rec_i, rec in enumerate(records, start=1):
            batch = generate_record_batch(rec, jitters, angles, channel_names, crop_size, plan_cache)
            bx_norm = _normalize_batch(batch[0], normalize_mode, mean_c, std_c, min_c, max_c, "float16")
            writer_backend["write_batch"](write_idx, n_per_rec, rec, bx_norm, *batch[1:])
            write_idx += n_per_rec
            if rec_i % 5 == 0 or rec_i == len(records):
                print(f"   [{rec_i}/{len(records)}] Wrote {write_idx}/{n_samples} augmented samples ({time.time() - t0:.1f}s)")

        writer_backend["finalize"](mean_c, std_c, min_c, max_c, aug_counts, class_weights)
        return mean_c, std_c, aug_counts, class_weights

    write_idx = 0
    for rec_i, rec in enumerate(records, start=1):
        batch = generate_record_batch(rec, jitters, angles, channel_names, crop_size, plan_cache)
        stats.update_batch(batch[0], batch[1], batch[2])
        bx_out = batch[0].astype(out_np_dtype, copy=False)
        writer_backend["write_batch"](write_idx, n_per_rec, rec, bx_out, *batch[1:])
        write_idx += n_per_rec
        if rec_i % 5 == 0 or rec_i == len(records):
            print(f"   [{rec_i}/{len(records)}] Wrote {write_idx}/{n_samples} augmented samples ({time.time() - t0:.1f}s)")

    mean_c, std_c, min_c, max_c, aug_counts, class_weights = stats.finalize()

    if normalize_mode in ("zscore", "minmax"):
        print(f"Applying channel-wise {normalize_mode} normalization to X...")
        ds_x = writer_backend["ds_x"]
        chunk_n = min(32, n_samples)
        for start in range(0, n_samples, chunk_n):
            end = min(start + chunk_n, n_samples)
            ds_x[start:end] = _normalize_batch(ds_x[start:end], normalize_mode, mean_c, std_c, min_c, max_c, target_dtype)

    writer_backend["finalize"](mean_c, std_c, min_c, max_c, aug_counts, class_weights)
    return mean_c, std_c, aug_counts, class_weights


def _decode_str_array(arr):
    out = []
    for item in arr:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return out


def _open_master_reader(master_path):
    """Open an existing .nc, .h5, or .npy-dir master dataset for conversion."""
    if os.path.isdir(master_path):
        meta = np.load(os.path.join(master_path, "metadata.npz"), allow_pickle=False)
        ds_x = np.load(os.path.join(master_path, "X.npy"), mmap_mode="r")
        ds_y = np.load(os.path.join(master_path, "y.npy"), mmap_mode="r")
        ds_v = np.load(os.path.join(master_path, "valid_mask.npy"), mmap_mode="r")

        def _get(name, default=None):
            return meta[name] if name in meta.files else default

        norm_arr = _get("normalization_applied")
        norm_applied = str(norm_arr.item() if hasattr(norm_arr, "item") else norm_arr) if norm_arr is not None else "none"
        return {
            "ds_x": ds_x,
            "ds_y": ds_y,
            "ds_v": ds_v,
            "n_samples": int(ds_x.shape[0]),
            "n_channels": int(ds_x.shape[1]),
            "crop_size": int(ds_x.shape[2]),
            "norm_applied": norm_applied,
            "jitter_km": float(_get("jitter_km", DEFAULT_JITTER_KM)),
            "angles": np.asarray(_get("angles", DEFAULT_ANGLES), dtype=np.float32),
            "num_source_timesteps": int(_get("num_source_timesteps", 0)),
            "copies_per_source": int(_get("copies_per_source", 10)),
            "channel_names": _decode_str_array(_get("channel_names")),
            "channel_units": _decode_str_array(_get("channel_units")),
            "channel_mean": _get("channel_mean"),
            "channel_std": _get("channel_std"),
            "channel_min": _get("channel_min"),
            "channel_max": _get("channel_max"),
            "class_pixel_counts": _get("class_pixel_counts"),
            "class_weights": _get("class_weights"),
            "pivot_yx": meta["pivot_yx"][:],
            "source_file": _decode_str_array(meta["source_file"]),
            "source_real_path": _decode_str_array(_get("source_real_path", meta["source_file"])),
            "group_id": _decode_str_array(meta["group_id"]),
            "source_time_index": meta["source_time_index"][:],
            "jitter_label": _decode_str_array(meta["jitter_label"]),
            "jitter_dx_km": meta["jitter_dx_km"][:],
            "jitter_dy_km": meta["jitter_dy_km"][:],
            "rotation_deg": meta["rotation_deg"][:],
            "dx_m": meta["dx_m"][:],
            "dy_m": meta["dy_m"][:],
            "wind_frame": _decode_str_array(meta["wind_frame"]),
            "close": lambda: meta.close(),
        }

    if master_path.endswith(".h5") or master_path.endswith(".hdf5"):
        hf = h5py.File(master_path, "r")
        ds_x = hf["X"]
        return {
            "ds_x": ds_x,
            "ds_y": hf["y"],
            "ds_v": hf["valid_mask"],
            "n_samples": int(ds_x.shape[0]),
            "n_channels": int(ds_x.shape[1]),
            "crop_size": int(ds_x.shape[2]),
            "norm_applied": str(hf.attrs.get("normalization_applied", "none")),
            "jitter_km": float(hf.attrs.get("jitter_km", DEFAULT_JITTER_KM)),
            "angles": np.asarray(hf.attrs.get("rotation_angles_deg", DEFAULT_ANGLES), dtype=np.float32),
            "num_source_timesteps": int(hf.attrs.get("num_source_timesteps", 0)),
            "copies_per_source": int(hf.attrs.get("copies_per_source", 10)),
            "channel_names": _decode_str_array(hf["channel_names"][:]),
            "channel_units": _decode_str_array(hf["channel_units"][:]),
            "channel_mean": hf["channel_mean"][:] if "channel_mean" in hf else None,
            "channel_std": hf["channel_std"][:] if "channel_std" in hf else None,
            "channel_min": hf["channel_min"][:] if "channel_min" in hf else None,
            "channel_max": hf["channel_max"][:] if "channel_max" in hf else None,
            "class_pixel_counts": hf["class_pixel_counts"][:] if "class_pixel_counts" in hf else None,
            "class_weights": hf["class_weights"][:] if "class_weights" in hf else None,
            "pivot_yx": hf["pivot_yx"][:],
            "source_file": _decode_str_array(hf["source_file"][:]),
            "source_real_path": _decode_str_array(hf["source_real_path"][:]) if "source_real_path" in hf else _decode_str_array(hf["source_file"][:]),
            "group_id": _decode_str_array(hf["group_id"][:]),
            "source_time_index": hf["source_time_index"][:],
            "jitter_label": _decode_str_array(hf["jitter_label"][:]),
            "jitter_dx_km": hf["jitter_dx_km"][:],
            "jitter_dy_km": hf["jitter_dy_km"][:],
            "rotation_deg": hf["rotation_deg"][:],
            "dx_m": hf["dx_m"][:],
            "dy_m": hf["dy_m"][:],
            "wind_frame": _decode_str_array(hf["wind_frame"][:]),
            "close": hf.close,
        }

    nc = netCDF4.Dataset(master_path, "r")
    v_x = nc.variables["X"]
    v_y = nc.variables["y"]
    return {
        "ds_x": v_x,
        "ds_y": v_y,
        "ds_v": nc.variables["valid_mask"],
        "n_samples": int(v_x.shape[0]),
        "n_channels": int(v_x.shape[1]),
        "crop_size": int(v_x.shape[2]),
        "norm_applied": str(getattr(nc, "normalization_applied", "none")),
        "jitter_km": float(getattr(nc, "jitter_km", DEFAULT_JITTER_KM)),
        "angles": np.asarray(getattr(nc, "rotation_angles_deg", DEFAULT_ANGLES), dtype=np.float32),
        "num_source_timesteps": int(getattr(nc, "num_source_timesteps", 0)),
        "copies_per_source": int(getattr(nc, "copies_per_source", 10)),
        "channel_names": [str(x) for x in nc.variables["channel_names"][:]],
        "channel_units": [str(x) for x in nc.variables["channel_units"][:]],
        "channel_mean": np.asarray(nc.variables["channel_mean"][:], dtype=np.float32) if "channel_mean" in nc.variables else None,
        "channel_std": np.asarray(nc.variables["channel_std"][:], dtype=np.float32) if "channel_std" in nc.variables else None,
        "channel_min": np.asarray(nc.variables["channel_min"][:], dtype=np.float32) if "channel_min" in nc.variables else None,
        "channel_max": np.asarray(nc.variables["channel_max"][:], dtype=np.float32) if "channel_max" in nc.variables else None,
        "class_pixel_counts": np.asarray(nc.variables["class_pixel_counts"][:], dtype=np.int64) if "class_pixel_counts" in nc.variables else None,
        "class_weights": np.asarray(nc.variables["class_weights"][:], dtype=np.float32) if "class_weights" in nc.variables else None,
        "pivot_yx": np.asarray(nc.variables["pivot_yx"][:], dtype=np.float32),
        "source_file": [str(x) for x in nc.variables["source_file"][:]],
        "source_real_path": [str(x) for x in nc.variables["source_real_path"][:]] if "source_real_path" in nc.variables else [str(x) for x in nc.variables["source_file"][:]],
        "group_id": [str(x) for x in nc.variables["group_id"][:]],
        "source_time_index": np.asarray(nc.variables["source_time_index"][:], dtype=np.int32),
        "jitter_label": [str(x) for x in nc.variables["jitter_label"][:]],
        "jitter_dx_km": np.asarray(nc.variables["jitter_dx_km"][:], dtype=np.float32),
        "jitter_dy_km": np.asarray(nc.variables["jitter_dy_km"][:], dtype=np.float32),
        "rotation_deg": np.asarray(nc.variables["rotation_deg"][:], dtype=np.float32),
        "dx_m": np.asarray(nc.variables["dx_m"][:], dtype=np.float32),
        "dy_m": np.asarray(nc.variables["dy_m"][:], dtype=np.float32),
        "wind_frame": [str(x) for x in nc.variables["wind_frame"][:]],
        "close": nc.close,
    }


def _swap_dir_atomically(tmp_dir, target_dir):
    """Replace target_dir with tmp_dir safely."""
    bak_dir = f"{target_dir}.bak.{os.getpid()}"
    had_existing = os.path.exists(target_dir)
    if had_existing:
        os.replace(target_dir, bak_dir)
    try:
        os.replace(tmp_dir, target_dir)
    except Exception:
        if had_existing and os.path.exists(bak_dir) and not os.path.exists(target_dir):
            os.replace(bak_dir, target_dir)
        raise
    if had_existing and os.path.exists(bak_dir):
        shutil.rmtree(bak_dir, ignore_errors=True)


def _create_writer_context(
    output_path,
    fmt,
    n_samples,
    channel_specs,
    crop_size,
    jitter_km,
    angles,
    num_source_timesteps,
    copies_per_source,
    compression,
    normalize_mode,
    target_dtype,
):
    """
    Create an open temporary HDF5/NetCDF4/npy-memmap writer context returning
    (write_batch_fn, finalize_fn, ds_x, commit_fn, cleanup_fn).
    """
    channel_names = [c[0] for c in channel_specs]
    channel_units = [c[1] for c in channel_specs]
    n_channels = len(channel_specs)
    np_x_dtype = np.float16 if target_dtype == "float16" else np.float32
    x_dtype_name = "float16" if target_dtype == "float16" else "float32"

    abs_out = os.path.abspath(output_path)
    parent_dir = os.path.dirname(abs_out)
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = os.path.join(parent_dir, f".{os.path.basename(abs_out)}.tmp.{os.getpid()}")

    if fmt == "npy":
        os.makedirs(tmp_path, exist_ok=True)
        mm_x = open_memmap(os.path.join(tmp_path, "X.npy"), mode="w+", dtype=np_x_dtype, shape=(n_samples, n_channels, crop_size, crop_size))
        mm_y = open_memmap(os.path.join(tmp_path, "y.npy"), mode="w+", dtype=np.uint8, shape=(n_samples, crop_size, crop_size))
        mm_v = open_memmap(os.path.join(tmp_path, "valid_mask.npy"), mode="w+", dtype=np.uint8, shape=(n_samples, crop_size, crop_size))
        memmaps = {"x": mm_x, "y": mm_y, "v": mm_v}

        meta_arrays = {
            "pivot_yx": np.empty((n_samples, 2), dtype=np.float32),
            "source_file": [None] * n_samples,
            "source_real_path": [None] * n_samples,
            "group_id": [None] * n_samples,
            "source_time_index": np.empty(n_samples, dtype=np.int32),
            "jitter_label": [None] * n_samples,
            "jitter_dx_km": np.empty(n_samples, dtype=np.float32),
            "jitter_dy_km": np.empty(n_samples, dtype=np.float32),
            "rotation_deg": np.empty(n_samples, dtype=np.float32),
            "dx_m": np.empty(n_samples, dtype=np.float32),
            "dy_m": np.empty(n_samples, dtype=np.float32),
            "wind_frame": [None] * n_samples,
        }

        def _write_npy(write_idx, n_batch, meta_dict, bx, by, bv):
            sl = slice(write_idx, write_idx + n_batch)
            mm_x[sl] = bx
            mm_y[sl] = by
            mm_v[sl] = bv
            meta_arrays["pivot_yx"][sl] = meta_dict["pivot_yx"]
            meta_arrays["source_time_index"][sl] = meta_dict["source_time_index"]
            meta_arrays["jitter_dx_km"][sl] = meta_dict["jitter_dx_km"]
            meta_arrays["jitter_dy_km"][sl] = meta_dict["jitter_dy_km"]
            meta_arrays["rotation_deg"][sl] = meta_dict["rotation_deg"]
            meta_arrays["dx_m"][sl] = meta_dict["dx_m"]
            meta_arrays["dy_m"][sl] = meta_dict["dy_m"]
            for off in range(n_batch):
                idx_s = write_idx + off
                meta_arrays["source_file"][idx_s] = meta_dict["source_file"][off]
                meta_arrays["source_real_path"][idx_s] = meta_dict["source_real_path"][off]
                meta_arrays["group_id"][idx_s] = meta_dict["group_id"][off]
                meta_arrays["jitter_label"][idx_s] = meta_dict["jitter_label"][off]
                meta_arrays["wind_frame"][idx_s] = meta_dict["wind_frame"][off]

        def _fin_npy(mean_c, std_c, min_c, max_c, aug_counts, cls_wts):
            mm_x.flush()
            mm_y.flush()
            mm_v.flush()
            np.savez(
                os.path.join(tmp_path, "metadata.npz"),
                channel_names=np.asarray(channel_names, dtype=str),
                channel_units=np.asarray(channel_units, dtype=str),
                channel_mean=mean_c,
                channel_std=std_c,
                channel_min=min_c,
                channel_max=max_c,
                class_names=np.asarray(CLASS_NAMES, dtype=str),
                class_pixel_counts=aug_counts,
                class_weights=cls_wts,
                pivot_yx=meta_arrays["pivot_yx"],
                source_file=np.asarray(meta_arrays["source_file"], dtype=str),
                source_real_path=np.asarray(meta_arrays["source_real_path"], dtype=str),
                group_id=np.asarray(meta_arrays["group_id"], dtype=str),
                source_time_index=meta_arrays["source_time_index"],
                jitter_label=np.asarray(meta_arrays["jitter_label"], dtype=str),
                jitter_dx_km=meta_arrays["jitter_dx_km"],
                jitter_dy_km=meta_arrays["jitter_dy_km"],
                rotation_deg=meta_arrays["rotation_deg"],
                dx_m=meta_arrays["dx_m"],
                dy_m=meta_arrays["dy_m"],
                wind_frame=np.asarray(meta_arrays["wind_frame"], dtype=str),
                num_source_timesteps=np.int64(num_source_timesteps),
                num_samples=np.int64(n_samples),
                copies_per_source=np.int64(copies_per_source),
                crop_size=np.int64(crop_size),
                jitter_km=np.float32(jitter_km),
                angles=np.asarray(angles, dtype=np.float32),
                normalization_applied=np.asarray(normalize_mode),
                dtype=np.asarray(x_dtype_name),
            )

        def _commit_npy():
            for mm in memmaps.values():
                mm.flush()
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
            memmaps.clear()
            _swap_dir_atomically(tmp_path, abs_out)

        def _cleanup_npy():
            for mm in memmaps.values():
                if getattr(mm, "_mmap", None) is not None:
                    try:
                        mm._mmap.close()
                    except Exception:
                        pass
            memmaps.clear()
            if os.path.exists(tmp_path):
                shutil.rmtree(tmp_path, ignore_errors=True)

        return {
            "ds_x": mm_x,
            "write_batch": _write_npy,
            "finalize": _fin_npy,
            "commit": _commit_npy,
            "cleanup": _cleanup_npy,
        }

    if fmt == "h5":
        str_dt = h5py.string_dtype(encoding="utf-8")
        comp_kwargs = {}
        if compression == "lzf":
            comp_kwargs = {"compression": "lzf"}
        elif compression == "gzip":
            comp_kwargs = {"compression": "gzip", "compression_opts": 1}

        hf = h5py.File(tmp_path, "w")
        ds_x = hf.create_dataset("X", shape=(n_samples, n_channels, crop_size, crop_size), dtype=x_dtype_name, chunks=(1, n_channels, crop_size, crop_size), **comp_kwargs)
        ds_y = hf.create_dataset("y", shape=(n_samples, crop_size, crop_size), dtype="uint8", chunks=(1, crop_size, crop_size), **comp_kwargs)
        ds_v = hf.create_dataset("valid_mask", shape=(n_samples, crop_size, crop_size), dtype="uint8", chunks=(1, crop_size, crop_size), **comp_kwargs)
        ds_piv = hf.create_dataset("pivot_yx", shape=(n_samples, 2), dtype="float32")
        ds_src = hf.create_dataset("source_file", shape=(n_samples,), dtype=str_dt)
        ds_real = hf.create_dataset("source_real_path", shape=(n_samples,), dtype=str_dt)
        ds_grp = hf.create_dataset("group_id", shape=(n_samples,), dtype=str_dt)
        ds_tidx = hf.create_dataset("source_time_index", shape=(n_samples,), dtype="int32")
        ds_jlbl = hf.create_dataset("jitter_label", shape=(n_samples,), dtype=str_dt)
        ds_jdx = hf.create_dataset("jitter_dx_km", shape=(n_samples,), dtype="float32")
        ds_jdy = hf.create_dataset("jitter_dy_km", shape=(n_samples,), dtype="float32")
        ds_rot = hf.create_dataset("rotation_deg", shape=(n_samples,), dtype="float32")
        ds_dx = hf.create_dataset("dx_m", shape=(n_samples,), dtype="float32")
        ds_dy = hf.create_dataset("dy_m", shape=(n_samples,), dtype="float32")
        ds_wf = hf.create_dataset("wind_frame", shape=(n_samples,), dtype=str_dt)

        def _write_h5(write_idx, n_batch, meta_dict, bx, by, bv):
            sl = slice(write_idx, write_idx + n_batch)
            ds_x[sl] = bx
            ds_y[sl] = by
            ds_v[sl] = bv
            ds_piv[sl] = meta_dict["pivot_yx"]
            ds_src[sl] = meta_dict["source_file"]
            ds_real[sl] = meta_dict["source_real_path"]
            ds_grp[sl] = meta_dict["group_id"]
            ds_tidx[sl] = meta_dict["source_time_index"]
            ds_jlbl[sl] = meta_dict["jitter_label"]
            ds_jdx[sl] = meta_dict["jitter_dx_km"]
            ds_jdy[sl] = meta_dict["jitter_dy_km"]
            ds_rot[sl] = meta_dict["rotation_deg"]
            ds_dx[sl] = meta_dict["dx_m"]
            ds_dy[sl] = meta_dict["dy_m"]
            ds_wf[sl] = meta_dict["wind_frame"]

        def _fin_h5(mean_c, std_c, min_c, max_c, aug_counts, cls_wts):
            hf.create_dataset("channel_names", data=np.array(channel_names, dtype=object), dtype=str_dt)
            hf.create_dataset("channel_units", data=np.array(channel_units, dtype=object), dtype=str_dt)
            hf.create_dataset("channel_mean", data=mean_c)
            hf.create_dataset("channel_std", data=std_c)
            hf.create_dataset("channel_min", data=min_c)
            hf.create_dataset("channel_max", data=max_c)
            hf.create_dataset("class_names", data=np.array(CLASS_NAMES, dtype=object), dtype=str_dt)
            hf.create_dataset("class_pixel_counts", data=aug_counts)
            hf.create_dataset("class_weights", data=cls_wts)
            hf.attrs["description"] = "Augmented 640x640 supercell boundary segmentation dataset for UNet"
            hf.attrs["num_source_timesteps"] = num_source_timesteps
            hf.attrs["num_samples"] = n_samples
            hf.attrs["copies_per_source"] = copies_per_source
            hf.attrs["crop_size"] = crop_size
            hf.attrs["jitter_km"] = float(jitter_km)
            hf.attrs["rotation_angles_deg"] = np.array(angles, dtype=np.float32)
            hf.attrs["normalization_applied"] = normalize_mode
            hf.attrs["dtype"] = x_dtype_name
            hf.attrs["axis_order_X"] = "(sample, channel, south_north, west_east)"
            hf.attrs["axis_order_y"] = "(sample, south_north, west_east)"
            hf.attrs["class_mapping"] = "0=background, 1=LFCB, 2=FFCB, 3=RFGF"

        def _commit_h5():
            hf.close()
            os.replace(tmp_path, abs_out)

        def _cleanup_h5():
            try:
                hf.close()
            except Exception:
                pass
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return {
            "ds_x": ds_x,
            "write_batch": _write_h5,
            "finalize": _fin_h5,
            "commit": _commit_h5,
            "cleanup": _cleanup_h5,
        }

    nc = netCDF4.Dataset(tmp_path, "w", format="NETCDF4")
    nc.createDimension("sample", n_samples)
    nc.createDimension("channel", n_channels)
    nc.createDimension("south_north", crop_size)
    nc.createDimension("west_east", crop_size)
    nc.createDimension("coord2", 2)
    nc.createDimension("class", 4)

    v_x = nc.createVariable("X", "f4", ("sample", "channel", "south_north", "west_east"), zlib=True, complevel=1, chunksizes=(1, n_channels, crop_size, crop_size))
    v_x.long_name = "UNet input predictor tensor"
    v_y = nc.createVariable("y", "u1", ("sample", "south_north", "west_east"), zlib=True, complevel=1, chunksizes=(1, crop_size, crop_size))
    v_y.long_name = "Boundary class mask (0=background, 1=LFCB, 2=FFCB, 3=RFGF)"
    v_y.units = "class"
    v_y.flag_values = np.array([0, 1, 2, 3], dtype=np.uint8)
    v_y.flag_meanings = "background LFCB FFCB RFGF"
    v_v = nc.createVariable("valid_mask", "u1", ("sample", "south_north", "west_east"), zlib=True, complevel=1, chunksizes=(1, crop_size, crop_size))
    v_piv = nc.createVariable("pivot_yx", "f4", ("sample", "coord2"))
    v_src = nc.createVariable("source_file", str, ("sample",))
    v_real = nc.createVariable("source_real_path", str, ("sample",))
    v_grp = nc.createVariable("group_id", str, ("sample",))
    v_tidx = nc.createVariable("source_time_index", "i4", ("sample",))
    v_jlbl = nc.createVariable("jitter_label", str, ("sample",))
    v_jdx = nc.createVariable("jitter_dx_km", "f4", ("sample",))
    v_jdy = nc.createVariable("jitter_dy_km", "f4", ("sample",))
    v_rot = nc.createVariable("rotation_deg", "f4", ("sample",))
    v_dx = nc.createVariable("dx_m", "f4", ("sample",))
    v_dy = nc.createVariable("dy_m", "f4", ("sample",))
    v_wf = nc.createVariable("wind_frame", str, ("sample",))

    def _write_nc(write_idx, n_batch, meta_dict, bx, by, bv):
        sl = slice(write_idx, write_idx + n_batch)
        v_x[sl] = bx
        v_y[sl] = by
        v_v[sl] = bv
        v_piv[sl] = meta_dict["pivot_yx"]
        v_tidx[sl] = meta_dict["source_time_index"]
        v_jdx[sl] = meta_dict["jitter_dx_km"]
        v_jdy[sl] = meta_dict["jitter_dy_km"]
        v_rot[sl] = meta_dict["rotation_deg"]
        v_dx[sl] = meta_dict["dx_m"]
        v_dy[sl] = meta_dict["dy_m"]
        for off in range(n_batch):
            idx_s = write_idx + off
            v_src[idx_s] = meta_dict["source_file"][off]
            v_real[idx_s] = meta_dict["source_real_path"][off]
            v_grp[idx_s] = meta_dict["group_id"][off]
            v_jlbl[idx_s] = meta_dict["jitter_label"][off]
            v_wf[idx_s] = meta_dict["wind_frame"][off]

    def _fin_nc(mean_c, std_c, min_c, max_c, aug_counts, cls_wts):
        v_cn = nc.createVariable("channel_names", str, ("channel",))
        v_cu = nc.createVariable("channel_units", str, ("channel",))
        for i_c, (cname, cunit) in enumerate(zip(channel_names, channel_units)):
            v_cn[i_c] = cname
            v_cu[i_c] = cunit
        nc.createVariable("channel_mean", "f4", ("channel",))[:] = mean_c
        nc.createVariable("channel_std", "f4", ("channel",))[:] = std_c
        nc.createVariable("channel_min", "f4", ("channel",))[:] = min_c
        nc.createVariable("channel_max", "f4", ("channel",))[:] = max_c
        v_clsn = nc.createVariable("class_names", str, ("class",))
        for i_cls, cls_name in enumerate(CLASS_NAMES):
            v_clsn[i_cls] = cls_name
        nc.createVariable("class_pixel_counts", "i8", ("class",))[:] = aug_counts
        nc.createVariable("class_weights", "f4", ("class",))[:] = cls_wts
        nc.description = "Augmented 640x640 supercell boundary segmentation dataset for UNet"
        nc.num_source_timesteps = num_source_timesteps
        nc.num_samples = n_samples
        nc.copies_per_source = copies_per_source
        nc.crop_size = crop_size
        nc.jitter_km = np.float32(jitter_km)
        nc.rotation_angles_deg = np.array(angles, dtype=np.float32)
        nc.normalization_applied = normalize_mode
        nc.dtype = x_dtype_name
        nc.class_mapping = "0=background, 1=LFCB, 2=FFCB, 3=RFGF"

    def _commit_nc():
        nc.close()
        os.replace(tmp_path, abs_out)

    def _cleanup_nc():
        try:
            nc.close()
        except Exception:
            pass
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "ds_x": v_x,
        "write_batch": _write_nc,
        "finalize": _fin_nc,
        "commit": _commit_nc,
        "cleanup": _cleanup_nc,
    }


def _meta_for_record(rec, n_per_rec, bpiv, bjlbl, bjdx, bjdy, brot):
    return {
        "pivot_yx": bpiv,
        "source_file": [rec["filename"]] * n_per_rec,
        "source_real_path": [rec["real_path"]] * n_per_rec,
        "group_id": [rec["group_id"]] * n_per_rec,
        "source_time_index": np.full(n_per_rec, rec["time_idx"], dtype=np.int32),
        "jitter_label": bjlbl,
        "jitter_dx_km": np.asarray(bjdx, dtype=np.float32),
        "jitter_dy_km": np.asarray(bjdy, dtype=np.float32),
        "rotation_deg": np.asarray(brot, dtype=np.float32),
        "dx_m": np.full(n_per_rec, rec["dx_m"], dtype=np.float32),
        "dy_m": np.full(n_per_rec, rec["dy_m"], dtype=np.float32),
        "wind_frame": [rec["wind_frame"]] * n_per_rec,
    }


def write_master_dataset(
    output_path,
    fmt,
    records,
    jitters,
    angles,
    channel_specs,
    crop_size,
    jitter_km,
    compression,
    normalize_mode,
    target_dtype,
):
    """Build HDF5, NetCDF4, or memmap-ready .npy master dataset atomically."""
    n_samples = len(records) * len(jitters) * len(angles)
    ctx = _create_writer_context(
        output_path=output_path,
        fmt=fmt,
        n_samples=n_samples,
        channel_specs=channel_specs,
        crop_size=crop_size,
        jitter_km=jitter_km,
        angles=angles,
        num_source_timesteps=len(records),
        copies_per_source=len(jitters) * len(angles),
        compression=compression,
        normalize_mode=normalize_mode,
        target_dtype=target_dtype,
    )

    def _write_rec_batch(write_idx, n_per_rec, rec, bx, by, bv, bpiv, bjlbl, bjdx, bjdy, brot):
        meta_d = _meta_for_record(rec, n_per_rec, bpiv, bjlbl, bjdx, bjdy, brot)
        ctx["write_batch"](write_idx, n_per_rec, meta_d, bx, by, bv)

    try:
        result = stream_augment_and_write(
            records, jitters, angles, channel_specs, crop_size, normalize_mode, target_dtype,
            {"ds_x": ctx["ds_x"], "write_batch": _write_rec_batch, "finalize": ctx["finalize"]},
        )
        ctx["commit"]()
        return result
    except Exception:
        ctx["cleanup"]()
        raise


def convert_from_master(master_path, output_path, fmt, compression, normalize_mode, target_dtype):
    """Stream-convert an existing master (.nc/.h5/.npy-dir) to another format/dtype/normalization."""
    src = _open_master_reader(master_path)
    try:
        n_samples = src["n_samples"]
        n_channels = src["n_channels"]
        crop_size = src["crop_size"]
        channel_specs = list(zip(src["channel_names"], src["channel_units"]))

        effective_norm = normalize_mode
        if src["norm_applied"] in ("zscore", "minmax"):
            if normalize_mode != "none" and normalize_mode != src["norm_applied"]:
                print(f"   [Warning] Source master is already '{src['norm_applied']}'-normalized; preserving existing values instead of applying '{normalize_mode}'.")
            else:
                print(f"   [Note] Source master is already '{src['norm_applied']}'-normalized; preserving existing values.")
            effective_norm = "none"
            out_norm_attr = src["norm_applied"]
        else:
            out_norm_attr = normalize_mode
        raw_gb = (n_samples * (n_channels * (2 if target_dtype == "float16" else 4) + 2) * crop_size * crop_size) / (1024.0 ** 3)

        print("============================================================")
        print(f"Source Master    : {master_path} ({n_samples} samples, norm={src['norm_applied']})")
        print(f"Target Output    : {output_path} (format={fmt}, dtype={target_dtype}, normalize={out_norm_attr})")
        print(f"X Tensor Shape   : ({n_samples}, {n_channels}, {crop_size}, {crop_size}) {target_dtype} (~{raw_gb:.2f} GiB uncompressed)")
        print("============================================================")

        need_stats = (
            src["channel_mean"] is None
            or src["channel_std"] is None
            or src["channel_min"] is None
            or src["channel_max"] is None
            or src["class_pixel_counts"] is None
        )
        if need_stats:
            stats = OnlineChannelStats(n_channels)
            chunk_n = min(32, n_samples)
            for start in range(0, n_samples, chunk_n):
                end = min(start + chunk_n, n_samples)
                stats.update_batch(src["ds_x"][start:end], src["ds_y"][start:end], src["ds_v"][start:end])
            mean_c, std_c, min_c, max_c, aug_counts, class_weights = stats.finalize()
        else:
            mean_c = np.asarray(src["channel_mean"], dtype=np.float32)
            std_c = np.asarray(src["channel_std"], dtype=np.float32)
            min_c = np.asarray(src["channel_min"], dtype=np.float32)
            max_c = np.asarray(src["channel_max"], dtype=np.float32)
            aug_counts = np.asarray(src["class_pixel_counts"], dtype=np.int64)
            class_weights = np.asarray(src["class_weights"], dtype=np.float32) if src["class_weights"] is not None else compute_class_weights(aug_counts)

        ctx = _create_writer_context(
            output_path=output_path,
            fmt=fmt,
            n_samples=n_samples,
            channel_specs=channel_specs,
            crop_size=crop_size,
            jitter_km=src["jitter_km"],
            angles=src["angles"],
            num_source_timesteps=src["num_source_timesteps"],
            copies_per_source=src["copies_per_source"],
            compression=compression,
            normalize_mode=out_norm_attr,
            target_dtype=target_dtype,
        )

        try:
            t0 = time.time()
            chunk_n = min(32, n_samples)
            out_np_dtype = np.float16 if target_dtype == "float16" else np.float32
            for start in range(0, n_samples, chunk_n):
                end = min(start + chunk_n, n_samples)
                sl = slice(start, end)
                bx = np.asarray(src["ds_x"][sl])
                if effective_norm in ("zscore", "minmax"):
                    bx = _normalize_batch(bx, effective_norm, mean_c, std_c, min_c, max_c, target_dtype)
                else:
                    bx = bx.astype(out_np_dtype, copy=False)
                by = np.asarray(src["ds_y"][sl], dtype=np.uint8)
                bv = np.asarray(src["ds_v"][sl], dtype=np.uint8)

                meta_d = {
                    "pivot_yx": src["pivot_yx"][sl],
                    "source_file": src["source_file"][sl],
                    "source_real_path": src["source_real_path"][sl],
                    "group_id": src["group_id"][sl],
                    "source_time_index": src["source_time_index"][sl],
                    "jitter_label": src["jitter_label"][sl],
                    "jitter_dx_km": src["jitter_dx_km"][sl],
                    "jitter_dy_km": src["jitter_dy_km"][sl],
                    "rotation_deg": src["rotation_deg"][sl],
                    "dx_m": src["dx_m"][sl],
                    "dy_m": src["dy_m"][sl],
                    "wind_frame": src["wind_frame"][sl],
                }
                ctx["write_batch"](start, end - start, meta_d, bx, by, bv)
                print(f"   Converted {end}/{n_samples} samples ({time.time() - t0:.1f}s)")

            ctx["finalize"](mean_c, std_c, min_c, max_c, aug_counts, class_weights)
            ctx["commit"]()
        except Exception:
            ctx["cleanup"]()
            raise

        return channel_specs, mean_c, std_c, aug_counts, class_weights
    finally:
        src["close"]()


def _path_size_gib(path):
    if os.path.isdir(path):
        total = sum(
            os.path.getsize(os.path.join(root, fname))
            for root, _, fnames in os.walk(path)
            for fname in fnames
        )
        return total / (1024.0 ** 3)
    return os.path.getsize(path) / (1024.0 ** 3)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Augment labeled 800x800 supercell buffer NetCDFs (crop 640x640, 11 km jitters, rotations) into one UNet master file."
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing linked labeled *_buffer.nc files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--from-master",
        default=None,
        help="Convert an existing master dataset (.nc, .h5, or npy dir) directly instead of re-augmenting raw files.",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output master file (for h5/nc) or directory (for npy; default: <input-dir>/unet_master_dataset_npy).",
    )
    parser.add_argument(
        "--format",
        choices=("h5", "nc", "npy"),
        default="h5",
        help="Master format: 'h5' (HDF5, default), 'nc' (NetCDF4), or 'npy' (memmap-ready X.npy/y.npy dir).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Floating-point dtype for X (default: float32; float16 halves disk/RAM and auto-enables zscore).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=DEFAULT_CROP_SIZE,
        help=f"Output square crop size in grid points (default: {DEFAULT_CROP_SIZE}).",
    )
    parser.add_argument(
        "--jitter-km",
        type=float,
        default=DEFAULT_JITTER_KM,
        help=f"Cardinal storm-center shift distance in km (default: {DEFAULT_JITTER_KM}).",
    )
    parser.add_argument(
        "--angles",
        default=",".join(f"{a:g}" for a in DEFAULT_ANGLES),
        help="Comma-separated rotation angles in degrees around storm center (default: 15,-30).",
    )
    parser.add_argument(
        "--include-unrotated",
        action="store_true",
        help="Prepend 0 degrees to rotation angles (15 copies/timestep instead of 10 with default angles).",
    )
    parser.add_argument(
        "--normalize",
        choices=("none", "zscore", "minmax"),
        default=None,
        help="'none' saves raw channels + stats (default for float32); 'zscore' (default for float16) standardizes mean=0/std=1; 'minmax' scales to [0, 1].",
    )
    parser.add_argument(
        "--compression",
        choices=("lzf", "gzip", "none"),
        default="lzf",
        help="HDF5 chunk compression (default: lzf; ignored for --format nc or npy).",
    )
    parser.add_argument(
        "--skip-unlabeled",
        action="store_true",
        help="Skip timesteps whose BOUNDARY_MASK contains zero labeled pixels.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect source files, label counts, and estimated master shape without writing.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.format == "nc" and args.dtype == "float16":
        sys.exit(
            "Error: NetCDF4 (--format nc) does not support float16. "
            "Use '--format npy --dtype float16' or '--format h5 --dtype float16'."
        )

    if args.normalize is None:
        if args.dtype == "float16":
            normalize_mode = "zscore"
            print("[Note] --dtype float16 auto-enabled '--normalize zscore' to preserve ~0.001 K temperature precision.")
        else:
            normalize_mode = "none"
    else:
        normalize_mode = args.normalize
        if args.dtype == "float16" and normalize_mode == "none":
            print("[Warning] Using '--dtype float16 --normalize none' quantizes ~300 K fields (THETA_RHO/TD) to 0.25 K steps.")

    if args.output:
        output_path = args.output
    elif args.format == "npy":
        base_dir = os.path.dirname(os.path.abspath(args.from_master)) if args.from_master else args.input_dir
        output_path = os.path.join(base_dir, f"{DEFAULT_OUTPUT_STEM}_npy")
    else:
        base_dir = os.path.dirname(os.path.abspath(args.from_master)) if args.from_master else args.input_dir
        output_path = os.path.join(base_dir, f"{DEFAULT_OUTPUT_STEM}.{args.format}")

    if args.from_master:
        if args.dry_run:
            src = _open_master_reader(args.from_master)
            try:
                print(f"[Dry Run] Source master: {args.from_master} ({src['n_samples']} samples, norm={src['norm_applied']})")
                print(f"[Dry Run] Target output: {output_path} (format={args.format}, dtype={args.dtype}, normalize={normalize_mode})")
            finally:
                src["close"]()
            return

        t0 = time.time()
        channel_specs, mean_c, std_c, aug_counts, class_weights = convert_from_master(
            master_path=args.from_master,
            output_path=output_path,
            fmt=args.format,
            compression=args.compression,
            normalize_mode=normalize_mode,
            target_dtype=args.dtype,
        )
        size_gib = _path_size_gib(output_path)
        print("============================================================")
        print(f"Saved master output: {output_path} ({size_gib:.3f} GiB) in {time.time() - t0:.1f}s")
        for (cname, cunit), m_val, s_val in zip(channel_specs, mean_c, std_c):
            print(f"  {cname:16s} ({cunit:8s}): mean={m_val:9.3f}, std={s_val:8.3f}")
        print(f"Aug class pixels   : bg={aug_counts[0]}, LFCB={aug_counts[1]}, FFCB={aug_counts[2]}, RFGF={aug_counts[3]}")
        print(f"Class weights      : {np.round(class_weights, 4).tolist()}")
        print("============================================================")
        return

    angles = [float(tok.strip()) for tok in args.angles.split(",") if tok.strip()]
    if args.include_unrotated and not any(abs(a) < 1e-6 for a in angles):
        angles = [0.0] + angles
    if not angles:
        sys.exit("Error: Rotation angle list cannot be empty.")

    jitters = build_jitter_specs(args.jitter_km)
    channel_specs = list(BASE_CHANNELS)

    files = discover_input_files(args.input_dir, exclude_paths=[output_path])
    if not files:
        sys.exit(f"Error: No input .nc files found in '{args.input_dir}'.")

    req_base = [c[0] for c in BASE_CHANNELS]
    records, wind_frames, src_class_counts, unlabeled_warns = inspect_source_files(
        files, req_base, args.crop_size, args.skip_unlabeled
    )
    if not records:
        sys.exit("Error: No valid source timesteps found to augment.")

    n_copies = len(jitters) * len(angles)
    n_samples = len(records) * n_copies
    n_channels = len(channel_specs)
    bytes_per_x = 2 if args.dtype == "float16" else 4
    raw_gb = (n_samples * (n_channels * bytes_per_x + 2) * args.crop_size * args.crop_size) / (1024.0 ** 3)

    print("============================================================")
    print(f"Input Dir        : {args.input_dir} ({len(files)} file(s), {len(records)} timestep(s))")
    print(f"Master Output    : {output_path} (format={args.format}, dtype={args.dtype}, normalize={normalize_mode})")
    print(f"Jitters ({len(jitters)})      : " + ", ".join(f"{j[0]}({j[1]:+g},{j[2]:+g} km)" for j in jitters))
    print(f"Rotations ({len(angles)})    : " + ", ".join(f"{a:+g} deg" for a in angles))
    print(f"Aug Copies/Time  : {n_copies} -> Total Samples: {n_samples}")
    print(f"X Tensor Shape   : ({n_samples}, {n_channels}, {args.crop_size}, {args.crop_size}) {args.dtype} (~{raw_gb:.2f} GiB uncompressed)")
    print(f"y Tensor Shape   : ({n_samples}, {args.crop_size}, {args.crop_size}) uint8")
    print(f"Channels ({n_channels})     : {', '.join(c[0] for c in channel_specs)}")
    print(f"Source Labels    : LFCB={src_class_counts[1]}, FFCB={src_class_counts[2]}, RFGF={src_class_counts[3]}, bg={src_class_counts[0]}")
    if len(wind_frames) > 1:
        print(f"[Warning] Mixed WIND_FRAME attributes detected across files: {sorted(wind_frames)}")
    else:
        print(f"Wind Frame       : {next(iter(wind_frames))}")
    if unlabeled_warns:
        print(f"[Warning] {unlabeled_warns} timestep(s) had 0 labeled boundary pixels.")
    print("============================================================")

    if args.dry_run:
        return

    t0 = time.time()
    mean_c, std_c, aug_counts, class_weights = write_master_dataset(
        output_path=output_path,
        fmt=args.format,
        records=records,
        jitters=jitters,
        angles=angles,
        channel_specs=channel_specs,
        crop_size=args.crop_size,
        jitter_km=args.jitter_km,
        compression=args.compression,
        normalize_mode=normalize_mode,
        target_dtype=args.dtype,
    )

    size_gib = _path_size_gib(output_path)
    print("============================================================")
    print(f"Saved master output: {output_path} ({size_gib:.3f} GiB) in {time.time() - t0:.1f}s")
    print("Channel stats    :")
    for (cname, cunit), m_val, s_val in zip(channel_specs, mean_c, std_c):
        print(f"  {cname:16s} ({cunit:8s}): mean={m_val:9.3f}, std={s_val:8.3f}")
    print(f"Aug class pixels : bg={aug_counts[0]}, LFCB={aug_counts[1]}, FFCB={aug_counts[2]}, RFGF={aug_counts[3]}")
    print(f"Class weights    : {np.round(class_weights, 4).tolist()}")
    print("============================================================")


if __name__ == "__main__":
    main()
