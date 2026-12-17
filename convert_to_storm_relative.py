#!/usr/bin/env python3
"""
Convert 100-m AGL winds (U_100M, V_100M) in prepared 800x800 buffer NetCDF files
in the current directory (or an explicit directory) to storm-relative winds using storm_track.csv.

For the directory's tracked buffer sequence, the first valid tracked buffer file has no
prior time step to form a backward storm-motion vector and is left unchanged; for every
subsequent tracked file t >= 1:
    u_storm = (ci[t] - ci[t - 1]) * dx_m / dt_sec
    v_storm = (cj[t] - cj[t - 1]) * dy_m / dt_sec
    U_100M  = U_100M - u_storm
    V_100M  = V_100M - v_storm

Usage examples:
  # Run directly inside a directory containing *_buffer.nc and storm_track.csv (in-place):
  cd /unsa1/jdegraw/Forecast_Results/AIRVL_20241023/cycle18/ml_buffers/m02
  python /unsa1/jdegraw/Forecast_Results/ml_scripts/convert_to_storm_relative.py

  # Preview storm motion vectors without modifying any NetCDF files:
  python /unsa1/jdegraw/Forecast_Results/ml_scripts/convert_to_storm_relative.py --dry-run

  # Point to another directory or a custom track CSV / separate output directory:
  python /unsa1/jdegraw/Forecast_Results/ml_scripts/convert_to_storm_relative.py /path/to/m02 -o /path/to/sr_m02
  python /unsa1/jdegraw/Forecast_Results/ml_scripts/convert_to_storm_relative.py --revert
"""

import argparse
import csv
import os
import re
import shutil
import sys
from datetime import datetime

import numpy as np
import xarray as xr


def parse_datetime_from_str(text):
    """Parse a timestamp from a WRF time_str or filename."""
    if not text:
        return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})[:_](\d{2})[:_](\d{2})", text)
    if m:
        return datetime(*map(int, m.groups()))
    m = re.search(r"(?<!\d)(\d{8})[_](\d{6})(?!\d)", text)
    if m:
        return datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%Y%m%d_%H%M%S")
    m = re.search(r"(?<!\d)(\d{6})[_](\d{6})(?!\d)", text)
    if m:
        return datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%y%m%d_%H%M%S")
    return None


def _parse_row_time(row):
    """Return ('datetime', datetime) or ('seconds', float) for a storm_track.csv row."""
    for field in (row.get("time_str", ""), row.get("filename", ""), row.get("source_file", "")):
        dt = parse_datetime_from_str(field)
        if dt is not None:
            return ("datetime", dt)
    raw_t = (row.get("time_str") or "").strip()
    if raw_t:
        try:
            return ("seconds", float(raw_t))
        except ValueError:
            pass
    return (None, None)


def _compute_dt_sec(prev_row, curr_row, dt_override=None):
    """Compute elapsed seconds between two storm_track.csv rows."""
    if dt_override is not None:
        return float(dt_override)
    k0, t0 = _parse_row_time(prev_row)
    k1, t1 = _parse_row_time(curr_row)
    if k0 is None or k0 != k1:
        raise ValueError(
            f"Could not determine time step between '{prev_row.get('filename')}' "
            f"({prev_row.get('time_str')}) and '{curr_row.get('filename')}' ({curr_row.get('time_str')}). "
            "Pass --dt SECONDS explicitly."
        )
    if k0 == "datetime":
        return float((t1 - t0).total_seconds())
    return float(t1 - t0)


def _open_nc_dataset(path):
    """Open NetCDF4 buffer file cleanly without lazy in-dataset array caching."""
    try:
        return xr.open_dataset(path, decode_times=False, cache=False, engine="netcdf4")
    except Exception:
        return xr.open_dataset(path, decode_times=False, cache=False)


def _source_to_buffer_name(row):
    """Map storm_track.csv filename/source_file to submit_experiment.sh *_buffer.nc name."""
    base = (row.get("filename") or "").strip()
    if not base:
        base = os.path.basename((row.get("source_file") or "").strip())
    if not base:
        raise ValueError(f"Track CSV row is missing filename and source_file: {row}")
    stem = base[:-3] if base.endswith(".nc") else base
    return f"{stem}_buffer.nc"


def _build_save_encoding(ds_in, ds_out):
    """Preserve existing NetCDF compression and dtype settings when rewriting buffer files."""
    encoding = {}
    keep_keys = ("dtype", "zlib", "complevel", "shuffle", "fletcher32", "least_significant_digit", "_FillValue")
    for var_name in ds_out.data_vars:
        src_enc = dict(ds_in[var_name].encoding) if var_name in ds_in else {}
        enc = {k: src_enc[k] for k in keep_keys if k in src_enc and src_enc[k] is not None}
        if "zlib" not in enc:
            enc["zlib"] = True
            enc["complevel"] = 1
        if var_name in ("U_100M", "V_100M"):
            enc.setdefault("dtype", "f4")
            enc.setdefault("shuffle", True)
            enc.setdefault("least_significant_digit", 3)
        encoding[var_name] = enc
    return encoding


def _read_valid_track_rows(track_csv):
    """Load non-empty storm_track.csv rows in chronological order."""
    with open(track_csv, "r", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row.get("status") != "skipped_empty"]
    if not rows:
        return []

    parsed = [_parse_row_time(r) for r in rows]
    kinds = {k for k, _ in parsed}
    if len(kinds) == 1 and None not in kinds:
        rows_with_time = sorted(zip(rows, [t for _, t in parsed], range(len(rows))), key=lambda item: (item[1], item[2]))
        return [item[0] for item in rows_with_time]
    return rows


def _atomic_write_dataset(ds_in, ds_out, dst_path):
    """Write NetCDF4 output via temp file + atomic os.replace."""
    parent = os.path.dirname(dst_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dst_path}.tmp.{os.getpid()}"
    encoding = _build_save_encoding(ds_in, ds_out)
    try:
        ds_out.to_netcdf(tmp_path, encoding=encoding, format="NETCDF4", unlimited_dims=["Time"])
        os.replace(tmp_path, dst_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def process_directory(
    target_dir,
    track_csv=None,
    out_dir=None,
    dry_run=False,
    revert=False,
    dt_override=None,
    strict=False,
):
    """Convert U_100M and V_100M to storm-relative winds for all tracked files except the first."""
    target_dir = os.path.abspath(target_dir)
    if not os.path.isdir(target_dir):
        raise NotADirectoryError(f"Directory not found: {target_dir}")

    track_csv = os.path.abspath(track_csv) if track_csv else os.path.join(target_dir, "storm_track.csv")
    if not os.path.isfile(track_csv):
        raise FileNotFoundError(
            f"Missing storm_track.csv at '{track_csv}'. Run inside the directory containing *_buffer.nc and storm_track.csv, or pass -t / --track-file."
        )

    valid_rows = _read_valid_track_rows(track_csv)
    if not valid_rows:
        print(f"[{target_dir}] No non-empty rows in {track_csv}; nothing to do.")
        return {"converted": 0, "skipped_first": 0, "skipped_already": 0, "missing": 0, "reverted": 0}

    def _dest_path(buf_name):
        return os.path.join(out_dir, buf_name) if out_dir else os.path.join(target_dir, buf_name)

    stats = {"converted": 0, "skipped_first": 0, "skipped_already": 0, "missing": 0, "reverted": 0}
    print(f"=== {target_dir} ({len(valid_rows)} tracked timesteps) ===")

    # First valid tracked file has no previous centroid; leave untouched (or copy if writing to --out-dir).
    first_buf_name = _source_to_buffer_name(valid_rows[0])
    first_src = os.path.join(target_dir, first_buf_name)
    first_dst = _dest_path(first_buf_name)
    if os.path.isfile(first_src):
        if out_dir and os.path.abspath(first_src) != os.path.abspath(first_dst) and not dry_run:
            os.makedirs(os.path.dirname(first_dst), exist_ok=True)
            shutil.copy2(first_src, first_dst)
            print(f"  [SKIP first -> copied] {first_buf_name} (ground-relative retained)")
        else:
            print(f"  [SKIP first] {first_buf_name} (no prior track step; left unchanged)")
        stats["skipped_first"] += 1
    else:
        print(f"  [SKIP first (missing)] {first_buf_name}")
        stats["missing"] += 1

    for idx in range(1, len(valid_rows)):
        prev_row = valid_rows[idx - 1]
        row = valid_rows[idx]
        buf_name = _source_to_buffer_name(row)
        src_path = os.path.join(target_dir, buf_name)
        dst_path = _dest_path(buf_name)

        if not os.path.isfile(src_path):
            msg = f"Missing buffer file: {src_path}"
            if strict:
                raise FileNotFoundError(msg)
            print(f"  [MISSING] {buf_name}")
            stats["missing"] += 1
            continue

        dt_sec = _compute_dt_sec(prev_row, row, dt_override=dt_override)
        if dt_sec <= 0.0:
            raise ValueError(
                f"Non-positive dt={dt_sec}s between '{prev_row.get('filename')}' and '{row.get('filename')}'."
            )

        with _open_nc_dataset(src_path) as ds_raw:
            for req in ("U_100M", "V_100M"):
                if req not in ds_raw.data_vars:
                    raise KeyError(
                        f"{src_path} is missing variable '{req}' (found: {list(ds_raw.data_vars)})."
                    )
            dx_m = float(row["dx_m"]) if row.get("dx_m") not in (None, "", "0") else float(ds_raw.attrs["NATIVE_DX_M"])
            dy_m = float(row["dy_m"]) if row.get("dy_m") not in (None, "", "0") else float(ds_raw.attrs["NATIVE_DY_M"])
            ds_in = ds_raw.load()

        wind_frame = str(ds_in.attrs.get("WIND_FRAME", "ground_relative"))
        u_storm = ((float(row["ci"]) - float(prev_row["ci"])) * dx_m) / dt_sec
        v_storm = ((float(row["cj"]) - float(prev_row["cj"])) * dy_m) / dt_sec

        if revert:
            if wind_frame != "storm_relative":
                print(f"  [SKIP already ground-relative] {buf_name}")
                stats["skipped_already"] += 1
                continue
            if "STORM_MOTION_U_MS" not in ds_in.attrs or "STORM_MOTION_V_MS" not in ds_in.attrs:
                raise KeyError(f"{src_path} is marked storm_relative but lacks STORM_MOTION_U_MS/V_MS attributes.")
            u_add = np.float32(ds_in.attrs["STORM_MOTION_U_MS"])
            v_add = np.float32(ds_in.attrs["STORM_MOTION_V_MS"])
            print(f"  [REVERT] {buf_name}: +u_storm={float(u_add):+.3f}, +v_storm={float(v_add):+.3f} m/s")
            if dry_run:
                stats["reverted"] += 1
                continue

            ds_out = ds_in.copy(deep=True)
            ds_out["U_100M"] = (
                ds_in["U_100M"].dims,
                ds_in["U_100M"].to_numpy().astype(np.float32) + u_add,
                {**ds_in["U_100M"].attrs, "description": "100-m AGL U-wind component"},
            )
            ds_out["V_100M"] = (
                ds_in["V_100M"].dims,
                ds_in["V_100M"].to_numpy().astype(np.float32) + v_add,
                {**ds_in["V_100M"].attrs, "description": "100-m AGL V-wind component"},
            )
            for attr_key in ("WIND_FRAME", "STORM_MOTION_U_MS", "STORM_MOTION_V_MS", "STORM_MOTION_DT_S", "STORM_MOTION_PREV_FILE"):
                ds_out.attrs.pop(attr_key, None)
            _atomic_write_dataset(ds_in, ds_out, dst_path)
            stats["reverted"] += 1
            continue

        if wind_frame == "storm_relative":
            print(f"  [SKIP already storm-relative] {buf_name}")
            stats["skipped_already"] += 1
            continue

        print(
            f"  [SR] {buf_name}: di={float(row['ci']) - float(prev_row['ci']):+.0f}, "
            f"dj={float(row['cj']) - float(prev_row['cj']):+.0f}, dt={dt_sec:.0f}s -> "
            f"u_storm={u_storm:+.3f}, v_storm={v_storm:+.3f} m/s"
        )
        if dry_run:
            stats["converted"] += 1
            continue

        ds_out = ds_in.copy(deep=True)
        ds_out["U_100M"] = (
            ds_in["U_100M"].dims,
            ds_in["U_100M"].to_numpy().astype(np.float32) - np.float32(u_storm),
            {**ds_in["U_100M"].attrs, "description": "100-m AGL storm-relative U-wind component"},
        )
        ds_out["V_100M"] = (
            ds_in["V_100M"].dims,
            ds_in["V_100M"].to_numpy().astype(np.float32) - np.float32(v_storm),
            {**ds_in["V_100M"].attrs, "description": "100-m AGL storm-relative V-wind component"},
        )
        ds_out.attrs["WIND_FRAME"] = "storm_relative"
        ds_out.attrs["STORM_MOTION_U_MS"] = np.float32(u_storm)
        ds_out.attrs["STORM_MOTION_V_MS"] = np.float32(v_storm)
        ds_out.attrs["STORM_MOTION_DT_S"] = np.float32(dt_sec)
        ds_out.attrs["STORM_MOTION_PREV_FILE"] = prev_row.get("filename", "")
        _atomic_write_dataset(ds_in, ds_out, dst_path)
        stats["converted"] += 1

    return stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert U_100M and V_100M in *_buffer.nc files in the current directory (except the first) to storm-relative winds using storm_track.csv."
    )
    parser.add_argument("target_dir", nargs="?", default=".", help="Directory containing *_buffer.nc and storm_track.csv (default: current directory).")
    parser.add_argument("-t", "--track-file", default=None, help="Path to storm_track.csv (default: <target_dir>/storm_track.csv).")
    parser.add_argument("-o", "--out-dir", default=None, help="Optional separate output directory instead of editing in-place.")
    parser.add_argument("--dt", type=float, default=None, help="Optional fixed time step (seconds) if timestamps cannot be parsed.")
    parser.add_argument("--revert", action="store_true", help="Revert storm-relative buffers back to ground-relative using saved STORM_MOTION attributes.")
    parser.add_argument("--strict", action="store_true", help="Fail if any tracked buffer file is missing on disk.")
    parser.add_argument("--dry-run", action="store_true", help="Print storm-motion vectors without writing files.")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        stats = process_directory(
            target_dir=args.target_dir,
            track_csv=args.track_file,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
            revert=args.revert,
            dt_override=args.dt,
            strict=args.strict,
        )
    except Exception as exc:
        sys.exit(f"Error: {exc}")

    mode_tag = "[Dry Run] " if args.dry_run else ""
    print(
        f"{mode_tag}Summary: converted={stats['converted']}, reverted={stats['reverted']}, "
        f"skipped_first={stats['skipped_first']}, skipped_already={stats['skipped_already']}, missing={stats['missing']}"
    )


if __name__ == "__main__":
    main()
