#!/usr/bin/env python3
"""
Extracts an 800x800 unrotated storm-centered buffer from WRF or CM1, interpolates
near-surface thermodynamic and kinematic fields to 100 m AGL (avoiding WRF surface-layer 
land-use tile artifacts), opens an interactive X11 Matplotlib window showing:
  - 100-m AGL Density Potential Temperature (THETA_RHO)
  - |Grad_h(THETA_RHO)| (K / km)
  - 100-m AGL Horizontal Wind Convergence (-div_h(V), 10^-3 s^-1)
  - 1-km AGL Reflectivity contours & 100-m AGL Wind Vectors
and lets the user draw LFCB (1), FFCB (2), and RFGF (3) directly into BOUNDARY_MASK.

Usage:
  1. Crop raw WRF/CM1 file + open interactive X11 labeling GUI:
     python prepare_and_label_wrf_cm1.py [source_wrfout_or_cm1] [output_buffer.nc]

  2. Crop in batch mode WITHOUT opening X11 GUI (label later):
     python prepare_and_label_wrf_cm1.py [source_wrfout_or_cm1] [output_buffer.nc] --no-gui

  3. Pass 1 storm tracking only across chronological files -> storm_track.csv:
     python prepare_and_label_wrf_cm1.py --track-only --track-file storm_track.csv [--resume] [files...]

  4. Pass 2 crop using pre-computed storm_track.csv lookup table:
     python prepare_and_label_wrf_cm1.py [source_wrfout_or_cm1] [output_buffer.nc] --no-gui --track-file storm_track.csv

  5. Open/edit labels on an EXISTING 800x800 buffer file:
     python prepare_and_label_wrf_cm1.py --label-only [existing_buffer.nc]
"""

import argparse
import csv
import os
import re
import sys
import time
from collections import namedtuple
from datetime import datetime

os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import netCDF4
import numpy as np
import xarray as xr

# Configure Matplotlib to use an X11-compatible interactive backend
import matplotlib
if os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    for backend in ["TkAgg", "Qt5Agg", "GTK3Agg"]:
        try:
            matplotlib.use(backend, force=True)
            break
        except Exception:
            continue
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.widgets import Button

# Prevent Matplotlib default toolbar shortcuts (e.g. 'c'=back, 's'=save, 'q'=quit)
# from hijacking GUI annotation hotkeys.
_RESERVED_KEYS = {
    "1", "2", "3", "b", "v", "u", "c", "s", "q",
    "+", "=", "-", "_", "[", "]", "bracketleft", "bracketright",
    "enter", "return", "space", " ",
}
for _k, _v in list(matplotlib.rcParams.items()):
    if _k.startswith("keymap.") and isinstance(_v, list):
        matplotlib.rcParams[_k] = [key for key in _v if str(key).lower() not in _RESERVED_KEYS]

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

#-----------------------------------------------------------------------------------#
#  Buffer, AGL Target Heights, Storm-Centering & GUI Settings                       #
#-----------------------------------------------------------------------------------#
BUFFER_NX = 800
BUFFER_NY = 800

BUFFER_PIVOT_IX = 300
BUFFER_PIVOT_JY = 300

# Target AGL heights (meters)
NEAR_SFC_AGL_M = 100.0   # 100 m AGL for THETA_RHO, TD, U, V (avoids k=0 land-use blocks)
RADAR_UPDRAFT_AGL_M = 1000.0  # 1 km AGL for REFL_1KM and updraft centroid detection

# Number of lowest model levels to load when interpolating to 100 m AGL
# (100 m AGL is always well below k=12 in standard 50-level WRF/CM1 grids)
K_MAX_100M = 12

W_THRESH = 5.0
SEARCH_RADIUS_KM = 15.0
DEFAULT_TRACK_RADIUS_KM = 15.0
DEFAULT_MIN_TRACK_W = 2.0
DEFAULT_AZ_SHEAR_FILE = "az_shear_center_ij.txt"
DEFAULT_AZ_SHEAR_MAX_DT_SEC = 900.0

TRACK_CSV_FIELDS = [
    "source_file", "filename", "time_str", "model_type",
    "nx", "ny", "dx_m", "dy_m",
    "prev_cj", "prev_ci", "cj", "ci",
    "sy", "ey", "sx", "ex", "piv_j", "piv_i",
    "w_peak", "status",
]

DEFAULT_BRUSH_RADIUS_PX = 3
QUIVER_STRIDE = 20

# Light smoothing sigma (in pixels) applied ONLY to GUI |grad(THETA_RHO)|
DIAG_SMOOTH_SIGMA = 1.5
# Stronger smoothing + centered finite-difference half-width (grid points) for GUI convergence
# so small-scale BL turbulence is suppressed while storm-scale boundaries remain crisp
CONV_SMOOTH_SIGMA = 4.5
CONV_DERIV_DELTA = 3
CONV_PRESETS = [
    (0.0, 1),  # Raw (unsmoothed)
    (1.5, 1),  # Fine
    (3.0, 2),  # Light
    (4.5, 3),  # Balanced default
    (6.5, 4),  # Heavy
    (9.0, 5),  # Very smooth
]

CLEVEL = 1
encode_settings = namedtuple("encode_settings", ["precision", "dtype", "zlib", "complevel"])
refl_settings = encode_settings(precision=2, dtype='f4', zlib=True, complevel=CLEVEL)
wind_settings = encode_settings(precision=3, dtype='f4', zlib=True, complevel=CLEVEL)
t_settings    = encode_settings(precision=3, dtype='f4', zlib=True, complevel=CLEVEL)

#-----------------------------------------------------------------------------------#
#  Lightweight 2D Gaussian Smoother & Stencil Diff (GUI Diagnostics Only)           #
#-----------------------------------------------------------------------------------#
def smooth_2d_gaussian(arr2d, sigma=1.5):
    """Apply a fast separable 2D Gaussian filter with edge padding for GUI derivative display."""
    arr = arr2d.astype(np.float32, copy=False)
    if sigma <= 0.0:
        return arr.copy() if arr is arr2d else arr
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / np.float32(sigma)) ** 2)
    kernel /= np.sum(kernel)

    ny, nx = arr.shape
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode='edge')
    tmp = np.zeros((ny, nx), dtype=np.float32)
    for idx, w in enumerate(kernel):
        tmp += w * pad_x[:, idx:idx + nx]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode='edge')
    out = np.zeros((ny, nx), dtype=np.float32)
    for idx, w in enumerate(kernel):
        out += w * pad_y[idx:idx + ny, :]
    return out


def _centered_diff_2d(arr2d, spacing_m, axis, delta=1):
    """Centered finite difference across +/-delta grid points (np.gradient when delta=1)."""
    arr = arr2d.astype(np.float32, copy=False)
    max_d = max(1, (arr.shape[axis] - 1) // 2)
    delta = min(max(1, int(delta)), max_d)
    if delta == 1:
        return np.gradient(arr, np.float32(spacing_m), axis=axis).astype(np.float32, copy=False)
    pad_width = ((delta, delta), (0, 0)) if axis == 0 else ((0, 0), (delta, delta))
    padded = np.pad(arr, pad_width, mode='edge')
    denom = np.float32(2.0 * delta * spacing_m)
    if axis == 0:
        return ((padded[2 * delta:, :] - padded[:-2 * delta, :]) / denom).astype(np.float32, copy=False)
    return ((padded[:, 2 * delta:] - padded[:, :-2 * delta]) / denom).astype(np.float32, copy=False)

#-----------------------------------------------------------------------------------#
#  Fast Numba Kernels (AGL Vertical Interpolation & Column-Max Reflectivity)        #
#-----------------------------------------------------------------------------------#
if HAS_NUMBA:
    @njit(parallel=True, fastmath=True)
    def _interp_3d_to_agl_numba(var3d, z_agl, target_z):
        """Linearly interpolates a 4D (Time, Z, Y, X) field to target_z (m AGL)."""
        nt, nz, ny, nx = var3d.shape
        out = np.empty((nt, ny, nx), dtype=np.float32)
        t_z = np.float32(target_z)

        for t in range(nt):
            for j in prange(ny):
                for i in range(nx):
                    if z_agl[t, 0, j, i] >= t_z:
                        out[t, j, i] = var3d[t, 0, j, i]
                    elif z_agl[t, nz - 1, j, i] <= t_z:
                        out[t, j, i] = var3d[t, nz - 1, j, i]
                    else:
                        for k in range(nz - 1):
                            z0 = z_agl[t, k, j, i]
                            z1 = z_agl[t, k + 1, j, i]
                            if z0 <= t_z <= z1:
                                weight = (t_z - z0) / (z1 - z0 + np.float32(1e-6))
                                out[t, j, i] = var3d[t, k, j, i] + weight * (var3d[t, k + 1, j, i] - var3d[t, k, j, i])
                                break
        return out

    @njit(parallel=True, fastmath=True)
    def _interp_and_colmax_numba(refl3d, z_agl, target_z):
        """Computes both 1-km AGL reflectivity and column-max reflectivity in a single pass."""
        nt, nz, ny, nx = refl3d.shape
        refl_1km = np.empty((nt, ny, nx), dtype=np.float32)
        refd_max = np.empty((nt, ny, nx), dtype=np.float32)
        t_z = np.float32(target_z)

        for t in range(nt):
            for j in prange(ny):
                for i in range(nx):
                    c_max = refl3d[t, 0, j, i]
                    for k in range(1, nz):
                        val = refl3d[t, k, j, i]
                        if val > c_max:
                            c_max = val
                    refd_max[t, j, i] = c_max

                    if z_agl[t, 0, j, i] >= t_z:
                        refl_1km[t, j, i] = refl3d[t, 0, j, i]
                    elif z_agl[t, nz - 1, j, i] <= t_z:
                        refl_1km[t, j, i] = refl3d[t, nz - 1, j, i]
                    else:
                        for k in range(nz - 1):
                            z0 = z_agl[t, k, j, i]
                            z1 = z_agl[t, k + 1, j, i]
                            if z0 <= t_z <= z1:
                                weight = (t_z - z0) / (z1 - z0 + np.float32(1e-6))
                                refl_1km[t, j, i] = refl3d[t, k, j, i] + weight * (refl3d[t, k + 1, j, i] - refl3d[t, k, j, i])
                                break
        return refl_1km, refd_max


def interp_to_agl(var3d, z_agl, target_z):
    """Interpolates a 4D (Time, Z, Y, X) array to target_z (meters AGL)."""
    if HAS_NUMBA:
        return _interp_3d_to_agl_numba(var3d, z_agl, target_z)

    above = z_agl >= target_z
    k_upper = np.argmax(above, axis=1)
    k_lower = np.clip(k_upper - 1, 0, z_agl.shape[1] - 1)

    t_idx = np.arange(var3d.shape[0])[:, None, None]
    y_idx = np.arange(var3d.shape[2])[None, :, None]
    x_idx = np.arange(var3d.shape[3])[None, None, :]

    z0 = z_agl[t_idx, k_lower, y_idx, x_idx]
    z1 = z_agl[t_idx, k_upper, y_idx, x_idx]
    v0 = var3d[t_idx, k_lower, y_idx, x_idx]
    v1 = var3d[t_idx, k_upper, y_idx, x_idx]

    dz = np.where(np.abs(z1 - z0) < 1e-5, 1.0, z1 - z0)
    weight = np.clip((target_z - z0) / dz, 0.0, 1.0)
    return (v0 + weight * (v1 - v0)).astype(np.float32)

#-----------------------------------------------------------------------------------#
#  Interactive X11 Boundary Drawing Tool                                            #
#-----------------------------------------------------------------------------------#
def rasterize_polyline_onto_mask(mask_2d, points, class_id, radius_px):
    """Rasterizes a list of (x, y) vertices into a 2D integer mask with radius `radius_px`."""
    if len(points) == 0:
        return
    ny, nx = mask_2d.shape
    r_sq = radius_px ** 2

    dy_off, dx_off = np.meshgrid(
        np.arange(-radius_px, radius_px + 1),
        np.arange(-radius_px, radius_px + 1),
        indexing='ij'
    )
    circle_mask = (dy_off ** 2 + dx_off ** 2) <= r_sq
    off_y = dy_off[circle_mask]
    off_x = dx_off[circle_mask]

    if len(points) == 1:
        px, py = int(round(points[0][0])), int(round(points[0][1]))
        yy = np.clip(py + off_y, 0, ny - 1)
        xx = np.clip(px + off_x, 0, nx - 1)
        mask_2d[yy, xx] = class_id
        return

    for k in range(len(points) - 1):
        x0, y0 = points[k]
        x1, y1 = points[k + 1]
        dist = max(1, int(np.hypot(x1 - x0, y1 - y0) * 2.0))
        xs = np.linspace(x0, x1, dist)
        ys = np.linspace(y0, y1, dist)
        for x_val, y_val in zip(xs, ys):
            px, py = int(round(x_val)), int(round(y_val))
            yy = np.clip(py + off_y, 0, ny - 1)
            xx = np.clip(px + off_x, 0, nx - 1)
            mask_2d[yy, xx] = class_id


def _open_nc_dataset(path):
    """Open WRF, CM1, or buffer NetCDF files reliably regardless of file extension."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"NetCDF file not found: {path}"
        )
    try:
        return xr.open_dataset(path, decode_times=False, cache=False, engine="netcdf4")
    except Exception:
        return xr.open_dataset(path, decode_times=False, cache=False)


def _read_var_slice(ds, var_name, slices=(), dtype=np.float32):
    """Slice a lazy variable before reading so full-domain arrays stay out of memory."""
    da = ds[var_name]
    if slices != () and slices is not None:
        da = da[slices]
    return np.ascontiguousarray(da.to_numpy(), dtype=dtype)


def _build_buffer_encoding():
    """Return NetCDF4 zlib compression encoding for 800x800 prepared buffer datasets."""
    return {
        'REFL_1KM':      {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': refl_settings.precision},
        'REFD_MAX':      {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': refl_settings.precision},
        'THETA_RHO':     {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': t_settings.precision},
        'TD':            {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': t_settings.precision},
        'U_100M':        {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': wind_settings.precision},
        'V_100M':        {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': wind_settings.precision},
        'U10':           {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': wind_settings.precision},
        'V10':           {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': wind_settings.precision},
        'W_1KM':         {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': wind_settings.precision},
        'DX_GRID':       {'dtype': 'f4', 'zlib': True, 'complevel': CLEVEL, 'shuffle': True, 'least_significant_digit': 1},
        'BOUNDARY_MASK': {'dtype': 'i1', 'zlib': True, 'complevel': CLEVEL},
        'PIVOT_J':       {'dtype': 'i4', 'zlib': True, 'complevel': CLEVEL},
        'PIVOT_I':       {'dtype': 'i4', 'zlib': True, 'complevel': CLEVEL},
    }


class BoundaryAnnotatorX11:
    """
    Interactive X11 Matplotlib GUI for drawing LFCB (1), FFCB (2), and RFGF (3)
    with clean colorbar normalization and background toggling ('b') between:
      0: 100-m AGL Density Potential Temperature (THETA_RHO, K)
      1: Horizontal THETA_RHO Gradient Magnitude (|grad_h(theta_rho)|, K / km)
      2: 100-m AGL Horizontal Wind Convergence (-div_h(V), 10^-3 s^-1)
    """
    CLASS_INFO = {
        1: ("LFCB (Left-Flank)",    "#00FFFF"),  # Cyan
        2: ("FFCB (Forward-Flank)", "#FF00FF"),  # Magenta
        3: ("RFGF (Rear-Flank)",    "#FFFF00"),  # Yellow
    }

    def __init__(self, theta_rho_2d, u_100m_2d, v_100m_2d, refl_1km_2d, dx_m, dy_m, piv_j, piv_i,
                 cgrid_conv_2d=None, existing_mask=None, title_str="",
                 conv_sigma=CONV_SMOOTH_SIGMA, conv_delta=CONV_DERIV_DELTA):
        self.theta_rho = theta_rho_2d.astype(np.float32)
        self.u_100m = u_100m_2d.astype(np.float32)
        self.v_100m = v_100m_2d.astype(np.float32)
        self.refl = refl_1km_2d.astype(np.float32)
        self.dx_m = float(dx_m)
        self.dy_m = float(dy_m)
        self.piv_j = piv_j
        self.piv_i = piv_i
        self.ny, self.nx = theta_rho_2d.shape
        self.title_str = title_str
        self.cgrid_conv = None if cgrid_conv_2d is None else cgrid_conv_2d.astype(np.float32)
        self.conv_sigma = max(0.0, float(conv_sigma))
        self.conv_delta = max(1, int(conv_delta))

        # 1. Diagnostic: |grad_h(THETA_RHO)| in K / km
        tr_smooth = smooth_2d_gaussian(self.theta_rho, sigma=DIAG_SMOOTH_SIGMA)
        dtr_dy = np.gradient(tr_smooth, self.dy_m, axis=0)
        dtr_dx = np.gradient(tr_smooth, self.dx_m, axis=1)
        self.tr_grad_km = np.hypot(dtr_dx, dtr_dy) * np.float32(1000.0)

        # 2. Diagnostic: 100-m AGL Horizontal Wind Convergence (-du/dx - dv/dy) in 10^-3 s^-1
        self.conv_2d, conv_max = self._compute_conv_field(self.conv_sigma, self.conv_delta)

        tr_min = float(np.nanpercentile(self.theta_rho, 2))
        tr_max = float(np.nanpercentile(self.theta_rho, 98))
        if tr_max - tr_min < 1.0:
            tr_min, tr_max = float(np.nanmin(self.theta_rho)), float(np.nanmax(self.theta_rho))

        grad_max = max(0.5, float(np.nanpercentile(self.tr_grad_km, 98.5)))

        self.bg_modes = [
            {
                "name": "100m THETA_RHO (K)",
                "data": self.theta_rho,
                "cmap": "RdYlBu_r",
                "vmin": tr_min,
                "vmax": tr_max,
                "cbar_label": "100-m AGL Density Potential Temperature $\\theta_\\rho$ (K)",
            },
            {
                "name": "|Grad(THETA_RHO)| (K/km)",
                "data": self.tr_grad_km,
                "cmap": "magma",
                "vmin": 0.0,
                "vmax": grad_max,
                "cbar_label": "100-m AGL $|\\nabla_h \\theta_\\rho|$ Gradient ($\\mathrm{K\\,km^{-1}}$)",
            },
            {
                "name": self._conv_mode_name(),
                "data": self.conv_2d,
                "cmap": "PuOr_r",
                "vmin": -conv_max,
                "vmax": conv_max,
                "cbar_label": "100-m AGL Horizontal Convergence $-\\nabla_h \\cdot \\vec{V}$ ($10^{-3}\\,\\mathrm{s^{-1}}$)",
            },
        ]
        self.bg_idx = 0

        self.mask = (
            np.zeros((self.ny, self.nx), dtype=np.int8)
            if existing_mask is None
            else existing_mask.astype(np.int8, copy=True)
        )
        self.brush_radius = DEFAULT_BRUSH_RADIUS_PX
        self.active_class = 1
        self.is_drawing = False
        self._closed = False

        self.strokes = {1: [], 2: [], 3: []}
        self.stroke_history = []
        self.current_pts = []
        self.current_line = None
        self._bg_cache = None
        self._in_redraw_full = False
        self._blit_pending = False
        self._blit_after = None
        self._buttons = []
        self._mpl_cids = []
        self._tk_after_ids = []

        self._build_figure()

    def _mask_rgba(self):
        """Return semi-transparent RGBA overlay for saved pixels in self.mask."""
        lut = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.50],  # 1: LFCB (#00FFFF)
            [1.0, 0.0, 1.0, 0.50],  # 2: FFCB (#FF00FF)
            [1.0, 1.0, 0.0, 0.50],  # 3: RFGF (#FFFF00)
        ], dtype=np.float32)
        idx = np.clip(self.mask, 0, 3)
        return lut[idx]

    def _is_canvas_alive(self):
        """Return True only while the figure and its GUI canvas have not been closed/destroyed."""
        if getattr(self, "_closed", False):
            return False
        fig_num = getattr(self.fig, "number", None)
        if fig_num is not None and not plt.fignum_exists(fig_num):
            return False
        canvas = getattr(self.fig, "canvas", None)
        if canvas is None:
            return False
        if hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                if not tkc.winfo_exists():
                    return False
            except Exception:
                return False
        return True

    def _schedule_tk_focus(self, tkc, delay_ms=None):
        """Schedule a Tk focus callback and track its timer ID so it can be cancelled on close."""
        if not self._is_canvas_alive():
            return
        try:
            if not tkc.winfo_exists():
                return
            aid = tkc.after_idle(self._focus_canvas) if delay_ms is None else tkc.after(delay_ms, self._focus_canvas)
            self._tk_after_ids.append((tkc, aid))
        except Exception:
            pass

    def _cleanup_callbacks(self):
        """Cancel pending Tk timers and disconnect Matplotlib/button callbacks before teardown."""
        if self._blit_after is not None:
            tkc, aid = self._blit_after
            try:
                tkc.after_cancel(aid)
            except Exception:
                pass
            self._blit_after = None
        self._blit_pending = False

        for tkc, aid in self._tk_after_ids:
            try:
                tkc.after_cancel(aid)
            except Exception:
                pass
        self._tk_after_ids.clear()

        canvas = getattr(self.fig, "canvas", None)
        if canvas is not None:
            for cid in self._mpl_cids:
                try:
                    canvas.mpl_disconnect(cid)
                except Exception:
                    pass
        self._mpl_cids.clear()

        for btn in self._buttons:
            try:
                btn.set_active(False)
                btn.disconnect_events()
            except Exception:
                pass

    def _focus_canvas(self):
        """Ensure TkAgg/Qt5Agg canvas owns keyboard focus for hotkey responsiveness."""
        if not self._is_canvas_alive():
            return
        canvas = self.fig.canvas
        if hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                if tkc.winfo_exists():
                    tkc.configure(takefocus=1)
                    tkc.focus_set()
            except Exception:
                pass
        elif hasattr(canvas, "setFocus"):
            try:
                canvas.setFocus()
            except Exception:
                pass

    @staticmethod
    def _extract_tk_key(canvas, tk_event):
        """Extract a normalized key string from a Tkinter KeyPress event."""
        char = getattr(tk_event, "char", "") or ""
        keysym = getattr(tk_event, "keysym", "") or ""
        mpl_key = ""
        if hasattr(canvas, "_get_key"):
            try:
                mpl_key = canvas._get_key(tk_event) or ""
            except Exception:
                mpl_key = ""
        if char in ("\r", "\n"):
            return "enter"
        # Ignore non-printable control chars (e.g. Ctrl+C == '\x03') so ctrl combos don't fire Clear.
        if len(char) == 1 and ord(char) >= 32 and ord(char) != 127:
            return char
        return mpl_key or keysym

    def _bind_window_hotkeys(self):
        """Bind top-level window KeyPress handlers and focus hooks for SSH X11 sessions."""
        canvas = self.fig.canvas
        if hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                root = tkc.winfo_toplevel()
                tkc.configure(takefocus=1)

                def _schedule_focus(_event=None):
                    self._schedule_tk_focus(tkc)

                def _on_tk_key(tk_event):
                    if self._closed:
                        return
                    raw_key = self._extract_tk_key(canvas, tk_event)
                    serial = getattr(tk_event, "serial", None)
                    token = ("tk", serial) if isinstance(serial, int) and serial != 0 else None
                    self._dispatch_key(raw_key, token=token)

                root.bind("<KeyPress>", _on_tk_key, add="+")
                root.bind("<Map>", _schedule_focus, add="+")
                tkc.bind("<Map>", _schedule_focus, add="+")
                tkc.bind("<Enter>", lambda _e: self._focus_canvas(), add="+")
            except Exception:
                pass
        elif hasattr(canvas, "setFocus"):
            try:
                from matplotlib.backends.qt_compat import QtCore, QtWidgets

                win = None
                manager = getattr(canvas, "manager", None)
                if manager is not None:
                    win = getattr(manager, "window", None)
                if win is None and hasattr(canvas, "window"):
                    win = canvas.window()

                class _QtWindowKeyFilter(QtCore.QObject):
                    def __init__(self, owner):
                        super().__init__(win if win is not None else canvas)
                        self._owner = owner

                    def eventFilter(self, _obj, qt_event):
                        if self._owner._closed:
                            return False
                        etype = qt_event.type()
                        if etype == QtCore.QEvent.WindowActivate:
                            self._owner._focus_canvas()
                        elif etype == QtCore.QEvent.KeyPress:
                            if qt_event.modifiers() & QtCore.Qt.ControlModifier:
                                return False
                            key_code = qt_event.key()
                            if key_code in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                                key_txt = "enter"
                            elif key_code == QtCore.Qt.Key_Space:
                                key_txt = " "
                            else:
                                key_txt = qt_event.text()
                                if not key_txt and hasattr(canvas, "_get_key"):
                                    try:
                                        key_txt = canvas._get_key(qt_event) or ""
                                    except Exception:
                                        key_txt = ""
                            if key_txt and self._owner._dispatch_key(key_txt):
                                return True
                        return False

                if win is not None:
                    self._qt_key_filter = _QtWindowKeyFilter(self)
                    for widget in [win] + list(win.findChildren(QtWidgets.QWidget)):
                        widget.installEventFilter(self._qt_key_filter)
            except Exception:
                pass

    def _schedule_current_line_blit(self):
        """Re-blit active animated stroke on idle after an external canvas draw (e.g. button hover/resize)."""
        if self.current_line is None or len(self.current_pts) == 0 or not self._is_canvas_alive():
            return
        if self._blit_pending:
            return
        canvas = self.fig.canvas
        if hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                if tkc.winfo_exists():
                    self._blit_pending = True
                    aid = tkc.after_idle(self._run_scheduled_blit)
                    self._blit_after = (tkc, aid)
            except Exception:
                pass
        elif hasattr(canvas, "setFocus"):
            try:
                from matplotlib.backends.qt_compat import QtCore
                self._blit_pending = True
                QtCore.QTimer.singleShot(0, self._run_scheduled_blit)
            except Exception:
                pass

    def _run_scheduled_blit(self):
        self._blit_pending = False
        self._blit_after = None
        self._draw_current_line_fast()

    def _redraw_full(self):
        """Schedule full redraw, flush GUI events immediately, and keep any active stroke on top."""
        if not self._is_canvas_alive():
            return
        self._in_redraw_full = True
        try:
            self.fig.canvas.draw_idle()
            try:
                if self._is_canvas_alive():
                    self.fig.canvas.flush_events()
            except Exception:
                pass
        finally:
            self._in_redraw_full = False
        if (
            self.current_line is not None
            and len(self.current_pts) > 0
            and self._bg_cache is not None
            and hasattr(self.fig.canvas, "blit")
            and self._is_canvas_alive()
        ):
            self._draw_current_line_fast()

    def _on_draw(self, _event):
        """Refresh blitting cache after full figure draws/resizes and keep active stroke visible."""
        if not self._is_canvas_alive():
            return
        if hasattr(self.fig.canvas, "copy_from_bbox"):
            try:
                self._bg_cache = self.fig.canvas.copy_from_bbox(self.ax.bbox)
            except Exception:
                self._bg_cache = None
        if (
            not self._in_redraw_full
            and self.current_line is not None
            and len(self.current_pts) > 0
            and self._bg_cache is not None
        ):
            self._schedule_current_line_blit()

    def _on_close(self, _event=None):
        """Mark GUI closed so teardown never schedules Tk/Qt redraws on a destroyed canvas."""
        self._closed = True
        self.is_drawing = False
        self._cleanup_callbacks()

    def _fit_window_to_screen(self, base_w_in=12.0, base_h_in=10.8, base_dpi=100):
        """Scale figure DPI to fill ~91% of available X11 screen height without clipping buttons."""
        screen_w, screen_h = None, None
        canvas = getattr(self.fig, "canvas", None)
        if canvas is not None and hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                root = tkc.winfo_toplevel()
                screen_w = int(root.winfo_screenwidth())
                screen_h = int(root.winfo_screenheight())
            except Exception:
                screen_w, screen_h = None, None
        elif canvas is not None and hasattr(canvas, "setFocus"):
            try:
                from matplotlib.backends.qt_compat import QtWidgets
                app = QtWidgets.QApplication.instance()
                screen = app.primaryScreen() if app is not None else None
                if screen is not None:
                    geo = screen.availableGeometry()
                    dpr = float(getattr(canvas, "device_pixel_ratio", 1.0) or 1.0)
                    screen_w = int(geo.width() * dpr)
                    screen_h = int(geo.height() * dpr)
            except Exception:
                screen_w, screen_h = None, None

        if not screen_w or not screen_h or screen_w < 800 or screen_h < 600:
            return

        # Reserve ~110 px for WM titlebar, Matplotlib toolbar, and OS dock/taskbar;
        # size primarily by screen_h so multi-monitor combined widths never span monitors.
        usable_h = max(640, min(int(screen_h * 0.91), screen_h - 110))
        usable_w = max(720, int(screen_w * 0.92) - 20)
        scale = min(usable_h / (base_h_in * base_dpi), usable_w / (base_w_in * base_dpi))
        scale = max(0.75, min(scale, 1.80))

        target_dpi = max(72, int(round(base_dpi * scale)))
        self.fig.set_dpi(target_dpi)
        self.fig.set_size_inches(base_w_in, base_h_in, forward=True)

    def _build_figure(self):
        base_w_in, base_h_in, base_dpi = 12.0, 10.8, 100
        self.fig, self.ax = plt.subplots(figsize=(base_w_in, base_h_in), dpi=base_dpi)
        self._fit_window_to_screen(base_w_in=base_w_in, base_h_in=base_h_in, base_dpi=base_dpi)
        self.fig.subplots_adjust(left=0.065, right=0.885, bottom=0.12, top=0.895)

        mode = self.bg_modes[self.bg_idx]
        norm = Normalize(vmin=mode["vmin"], vmax=mode["vmax"])
        # Use imshow instead of 640k-quad pcolormesh for ~20x faster X11 redraws.
        self.mesh = self.ax.imshow(
            mode["data"],
            origin="lower",
            cmap=mode["cmap"],
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        cax = self.fig.add_axes([0.90, 0.13, 0.02, 0.75])
        self.cbar = self.fig.colorbar(self.mesh, cax=cax)
        self.cbar.set_label(mode["cbar_label"], fontsize=10)

        # Thin THETA_RHO isotherms every 1 K
        tr_min, tr_max = self.bg_modes[0]["vmin"], self.bg_modes[0]["vmax"]
        levels_tr = np.arange(np.floor(tr_min), np.ceil(tr_max) + 1.0, 1.0)
        if 2 <= len(levels_tr) <= 30:
            self.ax.contour(self.theta_rho, levels=levels_tr, colors="k", linewidths=0.4, alpha=0.4)

        # 20 dBZ and 45 dBZ 1-km Reflectivity contours
        self.ax.contour(self.refl, levels=[20.0, 45.0], colors=["#00FF00", "#FFFFFF"], linewidths=[1.0, 1.3], alpha=0.85)

        # Pre-existing saved BOUNDARY_MASK overlay (visible in --label-only mode)
        self.mask_img = self.ax.imshow(
            self._mask_rgba(),
            origin="lower",
            interpolation="nearest",
            aspect="equal",
            zorder=4,
        )

        # Subsampled 100-m AGL Wind Arrows
        st = QUIVER_STRIDE
        yy, xx = np.mgrid[0:self.ny:st, 0:self.nx:st]
        self.quiv = self.ax.quiver(
            xx, yy, self.u_100m[::st, ::st], self.v_100m[::st, ::st],
            color="black", alpha=0.65, scale=350, width=0.0022, headwidth=3.5
        )
        self.ax.quiverkey(self.quiv, 0.92, 1.02, 15, "15 m/s", labelpos="E", coordinates="axes")

        # Mark 1-km Updraft Centroid
        self.ax.plot(self.piv_i, self.piv_j, marker="*", color="lime", markersize=12, markeredgecolor="k", zorder=5)

        legend_handles = [
            Line2D([0], [0], color=self.CLASS_INFO[1][1], lw=3, label="Key [1]: LFCB"),
            Line2D([0], [0], color=self.CLASS_INFO[2][1], lw=3, label="Key [2]: FFCB"),
            Line2D([0], [0], color=self.CLASS_INFO[3][1], lw=3, label="Key [3]: RFGF"),
            Line2D([0], [0], color="#00FF00", lw=1.2, label="20 / 45 dBZ Refl"),
        ]
        self.ax.legend(handles=legend_handles, loc="upper left", framealpha=0.85, fontsize=9)

        self.ax.set_xlim(0, self.nx - 1)
        self.ax.set_ylim(0, self.ny - 1)
        self.ax.set_xlabel(f"Grid X (dx = {self.dx_m:.0f} m)", fontsize=10)
        self.ax.set_ylabel(f"Grid Y (dy = {self.dy_m:.0f} m)", fontsize=10)

        # On-screen clickable buttons as fallback when X11 swallows/defocuses hotkeys.
        btn_specs = [
            ("[1] LFCB", lambda _e: self._set_active_class(1)),
            ("[2] FFCB", lambda _e: self._set_active_class(2)),
            ("[3] RFGF", lambda _e: self._set_active_class(3)),
            ("Cycle BG [b]", lambda _e: self._cycle_background()),
            ("Wind [v]", lambda _e: self._toggle_wind()),
            ("Undo [u]", lambda _e: self._undo_stroke()),
            ("Clear [c]", lambda _e: self._clear_class()),
            ("Save [s]", lambda _e: self._save_and_close()),
        ]
        x0, bw, bh, gap = 0.05, 0.106, 0.042, 0.008
        for idx_b, (label, cb) in enumerate(btn_specs):
            bax = self.fig.add_axes([x0 + idx_b * (bw + gap), 0.015, bw, bh])
            btn = Button(bax, label)
            btn.label.set_fontsize(8.5)
            btn.on_clicked(cb)
            self._buttons.append(btn)

        self._update_title()
        self._last_key_token = None

        self._mpl_cids = [
            self.fig.canvas.mpl_connect("draw_event", self._on_draw),
            self.fig.canvas.mpl_connect("button_press_event", self._on_press),
            self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion),
            self.fig.canvas.mpl_connect("button_release_event", self._on_release),
            self.fig.canvas.mpl_connect("key_press_event", self._on_key),
            self.fig.canvas.mpl_connect("close_event", self._on_close),
        ]
        self._bind_window_hotkeys()
        self._focus_canvas()

    def _set_active_class(self, class_id):
        self._finish_current_line()
        self.active_class = int(class_id)
        self._update_title()
        self._focus_canvas()

    @staticmethod
    def _conv_effective_sigma(conv_sigma, conv_delta):
        """Return effective 2D smoothing scale (px) for Gaussian + +/-delta difference."""
        if conv_sigma <= 0.0 and conv_delta <= 1:
            return 0.0
        box_var = max(0.0, ((2.0 * max(1, int(conv_delta))) ** 2 - 1.0) / 12.0)
        return float(np.hypot(max(0.0, float(conv_sigma)), np.sqrt(box_var)))

    def _conv_mode_name(self):
        return f"100m Convergence (10^-3 s^-1, sigma={self.conv_sigma:g}, d={self.conv_delta})"

    def _compute_conv_field(self, conv_sigma, conv_delta):
        """Compute GUI convergence (-du/dx - dv/dy, 10^-3 s^-1) and robust symmetric colorbar limit."""
        conv_sigma = max(0.0, float(conv_sigma))
        conv_delta = max(1, int(conv_delta))
        if self.cgrid_conv is not None:
            eff_sigma = self._conv_effective_sigma(conv_sigma, conv_delta)
            conv_2d = smooth_2d_gaussian(self.cgrid_conv, sigma=eff_sigma)
        else:
            u_sm = smooth_2d_gaussian(self.u_100m, sigma=conv_sigma)
            v_sm = smooth_2d_gaussian(self.v_100m, sigma=conv_sigma)
            du_dx = _centered_diff_2d(u_sm, self.dx_m, axis=1, delta=conv_delta)
            dv_dy = _centered_diff_2d(v_sm, self.dy_m, axis=0, delta=conv_delta)
            conv_2d = -(du_dx + dv_dy) * np.float32(1000.0)
        conv_max = max(0.25, float(np.nanpercentile(np.abs(conv_2d), 98.5)))
        return conv_2d, conv_max

    def _apply_bg_mode(self):
        """Update plot image, colormap normalization, colorbar, and title for self.bg_idx."""
        mode = self.bg_modes[self.bg_idx]

        # Replace norm atomically so old vmax never clamps a larger new vmin in Matplotlib 3.5.
        self.mesh.set_norm(Normalize(vmin=mode["vmin"], vmax=mode["vmax"]))
        self.mesh.set_cmap(mode["cmap"])
        self.mesh.set_data(mode["data"])
        self.cbar.update_normal(self.mesh)
        self.cbar.set_label(mode["cbar_label"], fontsize=10)
        self._update_title()
        self._focus_canvas()

    def _cycle_background(self):
        """Cycles background shading and replaces colormap bounds cleanly."""
        self.bg_idx = (self.bg_idx + 1) % len(self.bg_modes)
        self._apply_bg_mode()

    def _step_conv_smoothing(self, direction):
        """Step GUI convergence smoothing and derivative delta down ([) or up (])."""
        if self._closed:
            return
        cur_eff = self._conv_effective_sigma(self.conv_sigma, self.conv_delta)
        preset_effs = [self._conv_effective_sigma(s, d) for s, d in CONV_PRESETS]
        if direction > 0:
            candidates = [i for i, e in enumerate(preset_effs) if e > cur_eff + 1e-4]
            target_idx = candidates[0] if candidates else len(CONV_PRESETS) - 1
        else:
            candidates = [i for i, e in enumerate(preset_effs) if e < cur_eff - 1e-4]
            target_idx = candidates[-1] if candidates else 0

        self.conv_sigma, self.conv_delta = CONV_PRESETS[target_idx]
        self.conv_2d, conv_max = self._compute_conv_field(self.conv_sigma, self.conv_delta)
        self.bg_modes[2]["name"] = self._conv_mode_name()
        self.bg_modes[2]["data"] = self.conv_2d
        self.bg_modes[2]["vmin"] = -conv_max
        self.bg_modes[2]["vmax"] = conv_max
        self.bg_idx = 2
        self._apply_bg_mode()

    def _toggle_wind(self):
        self.quiv.set_visible(not self.quiv.get_visible())
        self._redraw_full()
        self._focus_canvas()

    def _undo_stroke(self):
        if self._closed:
            return
        if self.current_line is not None:
            had_pts = len(self.current_pts) > 0
            try:
                self.current_line.remove()
            except Exception:
                pass
            self.current_line = None
            self.current_pts = []
            self.is_drawing = False
            if had_pts:
                self._redraw_full()
                self._focus_canvas()
                return

        target_stroke = None
        if self.strokes[self.active_class]:
            target_stroke = self.strokes[self.active_class].pop()
            artist = target_stroke[3]
            for idx in range(len(self.stroke_history) - 1, -1, -1):
                if self.stroke_history[idx][3] is artist:
                    self.stroke_history.pop(idx)
                    break
        elif self.stroke_history:
            target_stroke = self.stroke_history.pop()
            cid, _, _, artist = target_stroke
            for idx in range(len(self.strokes[cid]) - 1, -1, -1):
                if self.strokes[cid][idx][3] is artist:
                    self.strokes[cid].pop(idx)
                    break

        if target_stroke is not None:
            try:
                target_stroke[3].remove()
            except Exception:
                pass
            self._redraw_full()
        elif np.any(self.mask != 0):
            print("   [Undo] No current-session strokes to undo (use Clear [c] to erase pre-existing saved labels).")
        self._focus_canvas()

    def _clear_class(self):
        if self._closed:
            return
        if self.current_line is not None:
            try:
                self.current_line.remove()
            except Exception:
                pass
            self.current_line = None
            self.current_pts = []
            self.is_drawing = False
        while self.strokes[self.active_class]:
            _, _, _, artist = self.strokes[self.active_class].pop()
            try:
                artist.remove()
            except Exception:
                pass
        self.stroke_history = [s for s in self.stroke_history if s[0] != self.active_class]
        if np.any(self.mask == self.active_class):
            self.mask[self.mask == self.active_class] = 0
            self.mask_img.set_data(self._mask_rgba())
        self._redraw_full()
        self._focus_canvas()

    def _close_figure(self):
        """Close the Matplotlib figure safely across TkAgg and Qt5Agg callbacks."""
        canvas = getattr(self.fig, "canvas", None)
        if canvas is not None and hasattr(canvas, "setFocus") and not hasattr(canvas, "get_tk_widget"):
            try:
                from matplotlib.backends.qt_compat import QtCore
                QtCore.QTimer.singleShot(0, lambda fig=self.fig: plt.close(fig))
                return
            except Exception:
                pass
        plt.close(self.fig)

    def _save_and_close(self):
        if self._closed:
            return
        self._commit_current_line(redraw=False)
        self._closed = True
        self._cleanup_callbacks()
        self._close_figure()

    def _update_title(self):
        cname, _ = self.CLASS_INFO[self.active_class]
        bg_name = self.bg_modes[self.bg_idx]["name"]
        self.ax.set_title(
            f"{self.title_str}  |  BG Shading [b]: {bg_name}\n"
            f"ACTIVE BRUSH: [{self.active_class}] {cname} (Radius: {self.brush_radius} px)\n"
            f"Left-Click/Drag: Draw | Right-Click/Enter: End Line | [1/2/3]: Boundary | "
            f"[b]: Cycle BG | [[/]]: Smooth Conv | [v]: Wind | [u]: Undo | [c]: Clear | [q/s]: Save",
            fontsize=9.0, fontweight="bold"
        )
        self._redraw_full()

    def _start_new_line(self):
        _, ccolor = self.CLASS_INFO[self.active_class]
        lw = max(2.0, self.brush_radius * 1.5)
        line, = self.ax.plot(
            [], [], color=ccolor, linewidth=lw, solid_capstyle="round",
            marker="o", markersize=3, animated=True, zorder=6,
        )
        self.current_line = line
        self.current_pts = []

    def _commit_current_line(self, redraw=True):
        """Finalize any active polyline stroke into self.strokes, optionally redrawing."""
        if self.current_line is not None:
            if len(self.current_pts) > 0:
                entry = (self.active_class, self.brush_radius, list(self.current_pts), self.current_line)
                self.strokes[self.active_class].append(entry)
                self.stroke_history.append(entry)
                if redraw and self._is_canvas_alive():
                    self.current_line.set_animated(False)
            elif redraw and self._is_canvas_alive():
                self.current_line.remove()
        self.current_line = None
        self.current_pts = []
        self.is_drawing = False
        if redraw and self._is_canvas_alive():
            self._redraw_full()

    def _finish_current_line(self):
        self._commit_current_line(redraw=True)

    def _draw_current_line_fast(self):
        """Use cached background blitting while dragging to avoid full X11 redraws."""
        if self.current_line is None or not self._is_canvas_alive():
            return
        if self._bg_cache is not None and hasattr(self.fig.canvas, "blit"):
            try:
                self.fig.canvas.restore_region(self._bg_cache)
                self.ax.draw_artist(self.current_line)
                self.fig.canvas.blit(self.ax.bbox)
                return
            except Exception:
                pass
        if self._is_canvas_alive():
            self.fig.canvas.draw_idle()

    def _on_press(self, event):
        if not self._is_canvas_alive():
            return
        self._focus_canvas()
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes != self.ax or (toolbar is not None and getattr(toolbar, "mode", "") != ""):
            return
        if event.button == 1:
            if self.current_line is None:
                self._start_new_line()
            self.is_drawing = True
            self.current_pts.append((event.xdata, event.ydata))
            xs, ys = zip(*self.current_pts)
            self.current_line.set_data(xs, ys)
            self._draw_current_line_fast()
        elif event.button == 3:
            self._finish_current_line()

    def _on_motion(self, event):
        if not self._is_canvas_alive() or not self.is_drawing or event.inaxes != self.ax or self.current_line is None:
            return
        if len(self.current_pts) > 0:
            last_x, last_y = self.current_pts[-1]
            if np.hypot(event.xdata - last_x, event.ydata - last_y) < 1.5:
                return
        self.current_pts.append((event.xdata, event.ydata))
        xs, ys = zip(*self.current_pts)
        self.current_line.set_data(xs, ys)
        self._draw_current_line_fast()

    def _on_release(self, event):
        if self._closed:
            return
        if event.button == 1:
            self.is_drawing = False

    def _dispatch_key(self, raw_key, token=None):
        """Normalize and dispatch an annotation hotkey once per underlying GUI event."""
        if self._closed:
            return False
        if token is not None and token == getattr(self, "_last_key_token", None):
            return False

        raw_norm = (raw_key or "").lower()
        if raw_norm.startswith(("ctrl+", "cmd+")):
            return False
        # Strip modifier prefixes (including Shift) without erasing a literal '+' key.
        while any(raw_norm.startswith(mod) for mod in ("shift+", "alt+", "super+", "meta+", "mod+")):
            raw_norm = raw_norm.split("+", 1)[1]
        key = raw_norm
        key_aliases = {
            "kp_1": "1",
            "kp_2": "2",
            "kp_3": "3",
            "return": "enter",
            "kp_enter": "enter",
            "space": " ",
            "equal": "=",
            "plus": "+",
            "kp_add": "+",
            "minus": "-",
            "underscore": "-",
            "kp_subtract": "-",
            "bracketleft": "[",
            "bracketright": "]",
        }
        key = key_aliases.get(key, key)

        handled = True
        if key in ["1", "2", "3"]:
            self._set_active_class(int(key))
        elif key == "b":
            self._cycle_background()
        elif key == "[":
            self._step_conv_smoothing(-1)
        elif key == "]":
            self._step_conv_smoothing(1)
        elif key == "v":
            self._toggle_wind()
        elif key in ["enter", " "]:
            self._finish_current_line()
        elif key == "u":
            self._undo_stroke()
        elif key == "c":
            self._clear_class()
        elif key in ["+", "="]:
            self.brush_radius = min(15, self.brush_radius + 1)
            self._update_title()
        elif key in ["-", "_"]:
            self.brush_radius = max(1, self.brush_radius - 1)
            self._update_title()
        elif key in ["s", "q"]:
            self._save_and_close()
        else:
            handled = False

        if handled and token is not None:
            self._last_key_token = token
        return handled

    def _on_key(self, event):
        if self._closed:
            return
        gui_ev = getattr(event, "guiEvent", None)
        token = None
        if gui_ev is not None:
            serial = getattr(gui_ev, "serial", None)
            if isinstance(serial, int) and serial != 0:
                token = ("tk", serial)
        self._dispatch_key(event.key or "", token=token)

    def show_and_get_mask(self):
        canvas = self.fig.canvas
        if hasattr(canvas, "get_tk_widget"):
            try:
                tkc = canvas.get_tk_widget()
                self._schedule_tk_focus(tkc)
                self._schedule_tk_focus(tkc, delay_ms=150)
            except Exception:
                pass
        else:
            self._focus_canvas()
        plt.show(block=True)
        self._closed = True
        self._cleanup_callbacks()
        self._commit_current_line(redraw=False)

        for cid in [1, 2, 3]:
            for (_, rad, pts, _) in self.strokes[cid]:
                rasterize_polyline_onto_mask(self.mask, pts, cid, rad)
        return self.mask

#-----------------------------------------------------------------------------------#
#  Model Auto-Detection & 800x800 Window Calculation                                #
#-----------------------------------------------------------------------------------#
def detect_model_type(ds):
    if 'SOUTH-NORTH_GRID_DIMENSION' in ds.attrs or 'REFL_10CM' in ds or 'QVAPOR' in ds:
        return 'WRF'
    if 'xh' in ds.dims or 'xh' in ds.coords or 'th' in ds or 'dbz' in ds:
        return 'CM1'
    raise ValueError("Could not automatically identify file as WRF or CM1.")


def get_cm1_coord_meters(ds, name):
    arr = ds[name].to_numpy().astype(np.float32)
    units = str(ds[name].attrs.get('units', '')).lower()
    if 'km' in units or (arr.size > 1 and np.max(np.abs(np.diff(arr))) < 5.0):
        arr = arr * np.float32(1000.0)
    return arr


def is_d03_wrf(ds, source_file, model_type=None):
    """Return True only when the dataset represents WRF domain d03."""
    if model_type is not None and model_type != 'WRF':
        return False
    grid_id = ds.attrs.get('GRID_ID')
    if grid_id is not None:
        try:
            return int(grid_id) == 3
        except (TypeError, ValueError):
            pass
    return 'd03' in os.path.basename(source_file).lower()


def parse_datetime_from_str(text):
    """Parse a timestamp from a WRF filename or AZ-shear timestamp token."""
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


def load_az_shear_centers(az_shear_file):
    """Load (datetime, raw_time, i_index, j_index) entries from az_shear_center_ij.txt."""
    entries = []
    with open(az_shear_file, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in re.split(r"[,\s]+", line) if p.strip()]
            if len(parts) < 3:
                continue
            dt = parse_datetime_from_str(parts[0])
            if dt is None:
                if line_no == 1:
                    continue
                raise ValueError(f"Unrecognized timestamp '{parts[0]}' in {az_shear_file}:{line_no}")
            try:
                az_i = int(round(float(parts[1])))
                az_j = int(round(float(parts[2])))
            except ValueError:
                if line_no == 1:
                    continue
                raise
            entries.append((dt, parts[0], az_i, az_j))
    return entries


def lookup_az_shear_center(source_file, az_shear_file, max_time_diff_sec=DEFAULT_AZ_SHEAR_MAX_DT_SEC):
    """Match source_file's filename timestamp to the nearest (j, i) entry in az_shear_file."""
    base_name = os.path.basename(source_file)
    target_dt = parse_datetime_from_str(base_name)
    if target_dt is None:
        print(f"   [Warning] Could not parse timestamp from filename '{base_name}' for AZ-shear lookup.")
        return None
    entries = load_az_shear_centers(az_shear_file)
    if not entries:
        print(f"   [Warning] No valid rows found in AZ-shear file '{az_shear_file}'.")
        return None
    best_dt, best_raw, best_i, best_j = min(entries, key=lambda row: abs((row[0] - target_dt).total_seconds()))
    diff_sec = abs((best_dt - target_dt).total_seconds())
    if diff_sec > max_time_diff_sec:
        print(
            f"   [Warning] Closest AZ-shear timestamp '{best_raw}' is {diff_sec:.0f}s from "
            f"'{base_name}' (> {max_time_diff_sec:.0f}s); ignoring AZ-shear hint."
        )
        return None
    return (best_j, best_i), best_raw, diff_sec


def resolve_initial_az_shear_hint(
    ds,
    source_file,
    model_type,
    az_shear_file=None,
    explicit_az_shear=False,
    use_az_shear=True,
):
    """Return initial (j, i) center hint from az_shear_center_ij.txt for d03 WRF data, else None."""
    if not use_az_shear or not is_d03_wrf(ds, source_file, model_type=model_type):
        return None
    path = az_shear_file or DEFAULT_AZ_SHEAR_FILE
    if not os.path.isfile(path):
        if explicit_az_shear:
            sys.exit(f"Error: AZ-shear file not found: {path}")
        print(
            f"   [Warning] d03 WRF file detected, but '{path}' not found in running directory "
            f"({os.getcwd()}); using domain-max W initialization."
        )
        return None
    match = lookup_az_shear_center(source_file, path)
    if match is None:
        return None
    (az_j, az_i), matched_raw, diff_sec = match
    ny = int(ds.sizes['south_north'])
    nx = int(ds.sizes['west_east'])
    if az_j < 0 or az_j >= ny or az_i < 0 or az_i >= nx:
        print(
            f"   [Warning] AZ-shear d03 indices (i={az_i}, j={az_j}) exceed domain ({ny}x{nx}); "
            "using domain-max W initialization."
        )
        return None
    print(
        f"   [AZ-Shear] {os.path.basename(source_file)} -> matched '{matched_raw}' "
        f"(dt={diff_sec:.0f}s): initial search center (i={az_i}, j={az_j})"
    )
    return (az_j, az_i)


def find_updraft_centroid_and_buffer_bounds(
    w_1km_2d,
    dx_m,
    dy_m,
    ny_full=None,
    nx_full=None,
    offset_y=0,
    offset_x=0,
    prev_center=None,
    init_hint=None,
    track_radius_km=DEFAULT_TRACK_RADIUS_KM,
    min_track_w=DEFAULT_MIN_TRACK_W,
):
    """
    Finds the 1-km AGL updraft centroid and clamped 800x800 buffer bounds.
    When `prev_center=(prev_cj, prev_ci)` or `init_hint=(az_j, az_i)` is provided,
    restricts the search to a circle of `track_radius_km` around that anchor and
    holds the anchor center if local peak W falls below `min_track_w`.
    """
    sub_ny, sub_nx = w_1km_2d.shape
    ny = sub_ny if ny_full is None else int(ny_full)
    nx = sub_nx if nx_full is None else int(nx_full)
    if nx < BUFFER_NX or ny < BUFFER_NY:
        sys.exit(f"Error: Parent domain ({ny}x{nx}) is smaller than 800x800 buffer ({BUFFER_NY}x{BUFFER_NX}).")

    rad_x = max(1, int(round((SEARCH_RADIUS_KM * 1000.0) / dx_m)))
    rad_y = max(1, int(round((SEARCH_RADIUS_KM * 1000.0) / dy_m)))

    anchor_center = prev_center if prev_center is not None else init_hint
    is_init_hint = (prev_center is None and init_hint is not None)

    if anchor_center is None:
        flat_max_idx = int(np.nanargmax(w_1km_2d))
        loc_j, loc_i = np.unravel_index(flat_max_idx, (sub_ny, sub_nx))
        w_peak = float(w_1km_2d[loc_j, loc_i])

        lj0, lj1 = max(0, loc_j - rad_y), min(sub_ny, loc_j + rad_y + 1)
        li0, li1 = max(0, loc_i - rad_x), min(sub_nx, loc_i + rad_x + 1)

        sub_w = w_1km_2d[lj0:lj1, li0:li1]
        mask = sub_w >= W_THRESH

        if np.any(mask):
            weights = np.where(mask, sub_w, 0.0)
            jj, ii = np.meshgrid(
                np.arange(offset_y + lj0, offset_y + lj1),
                np.arange(offset_x + li0, offset_x + li1),
                indexing='ij'
            )
            c_j = int(round(float(np.sum(jj * weights) / np.sum(weights))))
            c_i = int(round(float(np.sum(ii * weights) / np.sum(weights))))
            status = "init_centroid"
        else:
            print(f"   [Warning] Max 1-km W is {w_peak:.2f} m/s (< {W_THRESH} m/s). Centering on peak W.")
            c_j, c_i = int(offset_y + loc_j), int(offset_x + loc_i)
            status = "init_peak"
    else:
        anc_j, anc_i = int(anchor_center[0]), int(anchor_center[1])
        jj_sub = np.arange(offset_y, offset_y + sub_ny, dtype=np.float64)[:, None]
        ii_sub = np.arange(offset_x, offset_x + sub_nx, dtype=np.float64)[None, :]
        dist_anc_m2 = ((jj_sub - anc_j) * dy_m) ** 2 + ((ii_sub - anc_i) * dx_m) ** 2
        in_track_circle = (dist_anc_m2 <= (track_radius_km * 1000.0) ** 2) & np.isfinite(w_1km_2d)

        if not np.any(in_track_circle):
            print(f"   [Coast] No valid 1-km W points within {track_radius_km:.1f} km of ({anc_j}, {anc_i}).")
            c_j, c_i = anc_j, anc_i
            w_peak = float("nan")
            status = "init_azshear_center" if is_init_hint else "coasted_prev"
        else:
            masked_w = np.where(in_track_circle, w_1km_2d, -np.inf)
            flat_max_idx = int(np.argmax(masked_w))
            loc_j, loc_i = np.unravel_index(flat_max_idx, (sub_ny, sub_nx))
            w_peak = float(w_1km_2d[loc_j, loc_i])
            j_max = int(offset_y + loc_j)
            i_max = int(offset_x + loc_i)

            if w_peak < min_track_w:
                print(
                    f"   [Coast] Local 1-km W peak {w_peak:.2f} m/s (< {min_track_w:.1f} m/s) "
                    f"within {track_radius_km:.1f} km; holding ({anc_j}, {anc_i})."
                )
                c_j, c_i = anc_j, anc_i
                status = "init_azshear_center" if is_init_hint else "coasted_prev"
            else:
                lj0, lj1 = max(0, loc_j - rad_y), min(sub_ny, loc_j + rad_y + 1)
                li0, li1 = max(0, loc_i - rad_x), min(sub_nx, loc_i + rad_x + 1)
                sub_cent = w_1km_2d[lj0:lj1, li0:li1]
                circle_cent = in_track_circle[lj0:lj1, li0:li1]
                mask = circle_cent & (sub_cent >= W_THRESH)

                if np.any(mask):
                    weights = np.where(mask, sub_cent, 0.0)
                    jj_c, ii_c = np.meshgrid(
                        np.arange(offset_y + lj0, offset_y + lj1),
                        np.arange(offset_x + li0, offset_x + li1),
                        indexing='ij'
                    )
                    c_j = int(round(float(np.sum(jj_c * weights) / np.sum(weights))))
                    c_i = int(round(float(np.sum(ii_c * weights) / np.sum(weights))))
                    status = "init_azshear_centroid" if is_init_hint else "tracked_centroid"
                else:
                    print(f"   [Warning] Local 1-km W peak is {w_peak:.2f} m/s (< {W_THRESH} m/s). Centering on local peak W.")
                    c_j, c_i = j_max, i_max
                    status = "init_azshear_peak" if is_init_hint else "tracked_peak"

    sy = max(0, min(c_j - BUFFER_PIVOT_JY, ny - BUFFER_NY))
    sx = max(0, min(c_i - BUFFER_PIVOT_IX, nx - BUFFER_NX))
    ey = sy + BUFFER_NY
    ex = sx + BUFFER_NX

    piv_j = c_j - sy
    piv_i = c_i - sx

    return (sy, ey, sx, ex), (piv_j, piv_i), (c_j, c_i), w_peak, status


def _get_num_times(ds):
    """Returns the number of time records in a WRF or CM1 dataset (0 if empty)."""
    if 'Time' in ds.sizes:
        return int(ds.sizes['Time'])
    if 'time' in ds.sizes:
        return int(ds.sizes['time'])
    if 'Times' in ds:
        return int(ds['Times'].shape[0])
    return 1


def _extract_time_str(ds, model_type):
    """Extracts a compact timestamp string from a WRF or CM1 dataset."""
    if model_type == 'WRF' and 'Times' in ds:
        if ds['Times'].shape[0] == 0:
            return ""
        raw = ds['Times'][0].to_numpy()
        if isinstance(raw, bytes):
            return raw.decode('ascii', errors='ignore').strip('\x00 ')
        if isinstance(raw, np.ndarray):
            return raw.tobytes().decode('ascii', errors='ignore').strip('\x00 ')
        return str(raw).strip()
    if model_type == 'CM1' and 'time' in ds:
        if ds['time'].shape[0] == 0:
            return ""
        return f"{float(ds['time'][0].to_numpy()):.2f}"
    return ""


def _compute_search_window(ny, nx, dx, dy, anchor_center, track_radius_km):
    """Computes parent-grid slice bounds around anchor_center (or full domain if None)."""
    if anchor_center is None:
        return 0, ny, 0, nx
    anc_j, anc_i = int(anchor_center[0]), int(anchor_center[1])
    pad_x = max(1, int(round(((track_radius_km + SEARCH_RADIUS_KM) * 1000.0) / dx)))
    pad_y = max(1, int(round(((track_radius_km + SEARCH_RADIUS_KM) * 1000.0) / dy)))
    wy0 = max(0, anc_j - pad_y)
    wy1 = min(ny, anc_j + pad_y + 1)
    wx0 = max(0, anc_i - pad_x)
    wx1 = min(nx, anc_i + pad_x + 1)
    return wy0, wy1, wx0, wx1


def _compute_wrf_z_agl_and_w1km(ds, t_slice, sy, ey, sx, ex):
    """Reads only the requested WRF window and returns (w_1km, z_agl) in float32."""
    sub_3d = (t_slice, slice(None), slice(sy, ey), slice(sx, ex))
    sub_2d = (t_slice, slice(sy, ey), slice(sx, ex))
    ph = _read_var_slice(ds, 'PH', sub_3d)
    phb = _read_var_slice(ds, 'PHB', sub_3d)
    hgt = _read_var_slice(ds, 'HGT', sub_2d)

    ph += phb
    del phb
    ph *= np.float32(1.0 / 9.81)
    z_mass = np.float32(0.5) * (ph[:, :-1, :, :] + ph[:, 1:, :, :])
    del ph
    z_agl = np.ascontiguousarray(z_mass - hgt[:, np.newaxis, :, :])
    del z_mass, hgt

    w_stag = _read_var_slice(ds, 'W', sub_3d)
    w_mass = np.float32(0.5) * (w_stag[:, :-1, :, :] + w_stag[:, 1:, :, :])
    del w_stag
    w_1km = interp_to_agl(w_mass, z_agl, target_z=RADAR_UPDRAFT_AGL_M)
    del w_mass
    return w_1km, z_agl


def compute_w1km_subwindow(
    ds,
    model_type,
    prev_center=None,
    init_hint=None,
    track_radius_km=DEFAULT_TRACK_RADIUS_KM,
):
    """Reads only the needed search window and interpolates 1-km AGL W at Time=0."""
    time_str = _extract_time_str(ds, model_type)
    anchor_center = prev_center if prev_center is not None else init_hint
    if model_type == 'WRF':
        dx = float(ds.attrs['DX']) if 'DX' in ds.attrs else float(1.0 / ds['RDX'][0].to_numpy())
        dy = float(ds.attrs['DY']) if 'DY' in ds.attrs else float(1.0 / ds['RDY'][0].to_numpy())
        ny = int(ds.sizes['south_north'])
        nx = int(ds.sizes['west_east'])
        if nx < BUFFER_NX or ny < BUFFER_NY:
            sys.exit(f"Error: Parent domain ({ny}x{nx}) is smaller than 800x800 buffer ({BUFFER_NY}x{BUFFER_NX}).")

        wy0, wy1, wx0, wx1 = _compute_search_window(ny, nx, dx, dy, anchor_center, track_radius_km)
        w_1km_sub_3d, z_agl = _compute_wrf_z_agl_and_w1km(ds, slice(0, 1), wy0, wy1, wx0, wx1)
        w_1km_sub = w_1km_sub_3d[0]
        del w_1km_sub_3d, z_agl
        return w_1km_sub, dx, dy, ny, nx, wy0, wx0, time_str

    xh = get_cm1_coord_meters(ds, 'xh')
    yh = get_cm1_coord_meters(ds, 'yh')
    zh_var = 'zh' if 'zh' in ds else 'z'
    zh = get_cm1_coord_meters(ds, zh_var)
    dx = float(np.median(np.diff(xh)))
    dy = float(np.median(np.diff(yh)))
    ny = int(yh.size)
    nx = int(xh.size)
    if nx < BUFFER_NX or ny < BUFFER_NY:
        sys.exit(f"Error: Parent domain ({ny}x{nx}) is smaller than 800x800 buffer ({BUFFER_NY}x{BUFFER_NX}).")

    wy0, wy1, wx0, wx1 = _compute_search_window(ny, nx, dx, dy, anchor_center, track_radius_km)
    sub_cm1 = (slice(0, 1), slice(None), slice(wy0, wy1), slice(wx0, wx1))
    if 'winterp' in ds:
        w_mass = _read_var_slice(ds, 'winterp', sub_cm1)
    else:
        w_stag = _read_var_slice(ds, 'w', sub_cm1)
        w_mass = np.float32(0.5) * (w_stag[:, :-1, :, :] + w_stag[:, 1:, :, :])
        del w_stag

    nz = w_mass.shape[1]
    if 'zs' in ds:
        if ds['zs'].ndim == 2:
            zs = _read_var_slice(ds, 'zs', (slice(wy0, wy1), slice(wx0, wx1)))[np.newaxis, :, :]
        else:
            zs = _read_var_slice(ds, 'zs', (slice(0, 1), slice(wy0, wy1), slice(wx0, wx1)))
        z_agl = zh[np.newaxis, :, np.newaxis, np.newaxis] - zs[:, np.newaxis, :, :]
        del zs
        w_1km_sub = interp_to_agl(w_mass, np.broadcast_to(z_agl, w_mass.shape).copy(), target_z=RADAR_UPDRAFT_AGL_M)[0]
    else:
        k_up = int(np.searchsorted(zh, RADAR_UPDRAFT_AGL_M))
        k_dn = max(0, k_up - 1)
        k_up = min(nz - 1, k_up)
        wt = 0.0 if k_up == k_dn else float((RADAR_UPDRAFT_AGL_M - zh[k_dn]) / (zh[k_up] - zh[k_dn]))
        w_1km_sub = (w_mass[0, k_dn, :, :] + np.float32(wt) * (w_mass[0, k_up, :, :] - w_mass[0, k_dn, :, :]))
    del w_mass
    return w_1km_sub, dx, dy, ny, nx, wy0, wx0, time_str


def read_track_csv(track_file):
    """Loads existing rows from a storm track CSV file."""
    with open(track_file, "r", newline="") as f:
        return list(csv.DictReader(f))


def lookup_track_row(track_file, source_file):
    """Looks up precomputed storm bounds for source_file inside track_file."""
    if not os.path.isfile(track_file):
        sys.exit(f"Error: Track file not found: {track_file}")
    rows = read_track_csv(track_file)
    src_abs = os.path.abspath(source_file)
    src_base = os.path.basename(source_file)
    for row in rows:
        row_src = row.get("source_file", "")
        if row_src == source_file or (row_src and os.path.abspath(row_src) == src_abs):
            return row
    for row in rows:
        if row.get("filename", "") == src_base:
            return row
    sys.exit(f"Error: Source file '{source_file}' not found in track file '{track_file}'.")


def bounds_from_track_row(row, ny, nx):
    """Extracts and validates (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak from a CSV row."""
    sy = int(row["sy"])
    ey = int(row["ey"])
    sx = int(row["sx"])
    ex = int(row["ex"])
    piv_j = int(row["piv_j"])
    piv_i = int(row["piv_i"])
    cj = int(row["cj"])
    ci = int(row["ci"])
    w_peak = float(row["w_peak"]) if row.get("w_peak") not in (None, "") else float("nan")
    if (ey - sy) != BUFFER_NY or (ex - sx) != BUFFER_NX:
        sys.exit(f"Error: Invalid buffer dimensions ({ey - sy}x{ex - sx}) in track row for {row.get('filename')}.")
    if sy < 0 or ey > ny or sx < 0 or ex > nx:
        sys.exit(f"Error: Track bounds y=[{sy}:{ey}], x=[{sx}:{ex}] exceed domain ({ny}x{nx}).")
    return (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak


def run_track_only(
    source_files,
    track_file,
    track_radius_km,
    min_track_w,
    resume=False,
    az_shear_file=None,
    use_az_shear=True,
):
    """Pass 1: chronologically tracks the 1-km updraft across source_files and writes storm_track.csv."""
    t0 = time.time()
    explicit_az_shear = az_shear_file is not None
    parent_dir = os.path.dirname(track_file)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    done_keys = set()
    prev_center = None
    has_existing = resume and os.path.isfile(track_file) and os.path.getsize(track_file) > 0
    if has_existing:
        existing_rows = read_track_csv(track_file)
        for row in existing_rows:
            if row.get("source_file"):
                done_keys.add(row["source_file"])
                done_keys.add(os.path.abspath(row["source_file"]))
            if row.get("filename"):
                done_keys.add(row["filename"])
        for row in reversed(existing_rows):
            if row.get("status") != "skipped_empty" and row.get("cj", "-1") not in ("", "-1"):
                prev_center = (int(row["cj"]), int(row["ci"]))
                break
        if prev_center is not None:
            print(
                f"Resuming track '{track_file}' ({len(existing_rows)} existing rows); "
                f"last center=({prev_center[0]}, {prev_center[1]})"
            )
    else:
        existing_rows = []

    mode = "a" if (has_existing and existing_rows) else "w"
    tracked_new = 0
    with open(track_file, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRACK_CSV_FIELDS)
        if mode == "w":
            writer.writeheader()
            f.flush()

        for sf in source_files:
            sf_abs = os.path.abspath(sf)
            sf_base = os.path.basename(sf)
            if resume and (sf in done_keys or sf_abs in done_keys or sf_base in done_keys):
                continue

            with _open_nc_dataset(sf) as ds:
                if _get_num_times(ds) == 0:
                    prev_cj, prev_ci = prev_center if prev_center is not None else (-1, -1)
                    try:
                        mtype = detect_model_type(ds)
                    except Exception:
                        mtype = "UNKNOWN"
                    writer.writerow({
                        "source_file": sf,
                        "filename": sf_base,
                        "time_str": "",
                        "model_type": mtype,
                        "nx": int(ds.sizes.get("west_east", ds.sizes.get("xh", 0))),
                        "ny": int(ds.sizes.get("south_north", ds.sizes.get("yh", 0))),
                        "dx_m": "0",
                        "dy_m": "0",
                        "prev_cj": prev_cj,
                        "prev_ci": prev_ci,
                        "cj": prev_cj,
                        "ci": prev_ci,
                        "sy": -1,
                        "ey": -1,
                        "sx": -1,
                        "ex": -1,
                        "piv_j": -1,
                        "piv_i": -1,
                        "w_peak": "nan",
                        "status": "skipped_empty",
                    })
                    f.flush()
                    print(f"   [skipped_empty] {sf_base}: empty file (Time=0), holding center=({prev_cj}, {prev_ci})")
                    continue

                model_type = detect_model_type(ds)
                init_hint = None
                if prev_center is None:
                    init_hint = resolve_initial_az_shear_hint(
                        ds,
                        sf,
                        model_type,
                        az_shear_file=az_shear_file,
                        explicit_az_shear=explicit_az_shear,
                        use_az_shear=use_az_shear,
                    )
                w_1km_sub, dx, dy, ny, nx, wy0, wx0, time_str = compute_w1km_subwindow(
                    ds,
                    model_type,
                    prev_center=prev_center,
                    init_hint=init_hint,
                    track_radius_km=track_radius_km,
                )

            (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak, status = find_updraft_centroid_and_buffer_bounds(
                w_1km_sub,
                dx,
                dy,
                ny_full=ny,
                nx_full=nx,
                offset_y=wy0,
                offset_x=wx0,
                prev_center=prev_center,
                init_hint=init_hint,
                track_radius_km=track_radius_km,
                min_track_w=min_track_w,
            )

            prev_cj, prev_ci = prev_center if prev_center is not None else (-1, -1)
            writer.writerow({
                "source_file": sf,
                "filename": sf_base,
                "time_str": time_str,
                "model_type": model_type,
                "nx": nx,
                "ny": ny,
                "dx_m": f"{dx:.3f}",
                "dy_m": f"{dy:.3f}",
                "prev_cj": prev_cj,
                "prev_ci": prev_ci,
                "cj": cj,
                "ci": ci,
                "sy": sy,
                "ey": ey,
                "sx": sx,
                "ex": ex,
                "piv_j": piv_j,
                "piv_i": piv_i,
                "w_peak": f"{w_peak:.3f}" if np.isfinite(w_peak) else "nan",
                "status": status,
            })
            f.flush()
            prev_center = (cj, ci)
            tracked_new += 1
            print(f"   [{status}] {sf_base}: (cj={cj}, ci={ci}), w_peak={w_peak:.2f} m/s, buf=[{sy}:{ey}, {sx}:{ex}]")

    print(f"Track saved to {track_file} ({tracked_new} newly tracked in {time.time() - t0:.2f}s)")


def launch_gui_for_dataset(
    out_ds,
    cgrid_conv_3d=None,
    filename_label="",
    conv_sigma=CONV_SMOOTH_SIGMA,
    conv_delta=CONV_DERIV_DELTA,
):
    """Iterates through each time index in out_ds and opens the X11 labeling window."""
    nt = out_ds.sizes['Time']
    dx = float(out_ds.attrs.get('NATIVE_DX_M', 100.0))
    dy = float(out_ds.attrs.get('NATIVE_DY_M', dx))
    u_var = 'U_100M' if 'U_100M' in out_ds.data_vars else 'U10'
    v_var = 'V_100M' if 'V_100M' in out_ds.data_vars else 'V10'

    for t in range(nt):
        piv_j = int(out_ds['PIVOT_J'][t].values)
        piv_i = int(out_ds['PIVOT_I'][t].values)
        conv_slice = cgrid_conv_3d[t] if cgrid_conv_3d is not None else None

        annotator = BoundaryAnnotatorX11(
            theta_rho_2d=out_ds['THETA_RHO'][t].values,
            u_100m_2d=out_ds[u_var][t].values,
            v_100m_2d=out_ds[v_var][t].values,
            refl_1km_2d=out_ds['REFL_1KM'][t].values,
            dx_m=dx,
            dy_m=dy,
            piv_j=piv_j,
            piv_i=piv_i,
            cgrid_conv_2d=conv_slice,
            existing_mask=out_ds['BOUNDARY_MASK'][t].values,
            title_str=f"File: {os.path.basename(filename_label)} (Time index {t})",
            conv_sigma=conv_sigma,
            conv_delta=conv_delta,
        )
        updated_mask = annotator.show_and_get_mask()
        out_ds['BOUNDARY_MASK'][t] = updated_mask
        out_ds['BOUNDARY_MASK'].attrs['description'] = '0=None, 1=LFCB, 2=FFCB, 3=RFGF'
        counts = {cid: int(np.sum(updated_mask == cid)) for cid in [1, 2, 3]}
        print(f"   [Time {t}] Labeled pixel counts -> LFCB(1): {counts[1]}, FFCB(2): {counts[2]}, RFGF(3): {counts[3]}")

#-----------------------------------------------------------------------------------#
#  Main Execution                                                                   #
#-----------------------------------------------------------------------------------#
def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Prepare 800x800 storm-centered WRF/CM1 buffers and optionally label via X11 GUI."
    )
    parser.add_argument("--label-only", action="store_true", help="Open/edit labels on an existing buffer NetCDF.")
    parser.add_argument("--no-gui", action="store_true", help="Batch extraction without opening the X11 GUI.")
    parser.add_argument("--track-only", action="store_true", help="Pass 1: track storm centroid across files into --track-file.")
    parser.add_argument("--track-file", default=None, help="CSV file to write (--track-only) or read bounds from (Pass 2).")
    parser.add_argument("--track-radius-km", type=float, default=DEFAULT_TRACK_RADIUS_KM,
                        help=f"Search radius (km) around previous storm centroid (default: {DEFAULT_TRACK_RADIUS_KM}).")
    parser.add_argument("--min-track-w", type=float, default=DEFAULT_MIN_TRACK_W,
                        help=f"Min 1-km W (m/s) to update track; below holds previous center (default: {DEFAULT_MIN_TRACK_W}).")
    parser.add_argument("--az-shear-file", default=None,
                        help=f"AZ-shear center table (time, i, j) in running dir for d03 first-time lookup (default: ./{DEFAULT_AZ_SHEAR_FILE}).")
    parser.add_argument("--no-az-shear", action="store_true",
                        help="Disable AZ-shear first-time center lookup even for d03 WRF files.")
    parser.add_argument("--conv-sigma", type=float, default=CONV_SMOOTH_SIGMA,
                        help=f"Gaussian smoothing sigma (grid pts) for GUI convergence plot (default: {CONV_SMOOTH_SIGMA}).")
    parser.add_argument("--conv-delta", type=int, default=CONV_DERIV_DELTA,
                        help=f"Centered derivative half-width (+/-delta grid pts) for GUI convergence plot (default: {CONV_DERIV_DELTA}).")
    parser.add_argument("--resume", action="store_true", help="In --track-only mode, skip files already in --track-file.")
    parser.add_argument("paths", nargs="*", help="Input/output file path(s).")
    return parser.parse_args()


def main():
    args = parse_cli_args()

    if args.label_only:
        if len(args.paths) != 1:
            sys.exit(
                "Error: --label-only edits ONE existing 800x800 *_buffer.nc file in-place.\n"
                "  To prepare+label a raw wrfout/CM1 file, omit --label-only:\n"
                "    python prepare_and_label_wrf_cm1.py [source_wrfout] [output_buffer.nc]\n"
                "  To label an existing buffer file:\n"
                "    python prepare_and_label_wrf_cm1.py --label-only [existing_buffer.nc]"
            )
        buf_file = args.paths[0]
        with _open_nc_dataset(buf_file) as ds_in:
            required_vars = {"THETA_RHO", "REFL_1KM", "BOUNDARY_MASK", "PIVOT_J", "PIVOT_I"}
            missing_vars = sorted(required_vars - set(ds_in.data_vars))
            if not any(u in ds_in.data_vars for u in ("U_100M", "U10")):
                missing_vars.append("U_100M")
            if not any(v in ds_in.data_vars for v in ("V_100M", "V10")):
                missing_vars.append("V_100M")
            if missing_vars:
                sys.exit(
                    f"Error: {buf_file} is not a prepared 800x800 buffer NetCDF (missing: {', '.join(missing_vars)}).\n"
                    "If this is a raw wrfout/CM1 file, run without --label-only:\n"
                    f"  python prepare_and_label_wrf_cm1.py {buf_file} output_buffer.nc"
                )
            out_ds = ds_in.load()
        launch_gui_for_dataset(
            out_ds,
            cgrid_conv_3d=None,
            filename_label=buf_file,
            conv_sigma=args.conv_sigma,
            conv_delta=args.conv_delta,
        )
        tmp_file = buf_file + ".tmp"
        encoding = {k: v for k, v in _build_buffer_encoding().items() if k in out_ds.data_vars}
        out_ds.to_netcdf(tmp_file, encoding=encoding, format="NETCDF4", unlimited_dims=['Time'])
        os.replace(tmp_file, buf_file)
        print(f"Updated BOUNDARY_MASK saved to {buf_file}")
        return

    if args.track_only:
        if not args.track_file or len(args.paths) < 1:
            sys.exit(
                "Usage:\n"
                "  python prepare_and_label_wrf_cm1.py --track-only --track-file storm_track.csv [--resume] [source_files...]"
            )
        run_track_only(
            source_files=args.paths,
            track_file=args.track_file,
            track_radius_km=args.track_radius_km,
            min_track_w=args.min_track_w,
            resume=args.resume,
            az_shear_file=args.az_shear_file,
            use_az_shear=not args.no_az_shear,
        )
        return

    if len(args.paths) < 2:
        sys.exit(
            "Usage:\n"
            "  python prepare_and_label_wrf_cm1.py [source_netcdf] [output_buffer.nc]\n"
            "  python prepare_and_label_wrf_cm1.py [source_netcdf] [output_buffer.nc] --no-gui\n"
            "  python prepare_and_label_wrf_cm1.py [source_netcdf] [output_buffer.nc] --no-gui --track-file storm_track.csv\n"
            "  python prepare_and_label_wrf_cm1.py --track-only --track-file storm_track.csv [source_files...]\n"
            "  python prepare_and_label_wrf_cm1.py --label-only [existing_buffer.nc]"
        )

    source_file = args.paths[0]
    output_file = args.paths[1]
    open_gui = not args.no_gui
    track_row = lookup_track_row(args.track_file, source_file) if args.track_file else None
    if track_row is not None and track_row.get("status") == "skipped_empty":
        print(f"   [Skip] Source file marked skipped_empty (Time=0) in {args.track_file}: {source_file}")
        return
    t0 = time.time()

    ds = _open_nc_dataset(source_file)
    if _get_num_times(ds) == 0:
        print(f"   [Skip] Empty file (Time=0): {source_file}")
        ds.close()
        return
    model_type = detect_model_type(ds)
    print(f"Processing [{model_type}] file: {source_file} ...")

    if model_type == 'WRF':
        dx = float(ds.attrs['DX']) if 'DX' in ds.attrs else float(1.0 / ds['RDX'][0].to_numpy())
        dy = float(ds.attrs['DY']) if 'DY' in ds.attrs else float(1.0 / ds['RDY'][0].to_numpy())
        ny = int(ds.sizes['south_north'])
        nx = int(ds.sizes['west_east'])

        if track_row is not None:
            (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak = bounds_from_track_row(track_row, ny, nx)
        else:
            init_hint = resolve_initial_az_shear_hint(
                ds,
                source_file,
                model_type,
                az_shear_file=args.az_shear_file,
                explicit_az_shear=args.az_shear_file is not None,
                use_az_shear=not args.no_az_shear,
            )
            w_1km_sub, _, _, _, _, wy0, wx0, _ = compute_w1km_subwindow(
                ds,
                model_type,
                prev_center=None,
                init_hint=init_hint,
                track_radius_km=args.track_radius_km,
            )
            (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak, _ = find_updraft_centroid_and_buffer_bounds(
                w_1km_sub,
                dx,
                dy,
                ny_full=ny,
                nx_full=nx,
                offset_y=wy0,
                offset_x=wx0,
                init_hint=init_hint,
                track_radius_km=args.track_radius_km,
                min_track_w=args.min_track_w,
            )
            del w_1km_sub

        w_1km, z_agl_buf = _compute_wrf_z_agl_and_w1km(ds, slice(None), sy, ey, sx, ex)

        # 2. Extract 800x800 buffer of z_agl and compute 1-km Reflectivity + Column-Max Reflectivity
        refl_3d_buf = _read_var_slice(ds, 'REFL_10CM', (slice(None), slice(None), slice(sy, ey), slice(sx, ex)))

        if HAS_NUMBA:
            refl_1km, refd_max = _interp_and_colmax_numba(refl_3d_buf, z_agl_buf, RADAR_UPDRAFT_AGL_M)
        else:
            refl_1km = interp_to_agl(refl_3d_buf, z_agl_buf, target_z=RADAR_UPDRAFT_AGL_M)
            refd_max = np.nanmax(refl_3d_buf, axis=1)
        del refl_3d_buf

        # 3. Compute THETA_RHO, TD, U, V, and C-Grid Convergence at 100 m AGL (Fix 1)
        # Slice only the lowest K_MAX_100M vertical levels to keep memory footprint tiny
        k_lim = min(K_MAX_100M, z_agl_buf.shape[1])
        z_agl_low = np.ascontiguousarray(z_agl_buf[:, :k_lim, :, :])
        del z_agl_buf

        low_4d = (slice(None), slice(None, k_lim), slice(sy, ey), slice(sx, ex))

        # 3a. 100-m AGL Density Potential Temperature (THETA_RHO)
        t_low = _read_var_slice(ds, 'T', low_4d)
        qv_low = _read_var_slice(ds, 'QVAPOR', low_4d)
        q_tot_low = qv_low.copy()
        for q_name in ['QCLOUD', 'QRAIN', 'QICE', 'QSNOW', 'QGRAUP', 'QHAIL']:
            if q_name in ds:
                q_tot_low += _read_var_slice(ds, q_name, low_4d)

        rv_over_rd = np.float32(461.6 / 287.0)
        theta_rho_3d = (t_low + np.float32(300.0)) * (np.float32(1.0) + rv_over_rd * qv_low) / (np.float32(1.0) + q_tot_low)
        del t_low, q_tot_low
        theta_rho = interp_to_agl(theta_rho_3d, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del theta_rho_3d

        # 3b. 100-m AGL Dewpoint Temperature (TD, K)
        p_low_hpa = _read_var_slice(ds, 'P', low_4d)
        p_low_hpa += _read_var_slice(ds, 'PB', low_4d)
        p_low_hpa *= np.float32(0.01)
        qv_td_low = np.maximum(qv_low, np.float32(1e-7))
        del qv_low

        e_hpa_low = np.maximum((qv_td_low * p_low_hpa) / (np.float32(0.62197) + qv_td_low), np.float32(1e-5))
        ln_e_low = np.log(e_hpa_low / np.float32(6.112))
        td_3d = (np.float32(243.5) * ln_e_low) / (np.float32(17.67) - ln_e_low) + np.float32(273.15)
        del qv_td_low, p_low_hpa, e_hpa_low, ln_e_low
        td = interp_to_agl(td_3d, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del td_3d

        # 3c. 100-m AGL Winds (U_100M, V_100M) & C-Grid Convergence
        u_stag_low = _read_var_slice(ds, 'U', (slice(None), slice(None, k_lim), slice(sy, ey), slice(sx, ex + 1)))
        v_stag_low = _read_var_slice(ds, 'V', (slice(None), slice(None, k_lim), slice(sy, ey + 1), slice(sx, ex)))

        # C-grid 1*dx horizontal convergence at each model level, then interpolated to 100 m AGL
        du_dx_low = (u_stag_low[:, :, :, 1:] - u_stag_low[:, :, :, :-1]) / np.float32(dx)
        dv_dy_low = (v_stag_low[:, :, 1:, :] - v_stag_low[:, :, :-1, :]) / np.float32(dy)
        conv_3d_low = np.ascontiguousarray(-(du_dx_low + dv_dy_low) * np.float32(1000.0), dtype=np.float32)
        del du_dx_low, dv_dy_low
        cgrid_conv_3d = interp_to_agl(conv_3d_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del conv_3d_low

        # Destagger U and V to mass grid and interpolate to 100 m AGL
        u_mass_low = np.ascontiguousarray(np.float32(0.5) * (u_stag_low[:, :, :, :-1] + u_stag_low[:, :, :, 1:]))
        v_mass_low = np.ascontiguousarray(np.float32(0.5) * (v_stag_low[:, :, :-1, :] + v_stag_low[:, :, 1:, :]))
        del u_stag_low, v_stag_low

        u_100m = interp_to_agl(u_mass_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        v_100m = interp_to_agl(v_mass_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del u_mass_low, v_mass_low, z_agl_low

        dx_grid = np.full_like(refl_1km, np.float32(dx))

    else:
        # ---------------- CM1 Extraction Branch ---------------- #
        xh = get_cm1_coord_meters(ds, 'xh')
        yh = get_cm1_coord_meters(ds, 'yh')
        zh_var = 'zh' if 'zh' in ds else 'z'
        zh = get_cm1_coord_meters(ds, zh_var)

        dx = float(np.median(np.diff(xh)))
        dy = float(np.median(np.diff(yh)))
        ny = int(yh.size)
        nx = int(xh.size)
        nz = int(zh.size)

        if track_row is not None:
            (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak = bounds_from_track_row(track_row, ny, nx)
        else:
            w_1km_sub, _, _, _, _, wy0, wx0, _ = compute_w1km_subwindow(
                ds,
                model_type,
                prev_center=None,
                init_hint=None,
                track_radius_km=args.track_radius_km,
            )
            (sy, ey, sx, ex), (piv_j, piv_i), (cj, ci), w_peak, _ = find_updraft_centroid_and_buffer_bounds(
                w_1km_sub,
                dx,
                dy,
                ny_full=ny,
                nx_full=nx,
                offset_y=wy0,
                offset_x=wx0,
                track_radius_km=args.track_radius_km,
                min_track_w=args.min_track_w,
            )
            del w_1km_sub

        buf_4d = (slice(None), slice(None), slice(sy, ey), slice(sx, ex))
        refl_3d_buf = _read_var_slice(ds, 'dbz', buf_4d)
        nt = refl_3d_buf.shape[0]
        refd_max = np.nanmax(refl_3d_buf, axis=1)
        if 'winterp' in ds:
            w_mass_buf = _read_var_slice(ds, 'winterp', buf_4d)
        else:
            w_stag_buf = _read_var_slice(ds, 'w', buf_4d)
            w_mass_buf = np.float32(0.5) * (w_stag_buf[:, :-1, :, :] + w_stag_buf[:, 1:, :, :])
            del w_stag_buf
        if 'zs' in ds:
            if ds['zs'].ndim == 2:
                zs = _read_var_slice(ds, 'zs', (slice(sy, ey), slice(sx, ex)))[np.newaxis, :, :]
            else:
                zs = _read_var_slice(ds, 'zs', (slice(None), slice(sy, ey), slice(sx, ex)))
            z_agl_full = zh[np.newaxis, :, np.newaxis, np.newaxis] - zs[:, np.newaxis, :, :]
            del zs
            z_agl_buf = np.broadcast_to(z_agl_full, refl_3d_buf.shape).copy()
            del z_agl_full
            refl_1km = interp_to_agl(refl_3d_buf, z_agl_buf, target_z=RADAR_UPDRAFT_AGL_M)
            w_1km = interp_to_agl(w_mass_buf, z_agl_buf, target_z=RADAR_UPDRAFT_AGL_M)
        else:
            k_up = int(np.searchsorted(zh, RADAR_UPDRAFT_AGL_M))
            k_dn = max(0, k_up - 1)
            k_up = min(nz - 1, k_up)
            wt = 0.0 if k_up == k_dn else float((RADAR_UPDRAFT_AGL_M - zh[k_dn]) / (zh[k_up] - zh[k_dn]))
            refl_1km = (refl_3d_buf[:, k_dn, :, :] +
                        np.float32(wt) * (refl_3d_buf[:, k_up, :, :] - refl_3d_buf[:, k_dn, :, :]))
            w_1km = (w_mass_buf[:, k_dn, :, :] +
                     np.float32(wt) * (w_mass_buf[:, k_up, :, :] - w_mass_buf[:, k_dn, :, :]))
        del refl_3d_buf, w_mass_buf

        # 100-m AGL interpolation weights for CM1
        k_lim = min(K_MAX_100M, nz)
        if 'zs' in ds:
            z_agl_low = np.ascontiguousarray(z_agl_buf[:, :k_lim, :, :])
            del z_agl_buf
        else:
            z_agl_low = np.broadcast_to(zh[np.newaxis, :k_lim, np.newaxis, np.newaxis], (nt, k_lim, BUFFER_NY, BUFFER_NX)).copy()

        low_4d = (slice(None), slice(None, k_lim), slice(sy, ey), slice(sx, ex))

        # 100-m AGL THETA_RHO in CM1
        qv_low = _read_var_slice(ds, 'qv', low_4d)
        if 'thrho' in ds:
            theta_rho_low = _read_var_slice(ds, 'thrho', low_4d)
        else:
            th_low = _read_var_slice(ds, 'th', low_4d)
            q_tot_low = qv_low.copy()
            for q_name in ['qc', 'qr', 'qi', 'qs', 'qg', 'qhl']:
                if q_name in ds:
                    q_tot_low += _read_var_slice(ds, q_name, low_4d)
            rv_over_rd = np.float32(461.6 / 287.0)
            theta_rho_low = th_low * (np.float32(1.0) + rv_over_rd * qv_low) / (np.float32(1.0) + q_tot_low)
            del th_low, q_tot_low
        theta_rho = interp_to_agl(theta_rho_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del theta_rho_low

        # 100-m AGL Dewpoint (TD) in CM1
        p_low_hpa = _read_var_slice(ds, 'prs', low_4d) * np.float32(0.01)
        qv_td_low = np.maximum(qv_low, np.float32(1e-7))
        del qv_low
        e_hpa_low = np.maximum((qv_td_low * p_low_hpa) / (np.float32(0.62197) + qv_td_low), np.float32(1e-5))
        ln_e_low = np.log(e_hpa_low / np.float32(6.112))
        td_low = (np.float32(243.5) * ln_e_low) / (np.float32(17.67) - ln_e_low) + np.float32(273.15)
        del qv_td_low, p_low_hpa, e_hpa_low, ln_e_low
        td = interp_to_agl(td_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del td_low

        # 100-m AGL U, V and C-Grid Convergence in CM1
        if 'u' in ds and 'v' in ds:
            u_s_low = _read_var_slice(ds, 'u', (slice(None), slice(None, k_lim), slice(sy, ey), slice(sx, ex + 1)))
            v_s_low = _read_var_slice(ds, 'v', (slice(None), slice(None, k_lim), slice(sy, ey + 1), slice(sx, ex)))
            du_dx_c = (u_s_low[:, :, :, 1:] - u_s_low[:, :, :, :-1]) / np.float32(dx)
            dv_dy_c = (v_s_low[:, :, 1:, :] - v_s_low[:, :, :-1, :]) / np.float32(dy)
            conv_low = np.ascontiguousarray(-(du_dx_c + dv_dy_c) * np.float32(1000.0), dtype=np.float32)
            cgrid_conv_3d = interp_to_agl(conv_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
            u_m_low = np.ascontiguousarray(np.float32(0.5) * (u_s_low[:, :, :, :-1] + u_s_low[:, :, :, 1:]))
            v_m_low = np.ascontiguousarray(np.float32(0.5) * (v_s_low[:, :, :-1, :] + v_s_low[:, :, 1:, :]))
            del u_s_low, v_s_low, conv_low
        else:
            cgrid_conv_3d = None
            u_m_low = _read_var_slice(ds, 'uinterp', low_4d)
            v_m_low = _read_var_slice(ds, 'vinterp', low_4d)

        u_100m = interp_to_agl(u_m_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        v_100m = interp_to_agl(v_m_low, z_agl_low, target_z=NEAR_SFC_AGL_M)
        del u_m_low, v_m_low, z_agl_low

        dx_1d = np.gradient(xh)[sx:ex].astype(np.float32)
        dx_grid = np.broadcast_to(dx_1d[np.newaxis, np.newaxis, :], refl_1km.shape).copy()

    boundary_mask = np.zeros(refl_1km.shape, dtype=np.int8)
    nt = refl_1km.shape[0]

    dims_2d = ('Time', 'south_north', 'west_east')
    out_ds = xr.Dataset(
        data_vars={
            'REFL_1KM':      (dims_2d, refl_1km,      {'units': 'dBZ',   'description': '1-km AGL radar reflectivity'}),
            'REFD_MAX':      (dims_2d, refd_max,      {'units': 'dBZ',   'description': 'Column maximum radar reflectivity'}),
            'THETA_RHO':     (dims_2d, theta_rho,     {'units': 'K',     'description': f'{NEAR_SFC_AGL_M:.0f}-m AGL density potential temperature'}),
            'TD':            (dims_2d, td,            {'units': 'K',     'description': f'{NEAR_SFC_AGL_M:.0f}-m AGL dewpoint temperature'}),
            'U_100M':        (dims_2d, u_100m,        {'units': 'm s-1', 'description': f'{NEAR_SFC_AGL_M:.0f}-m AGL U-wind component'}),
            'V_100M':        (dims_2d, v_100m,        {'units': 'm s-1', 'description': f'{NEAR_SFC_AGL_M:.0f}-m AGL V-wind component'}),
            'W_1KM':         (dims_2d, w_1km,         {'units': 'm s-1', 'description': '1-km AGL vertical velocity'}),
            'DX_GRID':       (dims_2d, dx_grid,       {'units': 'm',     'description': 'Horizontal grid spacing'}),
            'BOUNDARY_MASK': (dims_2d, boundary_mask, {'units': 'class', 'description': '0=None, 1=LFCB, 2=FFCB, 3=RFGF'}),
            'PIVOT_J':       (('Time',), np.full(nt, piv_j, dtype=np.int32)),
            'PIVOT_I':       (('Time',), np.full(nt, piv_i, dtype=np.int32)),
        },
        attrs={
            'SOURCE_MODEL': model_type,
            'NEAR_SFC_AGL_M': np.float32(NEAR_SFC_AGL_M),
            'NATIVE_DX_M': np.float32(dx),
            'NATIVE_DY_M': np.float32(dy),
            'STORM_CENTROID_ORIG_J': np.int32(cj),
            'STORM_CENTROID_ORIG_I': np.int32(ci),
            'BUFFER_START_Y': np.int32(sy),
            'BUFFER_START_X': np.int32(sx),
        }
    )

    ds.close()

    if open_gui:
        if not os.environ.get("DISPLAY"):
            print("   [Warning] No X11 $DISPLAY detected (did you connect with 'ssh -X' or 'ssh -Y'?). Saving unlabeled buffer.")
        else:
            launch_gui_for_dataset(
                out_ds,
                cgrid_conv_3d=cgrid_conv_3d,
                filename_label=source_file,
                conv_sigma=args.conv_sigma,
                conv_delta=args.conv_delta,
            )

    encoding = {k: v for k, v in _build_buffer_encoding().items() if k in out_ds.data_vars}

    out_ds.to_netcdf(output_file, encoding=encoding, format="NETCDF4", unlimited_dims=['Time'])
    print(f"   Saved {output_file} in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
