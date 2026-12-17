#!/bin/bash
set -euo pipefail

# Per-task worker executed across allocated compute nodes.
# Usage:
#   prepare_one_buffer.sh <python_exe> <py_script> <in_file> <out_file> [numba_threads] [skip_existing] [track_file] [use_az_shear] [az_shear_file]

if [[ $# -lt 4 ]]; then
    echo "Usage: $(basename "$0") <python_exe> <py_script> <in_file> <out_file> [numba_threads] [skip_existing] [track_file] [use_az_shear] [az_shear_file]" >&2
    exit 1
fi

METENV_PYTHON="$1"
PY_SCRIPT="$2"
IN_FILE="$3"
OUT_FILE="$4"
NUMBA_THREADS="${5:-4}"
SKIP_EXISTING="${6:-1}"
TRACK_FILE="${7:-}"
USE_AZ_SHEAR="${8:-auto}"
AZ_SHEAR_FILE="${9:-az_shear_center_ij.txt}"

if [[ "${SKIP_EXISTING}" == "1" && -s "${OUT_FILE}" ]]; then
    echo "[SKIP] Existing output: ${OUT_FILE}"
    exit 0
fi

OUT_DIR="$(dirname "${OUT_FILE}")"
OUT_NAME="$(basename "${OUT_FILE}")"
mkdir -p "${OUT_DIR}"

# Isolate conda Python from any inherited PYTHONPATH/PYTHONHOME,
# disable X11 GUI, and pin Numba/BLAS threads to match worker allocation.
unset PYTHONPATH PYTHONHOME DISPLAY
export MPLBACKEND="Agg"
export NUMBA_NUM_THREADS="${NUMBA_THREADS}"
export OMP_NUM_THREADS="${NUMBA_THREADS}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
TMP_FILE="${OUT_DIR}/.${OUT_NAME}.tmp.${SLURM_JOB_ID:-0}.${HOST_SHORT}.$$.nc"
cleanup() {
    rm -f "${TMP_FILE}"
}
trap cleanup EXIT

PY_ARGS=("${PY_SCRIPT}" "${IN_FILE}" "${TMP_FILE}" "--no-gui")
if [[ -n "${TRACK_FILE}" ]]; then
    PY_ARGS+=("--track-file" "${TRACK_FILE}")
fi

IN_BASE="$(basename "${IN_FILE}")"
if [[ "${USE_AZ_SHEAR}" == "0" ]] || [[ "${USE_AZ_SHEAR}" == "auto" && "${IN_BASE}" != *d03* ]]; then
    PY_ARGS+=("--no-az-shear")
elif [[ -z "${TRACK_FILE}" && "${IN_BASE}" == *d03* && -n "${AZ_SHEAR_FILE}" && -f "${AZ_SHEAR_FILE}" ]]; then
    PY_ARGS+=("--az-shear-file" "${AZ_SHEAR_FILE}")
fi

echo "[START $(date -Is)] host=${HOST_SHORT} threads=${NUMBA_THREADS} in=${IN_FILE}"
"${METENV_PYTHON}" -u "${PY_ARGS[@]}"
if [[ -f "${TMP_FILE}" ]]; then
    mv -f "${TMP_FILE}" "${OUT_FILE}"
    echo "[DONE  $(date -Is)] out=${OUT_FILE}"
else
    echo "[SKIP  $(date -Is)] No output created (empty Time=0 source): in=${IN_FILE}"
fi
