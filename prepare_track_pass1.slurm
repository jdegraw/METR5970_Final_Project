#!/bin/bash
#SBATCH -J track_wrf
#SBATCH -o logs/track_wrf_%j.out
#SBATCH -e logs/track_wrf_%j.err
#SBATCH -p icx
#SBATCH -A TG-ATM160014
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH -t 01:00:00

# ==============================================================================
# Pass 1 (Storm Tracking) Stampede3 SLURM Script for prepare_and_label_wrf_cm1.py
#
# Runs 1 sequential --track-only worker per ensemble member (all 20 members in
# parallel on 1 ICX node with 4 threads/worker), writing per-member lookup CSVs:
#   <OUT_ROOT>/<EXP_NAME>/<MEMBER>/storm_track.csv
#
# Recommended usage (submits Pass 1 + dependent Pass 2 together):
#   ./submit_experiment.sh AIRVL
#
# Direct Pass 1 sbatch usage:
#   mkdir -p logs
#   sbatch prepare_track_pass1.slurm AIRVL
# ==============================================================================

set -eo pipefail

# --- User-configurable defaults -----------------------------------------------
WORK_ROOT="${WORK_ROOT:-/scratch/09086/jdegraw/Run/WRFEnsemble/WORK/cycle18}"
OUT_ROOT="${OUT_ROOT:-}"             # Defaults to <parent_of_exp_dir>/buffers
CONDA_ENV="${CONDA_ENV:-wrf_prep}"
METENV_PYTHON="${METENV_PYTHON:-}"
CORES_PER_TASK="${CORES_PER_TASK:-4}"
WORKERS_PER_NODE="${WORKERS_PER_NODE:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"  # 1 = --resume existing storm_track.csv; 0 = overwrite
TRACK_RADIUS_KM="${TRACK_RADIUS_KM:-15.0}"
MIN_TRACK_W="${MIN_TRACK_W:-2.0}"
MEMBER_GLOB="${MEMBER_GLOB:-m[0-9]*}"
FILE_GLOB="${FILE_GLOB:-wrfout_d03_*}"
USE_AZ_SHEAR="${USE_AZ_SHEAR:-auto}"
AZ_SHEAR_FILE="${AZ_SHEAR_FILE:-az_shear_center_ij.txt}"
LOG_DIR="${LOG_DIR:-logs}"
# ------------------------------------------------------------------------------

EXP_ARG="${1:-${EXP_NAME:-}}"
if [[ -z "${EXP_ARG}" ]]; then
    echo "Error: No experiment name or directory provided." >&2
    echo "Usage: sbatch $(basename "$0") <CNTRL|AIRV|AIRL|AIRVL|/path/to/exp_dir>" >&2
    exit 1
fi

OUT_ROOT="${2:-${OUT_ROOT}}"
PY_SCRIPT="${3:-${PY_SCRIPT:-}}"
CORES_PER_TASK="${4:-${CORES_PER_TASK}}"
SKIP_EXISTING="${5:-${SKIP_EXISTING}}"
NODE_POOL_SCRIPT="${6:-${NODE_POOL_SCRIPT:-}}"
WORKERS_PER_NODE="${7:-${WORKERS_PER_NODE}}"
TRACK_RADIUS_KM="${8:-${TRACK_RADIUS_KM}}"
MIN_TRACK_W="${9:-${MIN_TRACK_W}}"

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${SUBMIT_DIR}"

if [[ "${USE_AZ_SHEAR}" == "0" || "${FILE_GLOB}" != *d03* ]]; then
    EFFECTIVE_AZ_SHEAR=0
else
    EFFECTIVE_AZ_SHEAR=1
fi

# --- Resolve Experiment & Output Directories ----------------------------------
if [[ -d "${EXP_ARG}" ]]; then
    EXP_DIR="$(cd "${EXP_ARG}" && pwd)"
    EXP_NAME="$(basename "${EXP_DIR}")"
elif [[ -d "${SUBMIT_DIR}/${EXP_ARG}" ]]; then
    EXP_DIR="$(cd "${SUBMIT_DIR}/${EXP_ARG}" && pwd)"
    EXP_NAME="$(basename "${EXP_DIR}")"
elif [[ -d "${WORK_ROOT}/${EXP_ARG}" ]]; then
    EXP_DIR="$(cd "${WORK_ROOT}/${EXP_ARG}" && pwd)"
    EXP_NAME="${EXP_ARG}"
else
    echo "Error: Could not locate experiment directory for '${EXP_ARG}'." >&2
    exit 1
fi

if [[ -z "${OUT_ROOT}" ]]; then
    OUT_ROOT="$(dirname "${EXP_DIR}")/buffers"
fi

mkdir -p "${LOG_DIR}" "${OUT_ROOT}"
OUT_ROOT="$(cd "${OUT_ROOT}" && pwd)"
LOG_DIR="$(cd "${LOG_DIR}" && pwd)"

find_existing_file() {
    local p
    for p in "$@"; do
        if [[ -n "$p" && -f "$p" ]]; then
            printf '%s/%s\n' "$(cd "$(dirname "$p")" && pwd)" "$(basename "$p")"
            return 0
        fi
    done
    return 1
}

if ! PY_SCRIPT="$(find_existing_file "${PY_SCRIPT}" "${SUBMIT_DIR}/prepare_and_label_wrf_cm1.py" "${WORK_ROOT}/prepare_and_label_wrf_cm1.py" "${EXP_DIR}/prepare_and_label_wrf_cm1.py")"; then
    echo "Error: Could not find prepare_and_label_wrf_cm1.py." >&2
    exit 1
fi

if ! NODE_POOL_SCRIPT="$(find_existing_file "${NODE_POOL_SCRIPT}" "${SUBMIT_DIR}/run_node_pool.sh" "${WORK_ROOT}/run_node_pool.sh" "$(dirname "${PY_SCRIPT}")/run_node_pool.sh")"; then
    echo "Error: Could not find run_node_pool.sh." >&2
    exit 1
fi
chmod +x "${NODE_POOL_SCRIPT}" 2>/dev/null || true

# --- Resolve Conda Python Interpreter -----------------------------------------
resolve_target_python() {
    if [[ -n "${METENV_PYTHON}" && -x "${METENV_PYTHON}" ]]; then
        printf '%s\n' "${METENV_PYTHON}"
        return 0
    fi
    if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV}" && -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
        printf '%s\n' "${CONDA_PREFIX}/bin/python"
        return 0
    fi
    local conda_bin="" candidate
    for candidate in \
        "${CONDA_EXE:-}" \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/miniforge3/bin/conda" \
        "${HOME}/mambaforge/bin/conda" \
        "${HOME}/anaconda3/bin/conda" \
        "${WORK:-}/miniconda3/bin/conda" \
        "${WORK:-}/miniconda/bin/conda" \
        "/work2/noaa/uswrp-ouc/jdegraw/miniconda/bin/conda"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            conda_bin="${candidate}"
            break
        fi
    done
    if [[ -n "${conda_bin}" ]]; then
        local hook=""
        if hook="$("${conda_bin}" 'shell.bash' 'hook' 2>/dev/null)"; then
            eval "${hook}"
        elif [[ -f "$(dirname "$(dirname "${conda_bin}")")/etc/profile.d/conda.sh" ]]; then
            # shellcheck source=/dev/null
            . "$(dirname "$(dirname "${conda_bin}")")/etc/profile.d/conda.sh"
        fi
    elif [[ -f "${HOME}/.bashrc" ]]; then
        # shellcheck source=/dev/null
        PS1="" source "${HOME}/.bashrc" >/dev/null 2>&1 || true
    fi
    if [[ "$(type -t conda)" == "function" ]]; then
        conda activate "${CONDA_ENV}"
        command -v python
        return 0
    fi
    return 1
}

if ! METENV_PYTHON="$(resolve_target_python)" || [[ ! -x "${METENV_PYTHON}" ]]; then
    echo "Error: Could not resolve Python in conda environment '${CONDA_ENV}'." >&2
    exit 1
fi

if ! env -u PYTHONPATH -u PYTHONHOME "${METENV_PYTHON}" -c "import numpy, xarray" >/dev/null 2>&1; then
    echo "Error: '${METENV_PYTHON}' cannot import numpy/xarray." >&2
    exit 1
fi

# --- Node List & Workers Per Node ---------------------------------------------
if [[ -n "${SLURM_JOB_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
else
    NODES=("$(hostname -s 2>/dev/null || hostname)")
fi
NUM_NODES=${#NODES[@]}

if [[ -z "${WORKERS_PER_NODE}" ]]; then
    NODE_CPUS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc 2>/dev/null || echo 80)}}"
    NODE_CPUS="${NODE_CPUS%%(*}"
    WORKERS_PER_NODE=$(( NODE_CPUS / CORES_PER_TASK ))
    if (( WORKERS_PER_NODE < 1 )); then
        WORKERS_PER_NODE=1
    fi
fi

# --- Discover Member Directories & Populate 1 Task Per Member -----------------
mapfile -t MEMBER_DIRS < <(
    find -L "${EXP_DIR}" -mindepth 1 -maxdepth 1 -type d -name "${MEMBER_GLOB}" | LC_ALL=C sort
)
if (( ${#MEMBER_DIRS[@]} == 0 )); then
    MEMBER_DIRS=("${EXP_DIR}")
fi

JOB_TAG="${SLURM_JOB_ID:-local}_$$"
QUEUE_DIR="${LOG_DIR}/track_queue_${EXP_NAME}_${JOB_TAG}"
CMD_FILE="${QUEUE_DIR}/commands.txt"
mkdir -p "${QUEUE_DIR}/todo" "${QUEUE_DIR}/doing" "${QUEUE_DIR}/done" "${QUEUE_DIR}/fail" "${QUEUE_DIR}/logs"
: > "${CMD_FILE}"

TRACK_CSVS=()
EXPECTED_COUNTS=()
QUEUED_MEMBERS=0
TOTAL_FILES=0

for mdir in "${MEMBER_DIRS[@]}"; do
    mapfile -t mfiles < <(
        find -L "${mdir}" -maxdepth 1 -type f -name "${FILE_GLOB}" \
            ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
    )
    (( ${#mfiles[@]} == 0 )) && continue

    if [[ "${mdir}" == "${EXP_DIR}" ]]; then
        out_dir="${OUT_ROOT}/${EXP_NAME}"
    else
        out_dir="${OUT_ROOT}/${EXP_NAME}/$(basename "${mdir}")"
    fi
    mkdir -p "${out_dir}"
    track_csv="${out_dir}/storm_track.csv"

    TRACK_CSVS+=("${track_csv}")
    EXPECTED_COUNTS+=("${#mfiles[@]}")
    TOTAL_FILES=$((TOTAL_FILES + ${#mfiles[@]}))

    cmd_parts=(
        env -u PYTHONPATH -u PYTHONHOME -u DISPLAY
        "MPLBACKEND=Agg"
        "NUMBA_NUM_THREADS=${CORES_PER_TASK}"
        "OMP_NUM_THREADS=${CORES_PER_TASK}"
        "OPENBLAS_NUM_THREADS=1"
        "MKL_NUM_THREADS=1"
        "${METENV_PYTHON}" -u "${PY_SCRIPT}"
        "--track-only"
        "--track-file" "${track_csv}"
        "--track-radius-km" "${TRACK_RADIUS_KM}"
        "--min-track-w" "${MIN_TRACK_W}"
    )
    if [[ "${SKIP_EXISTING}" == "1" ]]; then
        cmd_parts+=("--resume")
    fi
    if [[ "${EFFECTIVE_AZ_SHEAR}" == "1" ]]; then
        if [[ -f "${AZ_SHEAR_FILE}" ]]; then
            cmd_parts+=("--az-shear-file" "${AZ_SHEAR_FILE}")
        fi
    else
        cmd_parts+=("--no-az-shear")
    fi
    cmd_parts+=("${mfiles[@]}")

    printf '%q ' "${cmd_parts[@]}" >> "${CMD_FILE}"
    printf '\n' >> "${CMD_FILE}"
    : > "${QUEUE_DIR}/todo/${QUEUED_MEMBERS}"
    QUEUED_MEMBERS=$((QUEUED_MEMBERS + 1))
done

if (( QUEUED_MEMBERS == 0 )); then
    rm -rf "${QUEUE_DIR}"
    echo "Error: No files matched under '${EXP_DIR}' (${MEMBER_GLOB}/${FILE_GLOB})." >&2
    exit 1
fi

echo "============================================================"
echo "SLURM Job ID (Pass1): ${SLURM_JOB_ID:-local}"
echo "Experiment          : ${EXP_NAME} (${EXP_DIR})"
echo "Track Output Root   : ${OUT_ROOT}/${EXP_NAME}"
echo "Allocated Nodes     : ${NUM_NODES} (${NODES[*]})"
echo "Member Tasks        : ${QUEUED_MEMBERS} members (${TOTAL_FILES} total files)"
echo "Workers / Node      : ${WORKERS_PER_NODE} (${CORES_PER_TASK} threads/worker)"
echo "Track Radius / MinW : ${TRACK_RADIUS_KM} km / ${MIN_TRACK_W} m/s (resume=${SKIP_EXISTING})"
echo "File Glob           : ${FILE_GLOB}"
if [[ "${EFFECTIVE_AZ_SHEAR}" == "1" ]]; then
    if [[ -f "${AZ_SHEAR_FILE}" ]]; then
        echo "AZ-Shear Init       : enabled (d03, file=${AZ_SHEAR_FILE})"
    else
        echo "AZ-Shear Init       : enabled for d03, WARNING '${AZ_SHEAR_FILE}' not found in ${SUBMIT_DIR}; using max-W fallback"
    fi
else
    echo "AZ-Shear Init       : disabled (non-d03 or USE_AZ_SHEAR=0)"
fi
echo "Target Python       : ${METENV_PYTHON}"
echo "Start Time          : $(date -Is)"
echo "============================================================"

# --- Launch Node-Pool Coordinators --------------------------------------------
HEAD_SHORT="$(hostname -s 2>/dev/null || hostname)"
NODE_PIDS=()

for (( node_idx = 0; node_idx < NUM_NODES; node_idx++ )); do
    node="${NODES[${node_idx}]}"
    if [[ "${node%%.*}" == "${HEAD_SHORT}" ]]; then
        "${NODE_POOL_SCRIPT}" "${node_idx}" "${NUM_NODES}" "${WORKERS_PER_NODE}" "${CMD_FILE}" "${QUEUE_DIR}" &
        NODE_PIDS+=($!)
    else
        ssh -n -o BatchMode=yes -o ConnectTimeout=30 "${node}" \
            "SLURM_JOB_ID=$(printf '%q' "${SLURM_JOB_ID:-0}") $(printf '%q %q %q %q %q %q' "${NODE_POOL_SCRIPT}" "${node_idx}" "${NUM_NODES}" "${WORKERS_PER_NODE}" "${CMD_FILE}" "${QUEUE_DIR}")" &
        NODE_PIDS+=($!)
    fi
done

NODE_FAIL=0
for pid in "${NODE_PIDS[@]}"; do
    if ! wait "${pid}"; then
        NODE_FAIL=1
    fi
done

# --- Post-Run Track Completeness Check ----------------------------------------
TRACK_ERR=0
for (( i = 0; i < ${#TRACK_CSVS[@]}; i++ )); do
    csv_path="${TRACK_CSVS[$i]}"
    exp_cnt="${EXPECTED_COUNTS[$i]}"
    if [[ ! -s "${csv_path}" ]]; then
        echo "[MISSING TRACK] ${csv_path}" >&2
        TRACK_ERR=1
        continue
    fi
    row_cnt="$(env -u PYTHONPATH -u PYTHONHOME "${METENV_PYTHON}" -c "import csv, sys; print(sum(1 for _ in csv.DictReader(open(sys.argv[1], newline=''))))" "${csv_path}")"
    if (( row_cnt < exp_cnt )); then
        echo "[INCOMPLETE TRACK] ${csv_path}: ${row_cnt} / ${exp_cnt} rows" >&2
        TRACK_ERR=1
    else
        echo "[TRACK OK] ${csv_path}: ${row_cnt} rows"
    fi
done

echo "============================================================"
echo "End Time (Pass 1)   : $(date -Is)"
echo "Queue / Task Logs   : ${QUEUE_DIR}"
echo "============================================================"

if (( NODE_FAIL != 0 || TRACK_ERR != 0 )); then
    echo "Pass 1 storm tracking had failures; exiting non-zero so dependent Pass 2 will not run." >&2
    exit 1
fi
