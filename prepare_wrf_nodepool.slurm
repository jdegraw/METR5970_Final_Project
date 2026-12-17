#!/bin/bash
#SBATCH -J prep_wrf_buf
#SBATCH -o logs/prep_wrf_buf_%j.out
#SBATCH -e logs/prep_wrf_buf_%j.err
#SBATCH -p icx
#SBATCH -A TG-ATM160014
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH -t 03:00:00

# ==============================================================================
# Stampede3 (ICX) Multi-Node Worker-Pool Script for prepare_and_label_wrf_cm1.py
#
# Launches ONE coordinator per allocated node (local on node 0, 1 SSH channel
# per remote node) and runs (CPUS_PER_NODE / CORES_PER_TASK) concurrent local
# workers per node (default: 80 / 4 = 20 workers/node, 80 total across 4 nodes).
# Workers dynamically claim tasks via atomic rename (mv) on /scratch, avoiding
# PyLauncher/Paramiko's OpenSSH MaxSessions=10 limit while preserving dynamic
# cross-node load balancing.
#
# Recommended usage:
#   ./submit_experiment.sh AIRVL
#
# Direct sbatch usage (ensure logs/ exists first):
#   mkdir -p logs
#   sbatch prepare_wrf_nodepool.slurm AIRVL
# ==============================================================================

set -eo pipefail

# --- User-configurable defaults -----------------------------------------------
WORK_ROOT="${WORK_ROOT:-/scratch/09086/jdegraw/Run/WRFEnsemble/WORK/cycle18}"
OUT_ROOT="${OUT_ROOT:-}"             # Defaults to <parent_of_exp_dir>/buffers
CONDA_ENV="${CONDA_ENV:-wrf_prep}"
METENV_PYTHON="${METENV_PYTHON:-}"   # Optional explicit path to target python
CORES_PER_TASK="${CORES_PER_TASK:-4}" # NUMBA_NUM_THREADS per worker (80 / 4 = 20 workers/node)
WORKERS_PER_NODE="${WORKERS_PER_NODE:-}" # Optional explicit override; else derived from node cores
SKIP_EXISTING="${SKIP_EXISTING:-1}"  # 1 = resume/skip existing *_buffer.nc; 0 = overwrite
USE_TRACK_FILE="${USE_TRACK_FILE:-1}" # 1 = use Pass 1 storm_track.csv lookup; 0 = untracked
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
WORKER_SCRIPT="${4:-${WORKER_SCRIPT:-}}"
CORES_PER_TASK="${5:-${CORES_PER_TASK}}"
SKIP_EXISTING="${6:-${SKIP_EXISTING}}"
NODE_POOL_SCRIPT="${7:-${NODE_POOL_SCRIPT:-}}"
WORKERS_PER_NODE="${8:-${WORKERS_PER_NODE}}"
USE_TRACK_FILE="${9:-${USE_TRACK_FILE}}"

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
    echo "Checked '${EXP_ARG}', '${SUBMIT_DIR}/${EXP_ARG}', and '${WORK_ROOT}/${EXP_ARG}'." >&2
    exit 1
fi

if [[ -z "${OUT_ROOT}" ]]; then
    OUT_ROOT="$(dirname "${EXP_DIR}")/buffers"
fi

mkdir -p "${LOG_DIR}" "${OUT_ROOT}"
OUT_ROOT="$(cd "${OUT_ROOT}" && pwd)"
LOG_DIR="$(cd "${LOG_DIR}" && pwd)"

# --- Resolve Helper Scripts ---------------------------------------------------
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
    echo "Error: Could not find prepare_and_label_wrf_cm1.py. Pass PY_SCRIPT=/path/to/prepare_and_label_wrf_cm1.py." >&2
    exit 1
fi

if ! WORKER_SCRIPT="$(find_existing_file "${WORKER_SCRIPT}" "${SUBMIT_DIR}/prepare_one_buffer.sh" "${WORK_ROOT}/prepare_one_buffer.sh" "$(dirname "${PY_SCRIPT}")/prepare_one_buffer.sh")"; then
    echo "Error: Could not find prepare_one_buffer.sh." >&2
    exit 1
fi

if ! NODE_POOL_SCRIPT="$(find_existing_file "${NODE_POOL_SCRIPT}" "${SUBMIT_DIR}/run_node_pool.sh" "${WORK_ROOT}/run_node_pool.sh" "$(dirname "${PY_SCRIPT}")/run_node_pool.sh")"; then
    echo "Error: Could not find run_node_pool.sh." >&2
    exit 1
fi

chmod +x "${WORKER_SCRIPT}" "${NODE_POOL_SCRIPT}" 2>/dev/null || true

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

    local conda_bin=""
    local candidate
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
    echo "Activate '${CONDA_ENV}' before submitting or set METENV_PYTHON=/path/to/envs/${CONDA_ENV}/bin/python." >&2
    exit 1
fi

if ! env -u PYTHONPATH -u PYTHONHOME "${METENV_PYTHON}" -c "import numpy, xarray" >/dev/null 2>&1; then
    echo "Error: '${METENV_PYTHON}' cannot import numpy/xarray." >&2
    exit 1
fi

# --- Determine Node List & Workers Per Node -----------------------------------
if [[ -n "${SLURM_JOB_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
else
    NODES=("$(hostname -s 2>/dev/null || hostname)")
fi
NUM_NODES=${#NODES[@]}

if [[ -z "${WORKERS_PER_NODE}" ]]; then
    NODE_CPUS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc 2>/dev/null || echo 80)}}"
    # Strip SLURM suffix like "80(x4)" if present
    NODE_CPUS="${NODE_CPUS%%(*}"
    WORKERS_PER_NODE=$(( NODE_CPUS / CORES_PER_TASK ))
    if (( WORKERS_PER_NODE < 1 )); then
        WORKERS_PER_NODE=1
    fi
fi

# --- Discover Input Files & Populate Atomic Queue -----------------------------
mapfile -t INPUT_FILES < <(
    find -L "${EXP_DIR}" -mindepth 2 -maxdepth 2 -type f -path "${EXP_DIR}/${MEMBER_GLOB}/${FILE_GLOB}" \
        ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
)

if (( ${#INPUT_FILES[@]} == 0 )); then
    mapfile -t INPUT_FILES < <(
        find -L "${EXP_DIR}" -maxdepth 1 -type f -name "${FILE_GLOB}" \
            ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
    )
fi

TOTAL_FILES=${#INPUT_FILES[@]}
if (( TOTAL_FILES == 0 )); then
    echo "Error: No files matched under '${EXP_DIR}' (${MEMBER_GLOB}/${FILE_GLOB})." >&2
    exit 1
fi

JOB_TAG="${SLURM_JOB_ID:-local}_$$"
QUEUE_DIR="${LOG_DIR}/queue_${EXP_NAME}_${JOB_TAG}"
CMD_FILE="${QUEUE_DIR}/commands.txt"
mkdir -p "${QUEUE_DIR}/todo" "${QUEUE_DIR}/doing" "${QUEUE_DIR}/done" "${QUEUE_DIR}/fail" "${QUEUE_DIR}/logs"
: > "${CMD_FILE}"

declare -A SKIP_EMPTY_MAP=()
if [[ "${USE_TRACK_FILE}" == "1" ]]; then
    mapfile -t EMPTY_KEYS < <(
        env -u PYTHONPATH -u PYTHONHOME "${METENV_PYTHON}" - "${OUT_ROOT}/${EXP_NAME}" <<'PYEOF'
import csv, glob, os, sys
root = sys.argv[1]
for csv_path in sorted(glob.glob(os.path.join(root, "**", "storm_track.csv"), recursive=True)):
    out_dir = os.path.dirname(csv_path)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "skipped_empty":
                if row.get("source_file"):
                    print(row["source_file"])
                if row.get("filename"):
                    print(f"{out_dir}::{row['filename']}")
PYEOF
    )
    for k in "${EMPTY_KEYS[@]}"; do
        [[ -n "$k" ]] && SKIP_EMPTY_MAP["$k"]=1
    done
fi

EXPECTED_OUTPUTS=()
QUEUED_COUNT=0
SKIPPED_COUNT=0
EMPTY_SKIPPED_COUNT=0

for in_file in "${INPUT_FILES[@]}"; do
    rel_path="${in_file#${EXP_DIR}/}"
    rel_dir="$(dirname "${rel_path}")"
    in_base="$(basename "${in_file}")"
    if [[ "${rel_dir}" == "." ]]; then
        out_dir="${OUT_ROOT}/${EXP_NAME}"
    else
        out_dir="${OUT_ROOT}/${EXP_NAME}/${rel_dir}"
    fi
    out_file="${out_dir}/${in_base%.nc}_buffer.nc"

    if [[ -n "${SKIP_EMPTY_MAP[${in_file}]:-}" || -n "${SKIP_EMPTY_MAP[${out_dir}::${in_base}]:-}" ]]; then
        EMPTY_SKIPPED_COUNT=$((EMPTY_SKIPPED_COUNT + 1))
        continue
    fi

    EXPECTED_OUTPUTS+=("${out_file}")

    if [[ "${SKIP_EXISTING}" == "1" && -s "${out_file}" ]]; then
        SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
        continue
    fi

    mkdir -p "${out_dir}"
    track_arg=""
    if [[ "${USE_TRACK_FILE}" == "1" ]]; then
        track_arg="${out_dir}/storm_track.csv"
        if [[ ! -s "${track_arg}" ]]; then
            echo "Error: Missing Pass 1 storm track file: ${track_arg}" >&2
            echo "Run Pass 1 (prepare_track_pass1.slurm) first or pass USE_TRACK_FILE=0 / --no-track." >&2
            exit 1
        fi
    fi

    printf '%q %q %q %q %q %q %q %q %q %q\n' \
        "${WORKER_SCRIPT}" \
        "${METENV_PYTHON}" \
        "${PY_SCRIPT}" \
        "${in_file}" \
        "${out_file}" \
        "${CORES_PER_TASK}" \
        "${SKIP_EXISTING}" \
        "${track_arg}" \
        "${EFFECTIVE_AZ_SHEAR}" \
        "${AZ_SHEAR_FILE}" >> "${CMD_FILE}"
    : > "${QUEUE_DIR}/todo/${QUEUED_COUNT}"
    QUEUED_COUNT=$((QUEUED_COUNT + 1))
done

echo "============================================================"
echo "SLURM Job ID (Pass2): ${SLURM_JOB_ID:-local}"
echo "Experiment          : ${EXP_NAME} (${EXP_DIR})"
echo "Output Root         : ${OUT_ROOT}/${EXP_NAME}"
echo "Allocated Nodes     : ${NUM_NODES} (${NODES[*]})"
echo "Workers / Node      : ${WORKERS_PER_NODE} (${CORES_PER_TASK} threads/worker; $((NUM_NODES * WORKERS_PER_NODE)) total workers)"
echo "Target Python       : ${METENV_PYTHON}"
echo "Processor Script    : ${PY_SCRIPT}"
echo "Track Lookup        : $( [[ "${USE_TRACK_FILE}" == "1" ]] && echo "enabled (storm_track.csv)" || echo "disabled" )"
echo "File Glob           : ${FILE_GLOB}"
echo "AZ-Shear Init       : $( [[ "${EFFECTIVE_AZ_SHEAR}" == "1" ]] && echo "d03 (${AZ_SHEAR_FILE})" || echo "disabled" )"
echo "Matched Files       : ${TOTAL_FILES} (queued: ${QUEUED_COUNT}, already done: ${SKIPPED_COUNT}, skipped empty Time=0: ${EMPTY_SKIPPED_COUNT})"
echo "Queue Dir           : ${QUEUE_DIR}"
echo "Start Time          : $(date -Is)"
echo "============================================================"

if (( QUEUED_COUNT == 0 )); then
    rm -rf "${QUEUE_DIR}"
    echo "All ${TOTAL_FILES} output buffer files already exist. Nothing to run."
    exit 0
fi

# --- Launch 1 Node-Pool Coordinator Per Allocated Node ------------------------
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

# --- Post-Run Completeness Check ----------------------------------------------
DONE_COUNT=0
MISSING_FILES=()
for out_file in "${EXPECTED_OUTPUTS[@]}"; do
    if [[ -s "${out_file}" ]]; then
        DONE_COUNT=$((DONE_COUNT + 1))
    else
        MISSING_FILES+=("${out_file}")
    fi
done

echo "============================================================"
echo "End Time            : $(date -Is)"
echo "Completed Buffers   : ${DONE_COUNT} / ${#EXPECTED_OUTPUTS[@]} (skipped empty Time=0: ${EMPTY_SKIPPED_COUNT})"
echo "Missing / Failed    : ${#MISSING_FILES[@]}"
echo "Queue / Task Logs   : ${QUEUE_DIR}"
echo "============================================================"

if (( ${#MISSING_FILES[@]} > 0 || NODE_FAIL != 0 )); then
    echo "Some tasks failed or did not finish (resubmit with SKIP_EXISTING=1 to retry only missing files)." >&2
    if (( ${#MISSING_FILES[@]} > 0 )); then
        printf '  %s\n' "${MISSING_FILES[@]:0:20}" >&2
    fi
    exit 1
fi
