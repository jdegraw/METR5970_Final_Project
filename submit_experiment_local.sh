#!/bin/bash
set -euo pipefail

# ==============================================================================
# Local (non-SLURM) two-pass workflow for prepare_and_label_wrf_cm1.py on
# deterministic ensemble-mean-initialized forecasts across DA cycles
# (default: /unsa1/jdegraw/Forecast_Results/<EXP>/cycle{17..25}/mamean):
#   Pass 1: tracks storm centroid chronologically per cycle/mamean using the
#     same AZ-shear + 1-km updraft centroid method as submit_experiment.sh,
#     writing <out_root>/<EXP>/cycle<N>/mamean/storm_track.csv
#   Pass 2: extracts 800x800 buffers in parallel across a local worker pool
#     using prepare_one_buffer.sh and the Pass 1 storm_track.csv lookup
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_SCRIPT="${SCRIPT_DIR}/prepare_one_buffer.sh"
PY_SCRIPT="${PY_SCRIPT:-${SCRIPT_DIR}/prepare_and_label_wrf_cm1.py}"

DEFAULT_WORK_ROOT="/unsa1/jdegraw/Forecast_Results"
WORK_ROOT=""
OUT_ROOT=""
LOG_DIR="logs"

START_CYCLE=17
END_CYCLE=25
CYCLES_SPEC=""
SUBDIR="mamean"

# Pass 1 (storm tracking) defaults — identical to submit_experiment.sh
TRACK_RADIUS_KM="15.0"
MIN_TRACK_W="2.0"

# Local worker pool defaults
CORES_PER_TASK=4
WORKERS=""
SKIP_EXISTING=1
DOMAIN="d03"
FILE_GLOB="wrfout_${DOMAIN}_*"
USE_AZ_SHEAR="${USE_AZ_SHEAR:-auto}"
AZ_SHEAR_FILE="${AZ_SHEAR_FILE:-az_shear_center_ij.txt}"
EXPLICIT_AZ_SHEAR=0
CONDA_ENV="${CONDA_ENV:-}"
EXPLICIT_CONDA_ENV=0

RUN_PASS1=1
RUN_PASS2=1
USE_TRACK_FILE=1
DRY_RUN=0
RUN_ALL=0
EXPERIMENTS=()

ALL_DEFAULT_EXPS=(
    "CNTRL_20241020"
    "AIRV_20241125"
    "AIRL_20241028"
    "AIRVL_20241023"
    "AIRVL_plusULM_20241210"
)

usage() {
    cat <<EOF
Usage:
  $(basename "$0") [OPTIONS] <EXP_NAME_OR_DIR> [EXP_NAME_OR_DIR ...]
  $(basename "$0") [OPTIONS] --all

Experiments / Targets:
  Experiment name or path under ${DEFAULT_WORK_ROOT}
  (e.g. AIRVL_20241023, AIRVL, CNTRL_20241020, AIRV_20241125, AIRL_20241028,
   or a direct cycle/mamean directory such as
   /unsa1/jdegraw/Forecast_Results/AIRVL_20241023/cycle18/mamean)

Cycle & Directory Options:
      --cycles SPEC         Cycle list/ranges (e.g. "17..25", "17-25", "17,19,21")
                            (default: ${START_CYCLE}..${END_CYCLE})
      --start-cycle N       First DA cycle when --cycles is not set (default: ${START_CYCLE})
      --end-cycle N         Last DA cycle when --cycles is not set (default: ${END_CYCLE})
      --subdir NAME         Subdirectory inside each cycleN dir (default: "${SUBDIR}";
                            pass "" if wrfout files sit directly in cycleN/)
  -w, --work-root DIR       Root containing experiment dirs
                            (default: ./ if <EXP> exists here, else ${DEFAULT_WORK_ROOT})
  -o, --out-root DIR        Output buffer root (default: <work_root>/buffers)

Two-Pass & Storm-Tracking Options (matches submit_experiment.sh):
      --pass1-only          Run only Pass 1 (storm tracking -> storm_track.csv)
      --pass2-only          Run only Pass 2 (buffer extraction using existing storm_track.csv)
      --no-track            Skip Pass 1 and run Pass 2 untracked (single-pass mode)
      --track-radius-km R   Search radius (km) around prior storm center (default: ${TRACK_RADIUS_KM})
      --min-track-w W       Min 1-km W (m/s) before holding prior center (default: ${MIN_TRACK_W})
      --domain DOM          WRF domain selector: d01, d02, or d03 (default: "${DOMAIN}")
      --file-glob GLOB      Input WRF file glob (default: "${FILE_GLOB}")
      --az-shear-file FILE  AZ-shear center table for d03 first-time lookup
                            (default: "${AZ_SHEAR_FILE}", auto-checked in cwd, script dir,
                             and ~/wrf_plotting_improved/)
      --no-az-shear         Disable AZ-shear first-time center lookup even for d03

Local Execution & Environment Options:
  -j, --workers N           Concurrent local worker processes (default: auto from CPU cores)
  -c, --cores-per-task N    Threads (NUMBA_NUM_THREADS) per worker (default: ${CORES_PER_TASK})
      --conda-env NAME      Conda env name (default: active non-base env, else wrf_prep/metenv)
      --py-script PATH      Path to prepare_and_label_wrf_cm1.py
      --log-dir DIR         Log directory for local worker queues (default: "${LOG_DIR}")
      --overwrite           Recompute tracks and *_buffer.nc files (default: resume/skip existing)
      --all                 Run all default forecast experiments found under work root
      --dry-run             Inspect cycle counts, paths, and print commands without running
  -h, --help                Show this help message

Examples:
  # Dry-run cycles 17..25 mamean for AIRVL_20241023
  ./$(basename "$0") --dry-run AIRVL_20241023

  # Run Pass 1 + Pass 2 locally on AIRVL_20241023 cycles 17..25 (mamean)
  ./$(basename "$0") AIRVL_20241023

  # Run all forecast experiments with 12 workers and 4 threads each
  ./$(basename "$0") -j 12 -c 4 --all
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -w|--work-root)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            WORK_ROOT="$2"
            shift 2
            ;;
        -o|--out-root)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            OUT_ROOT="$2"
            shift 2
            ;;
        --cycles)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            CYCLES_SPEC="$2"
            shift 2
            ;;
        --start-cycle)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            START_CYCLE="$2"
            shift 2
            ;;
        --end-cycle)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            END_CYCLE="$2"
            shift 2
            ;;
        --subdir)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            SUBDIR="$2"
            shift 2
            ;;
        -j|--workers)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            WORKERS="$2"
            shift 2
            ;;
        -c|--cores-per-task)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            CORES_PER_TASK="$2"
            shift 2
            ;;
        --conda-env)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            CONDA_ENV="$2"
            EXPLICIT_CONDA_ENV=1
            shift 2
            ;;
        --py-script)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            PY_SCRIPT="$2"
            shift 2
            ;;
        --domain)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            DOMAIN="$2"
            FILE_GLOB="wrfout_${DOMAIN}_*"
            shift 2
            ;;
        --file-glob)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            FILE_GLOB="$2"
            shift 2
            ;;
        --az-shear-file)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            AZ_SHEAR_FILE="$2"
            EXPLICIT_AZ_SHEAR=1
            shift 2
            ;;
        --no-az-shear)
            USE_AZ_SHEAR=0
            shift
            ;;
        --log-dir)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            LOG_DIR="$2"
            shift 2
            ;;
        --track-radius-km)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            TRACK_RADIUS_KM="$2"
            shift 2
            ;;
        --min-track-w)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            MIN_TRACK_W="$2"
            shift 2
            ;;
        --pass1-only)
            RUN_PASS1=1
            RUN_PASS2=0
            USE_TRACK_FILE=1
            shift
            ;;
        --pass2-only)
            RUN_PASS1=0
            RUN_PASS2=1
            USE_TRACK_FILE=1
            shift
            ;;
        --no-track)
            RUN_PASS1=0
            RUN_PASS2=1
            USE_TRACK_FILE=0
            shift
            ;;
        --overwrite)
            SKIP_EXISTING=0
            shift
            ;;
        --all)
            RUN_ALL=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Error: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            EXPERIMENTS+=("$1")
            shift
            ;;
    esac
done

if [[ -n "${OUT_ROOT}" && "${OUT_ROOT}" != /* ]]; then
    OUT_ROOT="$(pwd)/${OUT_ROOT#./}"
fi

# Validate numeric inputs
if ! [[ "${CORES_PER_TASK}" =~ ^[0-9]+$ && "${CORES_PER_TASK}" -ge 1 ]]; then
    echo "Error: --cores-per-task must be a positive integer (got '${CORES_PER_TASK}')." >&2
    exit 1
fi
if [[ -n "${WORKERS}" ]] && ! [[ "${WORKERS}" =~ ^[0-9]+$ && "${WORKERS}" -ge 1 ]]; then
    echo "Error: --workers must be a positive integer (got '${WORKERS}')." >&2
    exit 1
fi

parse_cycles() {
    local spec="$1"
    local token lo hi c
    local -a out=()
    local -A seen=()
    IFS=',' read -ra tokens <<< "${spec}"
    for token in "${tokens[@]}"; do
        token="${token//[[:space:]]/}"
        [[ -z "${token}" ]] && continue
        if [[ "${token}" =~ ^([0-9]+)(\.\.|-|\:)([0-9]+)$ ]]; then
            lo="${BASH_REMATCH[1]}"
            hi="${BASH_REMATCH[3]}"
            if (( lo > hi )); then
                echo "Error: Invalid cycle range '${token}'." >&2
                return 1
            fi
            for (( c = lo; c <= hi; c++ )); do
                if [[ -z "${seen[$c]:-}" ]]; then
                    out+=("$c")
                    seen[$c]=1
                fi
            done
        elif [[ "${token}" =~ ^[0-9]+$ ]]; then
            if [[ -z "${seen[$token]:-}" ]]; then
                out+=("${token}")
                seen[${token}]=1
            fi
        else
            echo "Error: Unrecognized cycle specification '${token}'." >&2
            return 1
        fi
    done
    if (( ${#out[@]} == 0 )); then
        echo "Error: Cycle list is empty." >&2
        return 1
    fi
    printf '%s\n' "${out[@]}"
}

if [[ -n "${CYCLES_SPEC}" ]]; then
    mapfile -t CYCLES < <(parse_cycles "${CYCLES_SPEC}")
else
    if ! [[ "${START_CYCLE}" =~ ^[0-9]+$ && "${END_CYCLE}" =~ ^[0-9]+$ ]] || (( START_CYCLE > END_CYCLE )); then
        echo "Error: Invalid cycle range ${START_CYCLE}..${END_CYCLE}." >&2
        exit 1
    fi
    CYCLES=()
    for (( c = START_CYCLE; c <= END_CYCLE; c++ )); do
        CYCLES+=("${c}")
    done
fi

for req in "${WORKER_SCRIPT}" "${PY_SCRIPT}"; do
    if [[ ! -f "${req}" ]]; then
        echo "Error: Required file not found: ${req}" >&2
        exit 1
    fi
done
chmod +x "${WORKER_SCRIPT}" 2>/dev/null || true

# Determine local CPU budget & worker concurrency
TOTAL_CPUS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 16)"
if [[ -z "${WORKERS}" ]]; then
    # Default to half of logical CPUs divided by threads/worker (capped at 18)
    # so shared workstations keep headroom unless overridden with -j/--workers.
    WORKERS=$(( (TOTAL_CPUS / 2) / CORES_PER_TASK ))
    if (( WORKERS < 1 )); then
        WORKERS=1
    elif (( WORKERS > 18 )); then
        WORKERS=18
    fi
fi

# Resolve Python interpreter capable of importing numpy, xarray, netCDF4
python_has_deps() {
    local py="$1"
    [[ -n "${py}" && -x "${py}" ]] || return 1
    env -u PYTHONPATH -u PYTHONHOME "${py}" -c "import numpy, xarray, netCDF4" >/dev/null 2>&1
}

find_conda_base_dirs() {
    local dirs=() d
    for d in \
        "${HOME}/.conda" \
        "/usr/local/miniconda3" \
        "${HOME}/miniconda3" \
        "${HOME}/miniforge3" \
        "${HOME}/mambaforge" \
        "${HOME}/anaconda3" \
        "${WORK:-}/miniconda3" \
        "${WORK:-}/miniconda"; do
        [[ -n "${d}" && -d "${d}" ]] && dirs+=("${d}")
    done
    if [[ -n "${CONDA_EXE:-}" ]]; then
        dirs+=("$(dirname "$(dirname "${CONDA_EXE}")")")
    fi
    printf '%s\n' "${dirs[@]}" | awk '!seen[$0]++'
}

resolve_target_python() {
    if [[ -n "${METENV_PYTHON:-}" ]] && python_has_deps "${METENV_PYTHON}"; then
        printf '%s\n' "${METENV_PYTHON}"
        return 0
    fi

    local candidates=()
    if (( EXPLICIT_CONDA_ENV == 1 )); then
        if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV}" && -n "${CONDA_PREFIX:-}" ]]; then
            candidates+=("${CONDA_PREFIX}/bin/python")
        fi
        while IFS= read -r base_dir; do
            candidates+=("${base_dir}/envs/${CONDA_ENV}/bin/python")
        done < <(find_conda_base_dirs)
    else
        if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" && -n "${CONDA_PREFIX:-}" ]]; then
            candidates+=("${CONDA_PREFIX}/bin/python")
        fi
        local env_name
        for env_name in wrf_prep metenv; do
            while IFS= read -r base_dir; do
                candidates+=("${base_dir}/envs/${env_name}/bin/python")
            done < <(find_conda_base_dirs)
        done
        if command -v python3 >/dev/null 2>&1; then
            candidates+=("$(command -v python3)")
        fi
    fi

    local cand
    for cand in "${candidates[@]}"; do
        if python_has_deps "${cand}"; then
            printf '%s\n' "${cand}"
            return 0
        fi
    done

    # Fallback: try activating conda if environments live in a custom envs_dirs
    local conda_bin=""
    local c_cand
    for c_cand in \
        "$(command -v conda 2>/dev/null || true)" \
        "${CONDA_EXE:-}" \
        "/usr/local/miniconda3/bin/conda" \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/miniforge3/bin/conda"; do
        if [[ -n "${c_cand}" && -x "${c_cand}" ]]; then
            conda_bin="${c_cand}"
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
    fi
    if [[ "$(type -t conda)" == "function" ]]; then
        local try_envs=()
        if (( EXPLICIT_CONDA_ENV == 1 )); then
            try_envs=("${CONDA_ENV}")
        else
            try_envs=("wrf_prep" "metenv")
        fi
        local ename py_found
        for ename in "${try_envs[@]}"; do
            if conda activate "${ename}" >/dev/null 2>&1; then
                py_found="$(command -v python 2>/dev/null || true)"
                if python_has_deps "${py_found}"; then
                    printf '%s\n' "${py_found}"
                    return 0
                fi
            fi
        done
    fi
    return 1
}

METENV_PYTHON=""
if METENV_PYTHON="$(resolve_target_python)"; then
    export METENV_PYTHON
else
    if (( DRY_RUN == 1 )); then
        echo "[Warning] Could not resolve a Python interpreter with numpy/xarray/netCDF4 (try --conda-env metenv)." >&2
        METENV_PYTHON="python3"
    else
        echo "Error: Could not resolve Python with numpy, xarray, and netCDF4." >&2
        echo "Pass --conda-env <env_name> (e.g. --conda-env metenv) or set METENV_PYTHON=/path/to/python." >&2
        exit 1
    fi
fi

# Resolve AZ-shear initialization setting and file path
if [[ "${USE_AZ_SHEAR}" == "0" || "${FILE_GLOB}" != *d03* ]]; then
    EFFECTIVE_AZ_SHEAR=0
else
    EFFECTIVE_AZ_SHEAR=1
fi

abs_file_path() {
    local f="$1"
    printf '%s/%s\n' "$(cd "$(dirname "$f")" && pwd)" "$(basename "$f")"
}

RESOLVED_AZ_SHEAR_FILE=""
if (( EFFECTIVE_AZ_SHEAR == 1 )); then
    if (( EXPLICIT_AZ_SHEAR == 1 )); then
        if [[ ! -f "${AZ_SHEAR_FILE}" ]]; then
            echo "Error: Explicit AZ-shear file not found: ${AZ_SHEAR_FILE}" >&2
            exit 1
        fi
        RESOLVED_AZ_SHEAR_FILE="$(abs_file_path "${AZ_SHEAR_FILE}")"
    else
        for az_cand in \
            "${AZ_SHEAR_FILE}" \
            "${SCRIPT_DIR}/${AZ_SHEAR_FILE}" \
            "${HOME}/wrf_plotting_improved/${AZ_SHEAR_FILE}"; do
            if [[ -f "${az_cand}" ]]; then
                RESOLVED_AZ_SHEAR_FILE="$(abs_file_path "${az_cand}")"
                break
            fi
        done
    fi
fi

# Resolve experiment/cycle/mamean directory
EFFECTIVE_WORK_ROOT="${WORK_ROOT:-${DEFAULT_WORK_ROOT}}"
if (( RUN_ALL == 1 )); then
    EXPERIMENTS=()
    for exp_cand in "${ALL_DEFAULT_EXPS[@]}"; do
        if [[ -d "${EFFECTIVE_WORK_ROOT}/${exp_cand}" ]]; then
            EXPERIMENTS+=("${EFFECTIVE_WORK_ROOT}/${exp_cand}")
        elif [[ -d "./${exp_cand}" ]]; then
            EXPERIMENTS+=("./${exp_cand}")
        fi
    done
    if (( ${#EXPERIMENTS[@]} == 0 )); then
        echo "Error: None of the default experiments (${ALL_DEFAULT_EXPS[*]}) were found under '${EFFECTIVE_WORK_ROOT}' or '.'." >&2
        exit 1
    fi
fi

if (( ${#EXPERIMENTS[@]} == 0 )); then
    echo "Error: Specify an experiment name/path (e.g. AIRVL_20241023) or --all." >&2
    usage >&2
    exit 1
fi

resolve_exp_dir() {
    local arg="$1"
    if [[ -d "${arg}" ]]; then
        cd "${arg}" && pwd
        return 0
    elif [[ -n "${WORK_ROOT}" && -d "${WORK_ROOT}/${arg}" ]]; then
        cd "${WORK_ROOT}/${arg}" && pwd
        return 0
    elif [[ -d "./${arg}" ]]; then
        cd "./${arg}" && pwd
        return 0
    elif [[ -d "${DEFAULT_WORK_ROOT}/${arg}" ]]; then
        cd "${DEFAULT_WORK_ROOT}/${arg}" && pwd
        return 0
    fi

    # Short experiment aliases (e.g. AIRVL -> AIRVL_20241023) under EFFECTIVE_WORK_ROOT
    local matches=()
    if [[ -d "${EFFECTIVE_WORK_ROOT}" ]]; then
        local m
        for m in "${EFFECTIVE_WORK_ROOT}/${arg}_"*; do
            [[ -d "${m}" ]] || continue
            if [[ "${arg}" == "AIRVL" && "$(basename "${m}")" == *plusULM* ]]; then
                continue
            fi
            matches+=("${m}")
        done
        if (( ${#matches[@]} == 1 )); then
            cd "${matches[0]}" && pwd
            return 0
        fi
    fi
    return 1
}

find_wrf_files_in_dir() {
    local d="$1"
    if [[ "${FILE_GLOB}" == *resampled* ]]; then
        find -L "${d}" -maxdepth 1 -type f -name "${FILE_GLOB}" \
            ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
    else
        find -L "${d}" -maxdepth 1 -type f -name "${FILE_GLOB}" \
            ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" ! -name "*_resampled*" | LC_ALL=C sort
    fi
}

# Local atomic worker pool (replaces SLURM + run_node_pool.sh)
ACTIVE_WORKER_PIDS=()
cleanup_active_workers() {
    local pid
    for pid in "${ACTIVE_WORKER_PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
}

run_local_pool() {
    local pool_workers="$1"
    local cmd_file="$2"
    local queue_dir="$3"
    local label="$4"

    local -a task_cmds=()
    mapfile -t task_cmds < "${cmd_file}"
    local total_tasks=${#task_cmds[@]}
    if (( total_tasks == 0 )); then
        return 0
    fi
    if (( pool_workers > total_tasks )); then
        pool_workers="${total_tasks}"
    fi

    ACTIVE_WORKER_PIDS=()
    trap 'cleanup_active_workers; exit 130' INT TERM

    local w
    for (( w = 0; w < pool_workers; w++ )); do
        (
            local mpl_dir="${queue_dir}/mplconfig_w${w}"
            mkdir -p "${mpl_dir}"
            export MPLCONFIGDIR="${mpl_dir}"

            local todo_file idx cmd_line task_log
            while true; do
                local claimed=0
                for todo_file in "${queue_dir}/todo/"*; do
                    [[ -e "${todo_file}" ]] || break
                    idx="$(basename "${todo_file}")"
                    if mv "${todo_file}" "${queue_dir}/doing/${idx}.w${w}" 2>/dev/null; then
                        claimed=1
                        cmd_line="${task_cmds[${idx}]}"
                        task_log="${queue_dir}/logs/task_${idx}.log"
                        if eval "${cmd_line}" > "${task_log}" 2>&1; then
                            mv "${queue_dir}/doing/${idx}.w${w}" "${queue_dir}/done/${idx}" 2>/dev/null || true
                        else
                            mv "${queue_dir}/doing/${idx}.w${w}" "${queue_dir}/fail/${idx}" 2>/dev/null || true
                            echo "[FAIL ${label} task ${idx}] See log: ${task_log}" >&2
                        fi
                        break
                    fi
                done
                if (( claimed == 0 )); then
                    # Double check todo is genuinely empty before exiting worker
                    local rem=0 f
                    for f in "${queue_dir}/todo/"*; do
                        if [[ -e "${f}" ]]; then
                            rem=1
                            break
                        fi
                    done
                    if (( rem == 0 )); then
                        break
                    fi
                fi
            done
        ) &
        ACTIVE_WORKER_PIDS+=($!)
    done

    local pool_fail=0 pid
    for pid in "${ACTIVE_WORKER_PIDS[@]}"; do
        if ! wait "${pid}"; then
            pool_fail=1
        fi
    done
    ACTIVE_WORKER_PIDS=()
    trap - INT TERM

    local fail_cnt=0 f
    for f in "${queue_dir}/fail/"*; do
        [[ -e "${f}" ]] || break
        fail_cnt=$((fail_cnt + 1))
    done

    if (( pool_fail != 0 || fail_cnt > 0 )); then
        echo "Error: ${label} had ${fail_cnt} failed task(s). Logs: ${queue_dir}/logs" >&2
        return 1
    fi
    return 0
}

load_skip_empty_map() {
    local track_root="$1"
    SKIP_EMPTY_MAP=()
    [[ -d "${track_root}" ]] || return 0
    local -a empty_keys=()
    mapfile -t empty_keys < <(
        env -u PYTHONPATH -u PYTHONHOME "${METENV_PYTHON}" - "${track_root}" <<'PYEOF'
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
    local k
    for k in "${empty_keys[@]:-}"; do
        if [[ -n "$k" ]]; then
            SKIP_EMPTY_MAP["$k"]=1
        fi
    done
    return 0
}

OVERALL_FAIL=0

for exp_arg in "${EXPERIMENTS[@]}"; do
    if ! resolved_dir="$(resolve_exp_dir "${exp_arg}")"; then
        echo "Error: Could not find directory for '${exp_arg}'." >&2
        exit 1
    fi

    # Build list of forecast stream tuples: "<stream_label>|<in_dir>|<out_dir>"
    STREAMS=()
    exp_name=""
    exp_out_root=""

    mapfile -t direct_files < <(find_wrf_files_in_dir "${resolved_dir}")
    resolved_base="$(basename "${resolved_dir}")"
    parent_dir="$(dirname "${resolved_dir}")"
    parent_base="$(basename "${parent_dir}")"

    if (( ${#direct_files[@]} > 0 )) && ! [[ "${resolved_base}" =~ ^cycle[0-9]+$ ]]; then
        # Direct mamean (or run) directory passed
        if [[ "${parent_base}" =~ ^cycle[0-9]+$ ]]; then
            grandparent_dir="$(dirname "${parent_dir}")"
            exp_name="$(basename "${grandparent_dir}")"
            exp_out_root="${OUT_ROOT:-$(dirname "${grandparent_dir}")/buffers}"
            rel_label="${parent_base}/${resolved_base}"
        else
            exp_name="${resolved_base}"
            exp_out_root="${OUT_ROOT:-${parent_dir}/buffers}"
            rel_label="."
        fi
        if [[ "${rel_label}" == "." ]]; then
            out_dir="${exp_out_root}/${exp_name}"
        else
            out_dir="${exp_out_root}/${exp_name}/${rel_label}"
        fi
        STREAMS+=("${rel_label}|${resolved_dir}|${out_dir}")
    elif [[ "${resolved_base}" =~ ^cycle[0-9]+$ ]]; then
        # Single cycle directory passed
        exp_name="${parent_base}"
        exp_out_root="${OUT_ROOT:-$(dirname "${parent_dir}")/buffers}"
        stream_in="${resolved_dir}${SUBDIR:+/${SUBDIR}}"
        rel_label="${resolved_base}${SUBDIR:+/${SUBDIR}}"
        if [[ ! -d "${stream_in}" ]]; then
            echo "Error: Directory not found: ${stream_in}" >&2
            exit 1
        fi
        STREAMS+=("${rel_label}|${stream_in}|${exp_out_root}/${exp_name}/${rel_label}")
    else
        # Experiment directory containing cycle{17..25}/mamean
        exp_name="${resolved_base}"
        exp_out_root="${OUT_ROOT:-${parent_dir}/buffers}"
        for cyc in "${CYCLES[@]}"; do
            cyc_dir="${resolved_dir}/cycle${cyc}"
            stream_in="${cyc_dir}${SUBDIR:+/${SUBDIR}}"
            rel_label="cycle${cyc}${SUBDIR:+/${SUBDIR}}"
            if [[ ! -d "${stream_in}" ]]; then
                echo "[Warning] Skipping missing forecast directory: ${stream_in}" >&2
                continue
            fi
            STREAMS+=("${rel_label}|${stream_in}|${exp_out_root}/${exp_name}/${rel_label}")
        done
    fi

    if (( ${#STREAMS[@]} == 0 )); then
        echo "Error: No cycle/${SUBDIR} directories found under '${resolved_dir}' for cycles (${CYCLES[*]})." >&2
        exit 1
    fi

    # Inspect files and pending buffer counts per cycle stream
    declare -A SKIP_EMPTY_MAP=()
    if (( USE_TRACK_FILE == 1 && SKIP_EXISTING == 1 )); then
        load_skip_empty_map "${exp_out_root}/${exp_name}"
    fi

    ACTIVE_STREAMS=()
    TOTAL_FILES_ALL=0
    PENDING_FILES_ALL=0

    for entry in "${STREAMS[@]}"; do
        IFS='|' read -r s_label s_in s_out <<< "${entry}"
        mapfile -t s_files < <(find_wrf_files_in_dir "${s_in}")
        n_files=${#s_files[@]}
        if (( n_files == 0 )); then
            echo "[Warning] No files matching '${FILE_GLOB}' in ${s_in}; skipping ${s_label}." >&2
            continue
        fi
        n_pending=0
        for in_file in "${s_files[@]}"; do
            in_base="$(basename "${in_file}")"
            if [[ -n "${SKIP_EMPTY_MAP[${in_file}]:-}" || -n "${SKIP_EMPTY_MAP[${s_out}::${in_base}]:-}" ]]; then
                continue
            fi
            out_file="${s_out}/${in_base%.nc}_buffer.nc"
            if (( SKIP_EXISTING == 1 )) && [[ -s "${out_file}" ]]; then
                continue
            fi
            n_pending=$((n_pending + 1))
        done
        TOTAL_FILES_ALL=$((TOTAL_FILES_ALL + n_files))
        PENDING_FILES_ALL=$((PENDING_FILES_ALL + n_pending))
        ACTIVE_STREAMS+=("${s_label}|${s_in}|${s_out}|${n_files}|${n_pending}")
    done

    if (( ${#ACTIVE_STREAMS[@]} == 0 )); then
        echo "Error: No files matching '${FILE_GLOB}' found across any selected cycle under '${resolved_dir}'." >&2
        exit 1
    fi

    echo "============================================================"
    echo "Experiment      : ${exp_name} (${resolved_dir})"
    echo "Output Root     : ${exp_out_root}/${exp_name}"
    echo "Python          : ${METENV_PYTHON}"
    echo "Workers / Thrds : ${WORKERS} workers x ${CORES_PER_TASK} threads (host CPUs: ${TOTAL_CPUS})"
    echo "Cycles / Subdir : ${#ACTIVE_STREAMS[@]} stream(s) (subdir=${SUBDIR:-.}, total files=${TOTAL_FILES_ALL}, pending=${PENDING_FILES_ALL})"
    echo "Mode            : Pass1=${RUN_PASS1}, Pass2=${RUN_PASS2}, TrackLookup=${USE_TRACK_FILE}, FileGlob=${FILE_GLOB}, Overwrite=$((1 - SKIP_EXISTING))"
    if (( EFFECTIVE_AZ_SHEAR == 1 )); then
        if [[ -n "${RESOLVED_AZ_SHEAR_FILE}" ]]; then
            echo "AZ-Shear Init   : enabled (${RESOLVED_AZ_SHEAR_FILE})"
        else
            echo "AZ-Shear Init   : enabled for d03, WARNING '${AZ_SHEAR_FILE}' not found; Python will use domain-max W fallback"
        fi
    else
        echo "AZ-Shear Init   : disabled (non-d03 or --no-az-shear)"
    fi
    echo "------------------------------------------------------------"
    for entry in "${ACTIVE_STREAMS[@]}"; do
        IFS='|' read -r s_label s_in s_out n_files n_pending <<< "${entry}"
        printf '  %-18s files=%-3d pending=%-3d -> %s\n' "${s_label}" "${n_files}" "${n_pending}" "${s_out}"
    done
    echo "============================================================"

    if (( RUN_PASS2 == 1 && PENDING_FILES_ALL == 0 )); then
        echo "Status          : All ${TOTAL_FILES_ALL} buffer files already exist; skipping (pass --overwrite to redo)."
        continue
    fi

    if (( DRY_RUN == 0 )); then
        mkdir -p "${LOG_DIR}" "${exp_out_root}"
    fi

    JOB_TAG="local_$(date +%Y%m%d_%H%M%S)_$$"

    # --- PASS 1: Sequential --track-only per cycle stream (parallel across cycles) ---
    if (( RUN_PASS1 == 1 )); then
        PASS1_QUEUE="${LOG_DIR}/track_queue_${exp_name}_${JOB_TAG}"
        PASS1_CMD_FILE="${PASS1_QUEUE}/commands.txt"
        TRACK_CSVS=()
        TRACK_EXPECTED=()
        PASS1_TASKS=0

        if (( DRY_RUN == 0 )); then
            mkdir -p "${PASS1_QUEUE}/todo" "${PASS1_QUEUE}/doing" "${PASS1_QUEUE}/done" "${PASS1_QUEUE}/fail" "${PASS1_QUEUE}/logs"
            : > "${PASS1_CMD_FILE}"
        fi

        for entry in "${ACTIVE_STREAMS[@]}"; do
            IFS='|' read -r s_label s_in s_out n_files n_pending <<< "${entry}"
            if (( RUN_PASS2 == 1 && n_pending == 0 && SKIP_EXISTING == 1 )); then
                continue
            fi
            mapfile -t s_files < <(find_wrf_files_in_dir "${s_in}")
            track_csv="${s_out}/storm_track.csv"
            TRACK_CSVS+=("${track_csv}")
            TRACK_EXPECTED+=("${#s_files[@]}")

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
            if (( SKIP_EXISTING == 1 )); then
                cmd_parts+=("--resume")
            fi
            if (( EFFECTIVE_AZ_SHEAR == 1 )); then
                if [[ -n "${RESOLVED_AZ_SHEAR_FILE}" ]]; then
                    cmd_parts+=("--az-shear-file" "${RESOLVED_AZ_SHEAR_FILE}")
                fi
            else
                cmd_parts+=("--no-az-shear")
            fi
            cmd_parts+=("${s_files[@]}")

            if (( DRY_RUN == 1 )); then
                echo "[Dry Run] Pass 1 (${s_label}, ${#s_files[@]} files):"
                printf '  %q' "${cmd_parts[@]}"
                echo ""
            else
                mkdir -p "${s_out}"
                printf '%q ' "${cmd_parts[@]}" >> "${PASS1_CMD_FILE}"
                printf '\n' >> "${PASS1_CMD_FILE}"
                : > "${PASS1_QUEUE}/todo/${PASS1_TASKS}"
            fi
            PASS1_TASKS=$((PASS1_TASKS + 1))
        done

        if (( DRY_RUN == 0 && PASS1_TASKS > 0 )); then
            echo "[Pass 1] Tracking ${PASS1_TASKS} cycle stream(s) using up to ${WORKERS} local worker(s)..."
            if ! run_local_pool "${WORKERS}" "${PASS1_CMD_FILE}" "${PASS1_QUEUE}" "Pass1"; then
                OVERALL_FAIL=1
                echo "Error: Pass 1 failed for ${exp_name}; skipping Pass 2." >&2
                continue
            fi

            TRACK_ERR=0
            for (( i = 0; i < ${#TRACK_CSVS[@]}; i++ )); do
                csv_path="${TRACK_CSVS[$i]}"
                exp_cnt="${TRACK_EXPECTED[$i]}"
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
            if (( TRACK_ERR != 0 )); then
                OVERALL_FAIL=1
                echo "Error: Pass 1 track validation failed for ${exp_name}; skipping Pass 2." >&2
                continue
            fi
        fi
    fi

    # --- PASS 2: Parallel local 800x800 buffer extraction ---
    if (( RUN_PASS2 == 1 )); then
        PASS2_QUEUE="${LOG_DIR}/queue_${exp_name}_${JOB_TAG}"
        PASS2_CMD_FILE="${PASS2_QUEUE}/commands.txt"
        EXPECTED_OUTPUTS=()
        QUEUED_COUNT=0
        EMPTY_SKIPPED_COUNT=0
        SAMPLE_DRY_PRINTED=0

        if (( DRY_RUN == 0 )); then
            mkdir -p "${PASS2_QUEUE}/todo" "${PASS2_QUEUE}/doing" "${PASS2_QUEUE}/done" "${PASS2_QUEUE}/fail" "${PASS2_QUEUE}/logs"
            : > "${PASS2_CMD_FILE}"
        fi

        declare -A SKIP_EMPTY_MAP=()
        if (( USE_TRACK_FILE == 1 && DRY_RUN == 0 )); then
            load_skip_empty_map "${exp_out_root}/${exp_name}"
        fi

        az_worker_arg="${RESOLVED_AZ_SHEAR_FILE:-${AZ_SHEAR_FILE}}"

        for entry in "${ACTIVE_STREAMS[@]}"; do
            IFS='|' read -r s_label s_in s_out n_files n_pending <<< "${entry}"
            mapfile -t s_files < <(find_wrf_files_in_dir "${s_in}")

            track_arg=""
            if (( USE_TRACK_FILE == 1 )); then
                track_arg="${s_out}/storm_track.csv"
            fi

            for in_file in "${s_files[@]}"; do
                in_base="$(basename "${in_file}")"
                out_file="${s_out}/${in_base%.nc}_buffer.nc"

                if [[ -n "${SKIP_EMPTY_MAP[${in_file}]:-}" || -n "${SKIP_EMPTY_MAP[${s_out}::${in_base}]:-}" ]]; then
                    EMPTY_SKIPPED_COUNT=$((EMPTY_SKIPPED_COUNT + 1))
                    continue
                fi

                EXPECTED_OUTPUTS+=("${out_file}")

                if (( SKIP_EXISTING == 1 )) && [[ -s "${out_file}" ]]; then
                    continue
                fi

                if (( USE_TRACK_FILE == 1 && DRY_RUN == 0 )) && [[ ! -s "${track_arg}" ]]; then
                    echo "Error: Missing Pass 1 storm track file: ${track_arg}" >&2
                    echo "Run Pass 1 first or pass --no-track." >&2
                    exit 1
                fi

                worker_cmd=(
                    "${WORKER_SCRIPT}"
                    "${METENV_PYTHON}"
                    "${PY_SCRIPT}"
                    "${in_file}"
                    "${out_file}"
                    "${CORES_PER_TASK}"
                    "${SKIP_EXISTING}"
                    "${track_arg}"
                    "${EFFECTIVE_AZ_SHEAR}"
                    "${az_worker_arg}"
                )

                if (( DRY_RUN == 1 )); then
                    if (( SAMPLE_DRY_PRINTED < 3 )); then
                        echo "[Dry Run] Pass 2 sample worker (${s_label}):"
                        printf '  %q' "${worker_cmd[@]}"
                        echo ""
                        SAMPLE_DRY_PRINTED=$((SAMPLE_DRY_PRINTED + 1))
                    fi
                else
                    mkdir -p "${s_out}"
                    printf '%q ' "${worker_cmd[@]}" >> "${PASS2_CMD_FILE}"
                    printf '\n' >> "${PASS2_CMD_FILE}"
                    : > "${PASS2_QUEUE}/todo/${QUEUED_COUNT}"
                fi
                QUEUED_COUNT=$((QUEUED_COUNT + 1))
            done
        done

        if (( DRY_RUN == 1 )); then
            echo "[Dry Run] Pass 2 total queued tasks: ${QUEUED_COUNT}"
        elif (( QUEUED_COUNT == 0 )); then
            rm -rf "${PASS2_QUEUE}"
            echo "All ${TOTAL_FILES_ALL} output buffer files already exist. Nothing to run."
        else
            echo "[Pass 2] Extracting ${QUEUED_COUNT} buffer file(s) with ${WORKERS} local worker(s) (${CORES_PER_TASK} threads each)..."
            POOL_FAIL=0
            if ! run_local_pool "${WORKERS}" "${PASS2_CMD_FILE}" "${PASS2_QUEUE}" "Pass2"; then
                POOL_FAIL=1
            fi

            DONE_COUNT=0
            MISSING_FILES=()
            for out_file in "${EXPECTED_OUTPUTS[@]}"; do
                if [[ -s "${out_file}" ]]; then
                    DONE_COUNT=$((DONE_COUNT + 1))
                else
                    MISSING_FILES+=("${out_file}")
                fi
            done

            echo "------------------------------------------------------------"
            echo "Completed Buffers : ${DONE_COUNT} / ${#EXPECTED_OUTPUTS[@]} (skipped empty Time=0: ${EMPTY_SKIPPED_COUNT})"
            echo "Missing / Failed  : ${#MISSING_FILES[@]}"
            echo "Queue Logs        : ${PASS2_QUEUE}/logs"
            echo "------------------------------------------------------------"

            if (( ${#MISSING_FILES[@]} > 0 || POOL_FAIL != 0 )); then
                OVERALL_FAIL=1
                echo "Some tasks failed or did not finish (rerun without --overwrite to resume)." >&2
                if (( ${#MISSING_FILES[@]} > 0 )); then
                    printf '  %s\n' "${MISSING_FILES[@]:0:20}" >&2
                fi
            fi
        fi
    fi
done

if (( OVERALL_FAIL != 0 )); then
    exit 1
fi
