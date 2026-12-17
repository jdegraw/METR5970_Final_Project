#!/bin/bash
set -euo pipefail

# ==============================================================================
# Submit a two-pass Stampede3 multi-node workflow for one experiment at a time
# (or --all to submit 1 Pass-1 + dependent Pass-2 pair per experiment):
#   Pass 1 (prepare_track_pass1.slurm): tracks storm centroid chronologically per
#     member into <out_root>/<EXP>/<MEMBER>/storm_track.csv
#   Pass 2 (prepare_wrf_nodepool.slurm, --dependency=afterok:<PASS1_ID>): extracts
#     800x800 buffers in parallel across 4 nodes using the storm_track.csv lookup
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PASS1_SLURM="${SCRIPT_DIR}/prepare_track_pass1.slurm"
PASS2_SLURM="${SCRIPT_DIR}/prepare_wrf_nodepool.slurm"
WORKER_SCRIPT="${SCRIPT_DIR}/prepare_one_buffer.sh"
NODE_POOL_SCRIPT="${SCRIPT_DIR}/run_node_pool.sh"
PY_SCRIPT="${PY_SCRIPT:-${SCRIPT_DIR}/prepare_and_label_wrf_cm1.py}"

DEFAULT_WORK_ROOT="/scratch/09086/jdegraw/Run/WRFEnsemble/WORK/cycle18"
WORK_ROOT=""
OUT_ROOT=""
LOG_DIR="logs"

PARTITION="icx"
ACCOUNT="TG-ATM160014"

# Pass 1 (storm tracking) defaults: 1 ICX node -> 20 concurrent member tracks
TRACK_NODES=1
TRACK_TIME="01:00:00"
TRACK_RADIUS_KM="15.0"
MIN_TRACK_W="2.0"

# Pass 2 (full buffer extraction) defaults: 4 ICX nodes -> 80 concurrent workers
NODES=4
TIME_LIMIT="03:00:00"

CORES_PER_TASK=4
NODE_CPUS=""
WORKERS_PER_NODE=""
SKIP_EXISTING=1
MEMBER_GLOB="m[0-9]*"
DOMAIN="d03"
FILE_GLOB="wrfout_${DOMAIN}_*"
USE_AZ_SHEAR="${USE_AZ_SHEAR:-auto}"
AZ_SHEAR_FILE="${AZ_SHEAR_FILE:-az_shear_center_ij.txt}"
CONDA_ENV="${CONDA_ENV:-}"

RUN_PASS1=1
RUN_PASS2=1
USE_TRACK_FILE=1
DRY_RUN=0
RUN_ALL=0
EXPERIMENTS=()

ALL_DEFAULT_EXPS=("CNTRL" "AIRV" "AIRL" "AIRVL")

usage() {
    cat <<EOF
Usage:
  $(basename "$0") [OPTIONS] <EXP_NAME_OR_DIR>
  $(basename "$0") [OPTIONS] --all

Experiments:
  CNTRL, AIRV, AIRL, AIRVL (or path to an experiment directory)

Two-Pass & Dependency Options:
      --pass1-only          Submit only Pass 1 (storm tracking -> storm_track.csv)
      --pass2-only          Submit only Pass 2 (buffer extraction using existing storm_track.csv)
      --no-track            Skip Pass 1 and run Pass 2 untracked (single-pass legacy mode)
      --track-nodes N       Nodes for Pass 1 tracking job (default: ${TRACK_NODES})
      --track-time HH:MM:SS Walltime for Pass 1 tracking job (default: ${TRACK_TIME})
      --track-radius-km R   Search radius (km) around prior storm center (default: ${TRACK_RADIUS_KM})
      --min-track-w W       Min 1-km W (m/s) before holding prior center (default: ${MIN_TRACK_W})

General & Pass 2 Options:
  -w, --work-root DIR       Cycle root containing experiment dirs
                            (default: ./ if <EXP> exists here, else ${DEFAULT_WORK_ROOT})
  -o, --out-root DIR        Output buffer root (default: <work_root>/buffers)
  -N, --nodes N             Compute nodes for Pass 2 extraction job (default: ${NODES})
  -c, --cores-per-task N    Threads (NUMBA_NUM_THREADS) per worker (default: ${CORES_PER_TASK})
      --workers-per-node N  Concurrent workers per node (default: node_cpus / cores-per-task)
      --node-cpus N         Physical cores per node for SLURM --cpus-per-task
                            (auto by partition: icx=80, skx=48, spr=112)
  -t, --time HH:MM:SS       SLURM walltime for Pass 2 extraction job (default: ${TIME_LIMIT})
  -p, --partition PART      SLURM partition (default: ${PARTITION})
  -A, --account ACCT        SLURM account (default: ${ACCOUNT})
      --conda-env NAME      Conda env name (default: active non-base env, else wrf_prep)
      --py-script PATH      Path to prepare_and_label_wrf_cm1.py
      --member-glob GLOB    Member directory glob (default: "${MEMBER_GLOB}")
      --domain DOM          WRF domain selector: d01, d02, or d03 (default: "${DOMAIN}")
      --file-glob GLOB      Input WRF file glob (default: "${FILE_GLOB}")
      --az-shear-file FILE  AZ-shear center file in running dir for d03 only (default: "${AZ_SHEAR_FILE}")
      --no-az-shear         Disable AZ-shear first-time center lookup even for d03
      --log-dir DIR         Log directory (default: "${LOG_DIR}")
      --overwrite           Recompute tracks and *_buffer.nc files (default: resume/skip existing)
      --all                 Submit all 4 experiments (CNTRL AIRV AIRL AIRVL)
      --dry-run             Inspect counts and print sbatch commands without submitting
  -h, --help                Show this help message

Examples:
  # Dry-run two-pass submission for AIRVL (Pass 1 + dependent Pass 2)
  ./$(basename "$0") --dry-run AIRVL

  # Submit Pass 1 and dependent Pass 2 for AIRVL (both enter queue together)
  ./$(basename "$0") AIRVL

  # Submit Pass 1 + dependent Pass 2 for all 4 experiments
  ./$(basename "$0") --all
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
        -N|--nodes)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            NODES="$2"
            shift 2
            ;;
        -c|--cores-per-task)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            CORES_PER_TASK="$2"
            shift 2
            ;;
        --workers-per-node)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            WORKERS_PER_NODE="$2"
            shift 2
            ;;
        --node-cpus)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            NODE_CPUS="$2"
            shift 2
            ;;
        -t|--time)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            TIME_LIMIT="$2"
            shift 2
            ;;
        -p|--partition)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            PARTITION="$2"
            shift 2
            ;;
        -A|--account)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            ACCOUNT="$2"
            shift 2
            ;;
        --conda-env)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            CONDA_ENV="$2"
            shift 2
            ;;
        --py-script)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            PY_SCRIPT="$2"
            shift 2
            ;;
        --member-glob)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            MEMBER_GLOB="$2"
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
        --track-nodes)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            TRACK_NODES="$2"
            shift 2
            ;;
        --track-time)
            [[ $# -lt 2 ]] && { echo "Error: $1 requires an argument." >&2; exit 1; }
            TRACK_TIME="$2"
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

if (( RUN_ALL == 1 )); then
    EXPERIMENTS=("${ALL_DEFAULT_EXPS[@]}")
fi

if (( ${#EXPERIMENTS[@]} == 0 )); then
    echo "Error: Specify an experiment name (CNTRL, AIRV, AIRL, AIRVL) or --all." >&2
    usage >&2
    exit 1
fi

for req in "${PASS1_SLURM}" "${PASS2_SLURM}" "${WORKER_SCRIPT}" "${NODE_POOL_SCRIPT}" "${PY_SCRIPT}"; do
    if [[ ! -f "${req}" ]]; then
        echo "Error: Required file not found: ${req}" >&2
        exit 1
    fi
done

for int_val in "${NODES}" "${TRACK_NODES}" "${CORES_PER_TASK}"; do
    if ! [[ "${int_val}" =~ ^[0-9]+$ && "${int_val}" -ge 1 ]]; then
        echo "Error: Node and core counts must be positive integers (got '${int_val}')." >&2
        exit 1
    fi
done

if [[ -z "${NODE_CPUS}" ]]; then
    case "${PARTITION}" in
        icx*) NODE_CPUS=80 ;;
        skx*) NODE_CPUS=48 ;;
        spr*) NODE_CPUS=112 ;;
        *)    NODE_CPUS=80 ;;
    esac
fi

if [[ -z "${WORKERS_PER_NODE}" ]]; then
    WORKERS_PER_NODE=$(( NODE_CPUS / CORES_PER_TASK ))
    if (( WORKERS_PER_NODE < 1 )); then
        WORKERS_PER_NODE=1
    fi
fi

# Resolve target conda environment: explicit --conda-env > active non-base env > wrf_prep
if [[ -z "${CONDA_ENV}" ]]; then
    if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" ]]; then
        CONDA_ENV="${CONDA_DEFAULT_ENV}"
    else
        CONDA_ENV="wrf_prep"
    fi
fi

if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV}" && -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    export METENV_PYTHON="${CONDA_PREFIX}/bin/python"
fi

resolve_exp_dir() {
    local arg="$1"
    if [[ -d "${arg}" ]]; then
        cd "${arg}" && pwd
    elif [[ -n "${WORK_ROOT}" && -d "${WORK_ROOT}/${arg}" ]]; then
        cd "${WORK_ROOT}/${arg}" && pwd
    elif [[ -d "./${arg}" ]]; then
        cd "./${arg}" && pwd
    elif [[ -d "${DEFAULT_WORK_ROOT}/${arg}" ]]; then
        cd "${DEFAULT_WORK_ROOT}/${arg}" && pwd
    else
        return 1
    fi
}

extract_sbatch_job_id() {
    awk '
        /Submitted batch job [0-9]+/ { id=$NF }
        /^[0-9]+(;.*)?$/ { split($1, a, ";"); id=a[1] }
        END { print id }
    '
}

if [[ "${USE_AZ_SHEAR}" == "0" || "${FILE_GLOB}" != *d03* ]]; then
    EFFECTIVE_AZ_SHEAR=0
else
    EFFECTIVE_AZ_SHEAR=1
fi

if (( DRY_RUN == 0 )) && ! command -v sbatch >/dev/null 2>&1; then
    echo "Error: 'sbatch' not found in PATH. Run on Stampede3 login node (or pass --dry-run)." >&2
    exit 1
fi

if (( DRY_RUN == 0 )); then
    mkdir -p "${LOG_DIR}"
fi

for exp_arg in "${EXPERIMENTS[@]}"; do
    if ! exp_dir="$(resolve_exp_dir "${exp_arg}")"; then
        echo "Error: Could not find directory for experiment '${exp_arg}'." >&2
        exit 1
    fi
    exp_name="$(basename "${exp_dir}")"
    exp_out_root="${OUT_ROOT:-$(dirname "${exp_dir}")/buffers}"

    mapfile -t matched_files < <(
        find -L "${exp_dir}" -mindepth 2 -maxdepth 2 -type f -path "${exp_dir}/${MEMBER_GLOB}/${FILE_GLOB}" \
            ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
    )
    if (( ${#matched_files[@]} == 0 )); then
        mapfile -t matched_files < <(
            find -L "${exp_dir}" -maxdepth 1 -type f -name "${FILE_GLOB}" \
                ! -name "*_buffer.nc" ! -name "*.tmp*" ! -name "*.swp" | LC_ALL=C sort
        )
    fi

    total=${#matched_files[@]}
    if (( total == 0 )); then
        echo "Error: No files matched under '${exp_dir}' (${MEMBER_GLOB}/${FILE_GLOB})." >&2
        exit 1
    fi

    pending=0
    for in_file in "${matched_files[@]}"; do
        rel_path="${in_file#${exp_dir}/}"
        rel_dir="$(dirname "${rel_path}")"
        in_base="$(basename "${in_file}")"
        if [[ "${rel_dir}" == "." ]]; then
            out_file="${exp_out_root}/${exp_name}/${in_base%.nc}_buffer.nc"
        else
            out_file="${exp_out_root}/${exp_name}/${rel_dir}/${in_base%.nc}_buffer.nc"
        fi
        if (( SKIP_EXISTING == 1 )) && [[ -s "${out_file}" ]]; then
            continue
        fi
        pending=$((pending + 1))
    done

    echo "------------------------------------------------------------"
    echo "Experiment      : ${exp_name} (${exp_dir})"
    echo "Output Dir      : ${exp_out_root}/${exp_name}"
    echo "Conda Env       : ${CONDA_ENV}"
    echo "Matched Files   : ${total} (buffers to run: ${pending}, existing: $((total - pending)))"
    echo "Mode            : Pass1=${RUN_PASS1}, Pass2=${RUN_PASS2}, TrackLookup=${USE_TRACK_FILE}, FileGlob=${FILE_GLOB}, AzShear=${EFFECTIVE_AZ_SHEAR}"

    if (( RUN_PASS2 == 1 && RUN_PASS1 == 0 && pending == 0 )); then
        echo "Status          : All ${total} buffer files already exist; skipping sbatch."
        continue
    fi
    if (( RUN_PASS1 == 1 && RUN_PASS2 == 1 && pending == 0 )); then
        echo "Status          : All ${total} buffer files already exist; skipping sbatch (pass --overwrite to redo)."
        continue
    fi

    export_str="ALL,CONDA_ENV=${CONDA_ENV},LOG_DIR=${LOG_DIR},MEMBER_GLOB=${MEMBER_GLOB},FILE_GLOB=${FILE_GLOB},USE_AZ_SHEAR=${EFFECTIVE_AZ_SHEAR},AZ_SHEAR_FILE=${AZ_SHEAR_FILE}"
    pass1_job_id=""

    if (( RUN_PASS1 == 1 )); then
        pass1_cmd=(
            sbatch
            "-J" "track_${exp_name}"
            "-o" "${LOG_DIR%/}/track_${exp_name}_%j.out"
            "-e" "${LOG_DIR%/}/track_${exp_name}_%j.err"
            "-p" "${PARTITION}"
            "-A" "${ACCOUNT}"
            "-N" "${TRACK_NODES}"
            "--ntasks-per-node=1"
            "--cpus-per-task=${NODE_CPUS}"
            "-t" "${TRACK_TIME}"
            "--export=${export_str}"
            "${PASS1_SLURM}"
            "${exp_dir}"
            "${exp_out_root}"
            "${PY_SCRIPT}"
            "${CORES_PER_TASK}"
            "${SKIP_EXISTING}"
            "${NODE_POOL_SCRIPT}"
            "${WORKERS_PER_NODE}"
            "${TRACK_RADIUS_KM}"
            "${MIN_TRACK_W}"
        )
        echo "Pass 1 Alloc    : -N ${TRACK_NODES} -t ${TRACK_TIME} (radius=${TRACK_RADIUS_KM} km, min_w=${MIN_TRACK_W} m/s)"
        if (( DRY_RUN == 1 )); then
            echo "[Dry Run] Pass 1 Command:"
            printf '  %q' "${pass1_cmd[@]}"
            echo ""
            pass1_job_id="<PASS1_JOB_ID>"
        else
            mkdir -p "${exp_out_root}"
            if ! submit_out="$("${pass1_cmd[@]}" 2>&1)"; then
                printf '%s\n' "${submit_out}" >&2
                exit 1
            fi
            printf '%s\n' "${submit_out}"
            pass1_job_id="$(printf '%s\n' "${submit_out}" | extract_sbatch_job_id)"
            if [[ -z "${pass1_job_id}" ]]; then
                echo "Error: Failed to parse Pass 1 SLURM Job ID from sbatch output." >&2
                exit 1
            fi
            echo "Pass 1 Job ID   : ${pass1_job_id}"
        fi
    fi

    if (( RUN_PASS2 == 1 )); then
        pass2_cmd=(
            sbatch
            "-J" "prep_${exp_name}"
            "-o" "${LOG_DIR%/}/prep_${exp_name}_%j.out"
            "-e" "${LOG_DIR%/}/prep_${exp_name}_%j.err"
            "-p" "${PARTITION}"
            "-A" "${ACCOUNT}"
            "-N" "${NODES}"
            "--ntasks-per-node=1"
            "--cpus-per-task=${NODE_CPUS}"
            "-t" "${TIME_LIMIT}"
        )
        if [[ -n "${pass1_job_id}" ]]; then
            pass2_cmd+=("--dependency=afterok:${pass1_job_id}")
        fi
        pass2_cmd+=(
            "--export=${export_str}"
            "${PASS2_SLURM}"
            "${exp_dir}"
            "${exp_out_root}"
            "${PY_SCRIPT}"
            "${WORKER_SCRIPT}"
            "${CORES_PER_TASK}"
            "${SKIP_EXISTING}"
            "${NODE_POOL_SCRIPT}"
            "${WORKERS_PER_NODE}"
            "${USE_TRACK_FILE}"
        )
        echo "Pass 2 Alloc    : -N ${NODES} -t ${TIME_LIMIT} (${WORKERS_PER_NODE} workers/node x ${NODES} nodes = $((NODES * WORKERS_PER_NODE)) workers)"
        if [[ -n "${pass1_job_id}" ]]; then
            echo "Pass 2 Dep      : afterok:${pass1_job_id}"
        fi
        if (( DRY_RUN == 1 )); then
            echo "[Dry Run] Pass 2 Command:"
            printf '  %q' "${pass2_cmd[@]}"
            echo ""
        else
            mkdir -p "${exp_out_root}"
            if ! submit_out2="$("${pass2_cmd[@]}" 2>&1)"; then
                printf '%s\n' "${submit_out2}" >&2
                exit 1
            fi
            printf '%s\n' "${submit_out2}"
            pass2_job_id="$(printf '%s\n' "${submit_out2}" | extract_sbatch_job_id)"
            if [[ -n "${pass2_job_id}" ]]; then
                echo "Pass 2 Job ID   : ${pass2_job_id} (waiting on afterok:${pass1_job_id:-none})"
            fi
        fi
    fi
done
