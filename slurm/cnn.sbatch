#!/usr/bin/env bash
#SBATCH --job-name=via-cnn-jed
#SBATCH --account=master
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=128G
#SBATCH --time=02:00:00

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-72}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

python_bin="${1:?Pass the remote Python executable}"
script="${2:?Pass the remote Python file}"
shift 2
exec srun -- "$python_bin" -u "$script" "$@"
