#!/usr/bin/env bash
#SBATCH --job-name=via-explain
#SBATCH --account=master
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

python_bin="${1:?Pass the remote Python executable}"
script="${2:?Pass the remote Python file}"
shift 2
exec srun -- "$python_bin" -u "$script" "$@"

