#!/usr/bin/env bash
#SBATCH --job-name=via-izar-gpu
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

python_bin="${1:?Pass the remote Python executable}"
script="${2:?Pass the remote Python file}"
shift 2
exec srun -- "$python_bin" -u "$script" "$@"
