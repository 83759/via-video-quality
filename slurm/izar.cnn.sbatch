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
#SBATCH --time=02:00:00

set -euo pipefail

python_bin="${1:?Pass the remote Python executable}"
script="${2:?Pass the remote Python file}"
shift 2

# Load the CUDA-enabled Python stack on the compute node.
if ! type module >/dev/null 2>&1; then
    if [ -r /etc/profile.d/lmod.sh ]; then
        source /etc/profile.d/lmod.sh
    else
        echo "Lmod initialization unavailable" >&2
        exit 1
    fi
fi

module purge
module load gcc/11.3.0
module load openmpi/4.1.3-cuda
module load py-torch/2.0.1-mpi-openmp-cuda
module load py-torchvision/0.15.2
module load py-scikit-learn/1.1.1-openmp

# Prefer project-specific packages over older cluster modules.
project_site_packages="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$project_site_packages${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

exec srun -- "$python_bin" -u "$script" "$@"
