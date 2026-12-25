#!/bin/bash -l
#SBATCH --job-name=lt-factor
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load modules/2.5-20261027 julia/1.12.7
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH="@:@stdlib"
export JULIA_NUM_PRECOMPILE_TASKS=4
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
julia --startup-file=no --project=benchmarks/gpu -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false)'
julia --startup-file=no --project=benchmarks/gpu benchmarks/factorizations.jl both "factorizations-$SLURM_JOB_ID.csv"
