#!/bin/bash -l
#SBATCH --job-name=fst-prepare
#SBATCH --partition=gen
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load modules/2.5-20261027 julia/1.12.7
export JULIA_NUM_THREADS=4 JULIA_NUM_PRECOMPILE_TASKS=4 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH="@:@stdlib"
julia --startup-file=no --project=benchmarks/gpu -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false); Pkg.status(); Pkg.precompile()'
