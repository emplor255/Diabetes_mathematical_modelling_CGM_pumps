#!/bin/bash
# Synthetic theta_0 recovery test (eSS vs multi-start vs current two-stage).
# Not submitted automatically. Submit from the repository root with:
#   sbatch runs/ess_identifiability.sbatch
# Re-submitting resumes: finished (scenario, method, run) rows are skipped.
#SBATCH -J ess-recovery
#SBATCH -p batch
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o runs/ess-%j.log

set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

RUNS=${RUNS:-50}
OUT=${OUT:-outputs_ess}
BUDGET=${BUDGET:-4000}
NOISE=${NOISE:-0}

.venv/bin/python -u run_ess_identifiability.py --runs "$RUNS" \
  --budget-single "$BUDGET" --budget-multi "$BUDGET" --noise-sd "$NOISE" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --output "$OUT"
.venv/bin/python summarize_ess.py --output "$OUT"
