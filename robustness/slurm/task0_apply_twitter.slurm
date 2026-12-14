#!/bin/bash
# SPEC_review_checks_20261213, Task 0 step 5, U.S. Twitter/X (Princeton Adroit): per-year eigendecomposition
# and loadings with the SI S2.3 covariance (the default formula), covariance and correlation matrix. Minutes.
# The bootstrap and summary files come from the Task 0 run (outputs/reports/20261213_covariance_estimator/results/).
#
#   cd ~/opinion-structure-across-societies && git pull && sbatch robustness/slurm/task0_apply_twitter.slurm
#
# Output: $OUTPUT_ROOT/reports/20261214_task0_platform/{cov,corr}/twitter-us-*
#SBATCH --job-name=oss-task0-tw
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/network/yh6580/oss/logs/task0-tw-%j.out

set -euo pipefail
export PATH=$HOME/.conda/envs/py310/bin:$PATH
export MPLBACKEND=Agg OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HOME/opinion-structure-across-societies
echo "repo at $(git rev-parse --short HEAD)"

OUT=$(python -c "from common.paths import REPORT_DIR; print(REPORT_DIR)")/20261214_task0_platform
for m in cov corr; do
    python -m analysis.dimension.dimension_pipeline calculate twitter --mode us --matrix $m
    mkdir -p "$OUT/$m"
    RES=$(python -c "from common.paths import dimension_results_dir; print(dimension_results_dir('$m'))")
    cp -p "$RES"/twitter-us-*.csr-none.json "$RES"/twitter-us-*.csr-loadings.json \
          "$RES"/twitter-us-none-loadings-summary.txt "$RES"/twitter-us-none-summary.json "$OUT/$m/"
done
ls -l "$OUT"/*
echo "Done."
