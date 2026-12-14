#!/bin/bash
#SBATCH -o job.%j.oss-weibo-task0.out
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH -J oss-weibo-task0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=houyx15@gmail.com

# SPEC_review_checks_20261213, Task 0 step 5, Weibo, PKU server: per-year eigendecomposition and loadings of the
# eight yearly matrices with the SI S2.3 covariance (the default formula), covariance and correlation matrix.
# No bootstrap (that came from pku_weibo_covariance.slurm); expect well under an hour.
#
#   git pull && sbatch robustness/slurm/pku_weibo_task0_apply.slurm        # from the repository root
#
# Reads DATA_ROOT/dimension/csr/weibo/<year>.csr.npz (built by the covariance job).
# Output: <OUTPUT_ROOT>/reports/20261214_task0_platform/{cov,corr}/weibo-*
# Bring back:  tar czf weibo_task0_20261214.tgz outputs/reports/20261214_task0_platform job.*.oss-weibo-task0.out

source ~/.bashrc
conda activate opinion

set -uo pipefail
export MPLBACKEND=Agg
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

OUT=$(python -c "from common.paths import REPORT_DIR; print(REPORT_DIR)")/20261214_task0_platform
for m in cov corr; do
    echo "=== weibo, $m ==="
    python -m analysis.dimension.dimension_pipeline calculate weibo --mode us --matrix $m || { echo "[FAIL] $m"; continue; }
    mkdir -p "$OUT/$m"
    RES=$(python -c "from common.paths import dimension_results_dir; print(dimension_results_dir('$m'))")
    cp -p "$RES"/weibo-20*.csr-none.json "$RES"/weibo-20*.csr-loadings.json \
          "$RES"/weibo-none-loadings-summary.txt "$RES"/weibo-none-summary.json "$OUT/$m/"
done
ls -l "$OUT"/*
echo "Done (exit status $?)."
