#!/bin/bash
#SBATCH -o job.%j.oss-weibo-cov.out
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH -J oss-weibo-cov
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2401111059@stu.pku.edu.cn

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server.
# Task 0: PR / eRank under the corrected (SI S2.3) and the old covariance formula, covariance and
# correlation matrix, user bootstrap with 2,000 draws. Runs in turn:
#   1. the yearly matrices <DATA_ROOT>/dimension/csr/weibo/<year>.csr.npz, built from
#      <WEIBO_OPINION_DIR>/<topic>/avg_opinion.parquet if not there yet (as `dimension_pipeline transform --social`)
#   2. weibo    (eight yearly matrices, and the 2021 matrix alone)
#   3. weibo_8  (the same without topic 0)
#
#   sbatch robustness/slurm/pku_weibo_covariance.slurm               # both sources in turn
#   sbatch robustness/slurm/pku_weibo_covariance.slurm weibo_8       # one source only (e.g. to resume)
#
# If the qos time limit stops the job before both sources finish, resubmit with the missing one as argument.
# Writes <OUTPUT_ROOT>/reports/20261213_covariance_estimator/<source>.json and results/{cov,corr}/<source>-none*.json

source ~/.bashrc
conda activate opinion

# Submit from the repository root (wm2 checkout, branch review-checks-20261213); the job runs there.

set -euo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
STEMS="${1:-weibo weibo_8}"
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== 1. yearly Weibo matrices ==="
python -c "
from common.paths import CSR_DIR
if not sorted((CSR_DIR / 'weibo').glob('*.csr.npz')):
    from analysis.dimension.dimension_pipeline import convert_and_save_weibo_data
    convert_and_save_weibo_data()
print(CSR_DIR / 'weibo', sorted(p.name for p in (CSR_DIR / 'weibo').glob('*.csr.npz')))
"

for STEM in $STEMS; do
  case "$STEM" in
    weibo)
      echo "=== Task 0: weibo (eight years; 2021 alone) ==="
      python -m robustness.covariance_estimator run --stems weibo --per_year 2021 --prefix "$PREFIX"
      ;;
    weibo_8)
      echo "=== Task 0: weibo_8 (eight topics, without topic 0) ==="
      python -c "from robustness.topics8 import subset_matrices as f; f('weibo_8')"
      python -m robustness.covariance_estimator run --stems weibo_8 --prefix "$PREFIX"
      ;;
    *)
      echo "unknown source '$STEM' (use weibo or weibo_8)"; exit 1
      ;;
  esac
done

echo "Done."
