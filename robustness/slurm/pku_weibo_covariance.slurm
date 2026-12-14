#!/bin/bash
#SBATCH --job-name=oss_weibo_cov
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=72:00:00

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server.
# Task 0: PR / eRank under the corrected (SI S2.3) and the old covariance formula, covariance and
# correlation matrix, user bootstrap with 2,000 draws, for the eight yearly Weibo matrices
# (and the 2021 matrix alone) or for their eight-topic subset. Submit once per source:
#
#   sbatch robustness/slurm/pku_weibo_covariance.slurm weibo
#   sbatch robustness/slurm/pku_weibo_covariance.slurm weibo_8
#
# The yearly matrices <DATA_ROOT>/dimension/csr/weibo/<year>.csr.npz are built from
# <WEIBO_OPINION_DIR>/<topic>/avg_opinion.parquet if they are not there yet (as
# `dimension_pipeline transform --social`); weibo_8 drops topic 0 from them.
# If both jobs start at once and the matrices are missing, both build them: submit `weibo` first and
# `weibo_8` with --dependency=after:<jobid of weibo> (starts once the first one has begun), or just in turn.
#
# Writes <OUTPUT_ROOT>/reports/20261213_covariance_estimator/<source>.json and results/{cov,corr}/<source>-none*.json

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

# Repo checkout (edit if yours is elsewhere), on branch review-checks-20261213.
REPO_DIR=${REPO_DIR:-/lustre/home/2401111059/opinion-structure-across-societies}
cd "$REPO_DIR"

set -euo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
STEM="${1:-weibo}"
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== yearly Weibo matrices ==="
python -c "
from common.paths import CSR_DIR
if not sorted((CSR_DIR / 'weibo').glob('*.csr.npz')):
    from analysis.dimension.dimension_pipeline import convert_and_save_weibo_data
    convert_and_save_weibo_data()
print(CSR_DIR / 'weibo', sorted(p.name for p in (CSR_DIR / 'weibo').glob('*.csr.npz')))
"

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

echo "Done."
